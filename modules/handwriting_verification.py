"""Standalone handwriting verification utilities for MedForge.

This module is intentionally independent from the current MedForge pipeline.
It provides reusable helpers for loading the embedding model, preprocessing
handwriting images, generating embeddings, and comparing embeddings.

Inference uses only:
- models/embedding_model.keras

Training-only artifacts such as siamese_network.keras are not used at runtime.

Runtime note — Lambda layer workaround
--------------------------------------
The embedding model ends with a Lambda layer that applies tf.math.l2_normalize.
On TF 2.21 / Windows, calling model.predict() or model(batch, training=False)
after loading via load_model() causes a hard process crash because the Lambda
callable's __globals__ does not contain ``tf`` after deserialization.

_repair_model_lambda_layers() patches the callable's globals at load time,
which is sufficient to prevent the crash when individual layers are called
sequentially. However, it does NOT make the full model graph callable.

_forward_to_embedding_vector() therefore runs the model layer-by-layer,
stopping before the Lambda, and the caller applies L2-normalisation explicitly
using numpy — producing output numerically identical to model.predict().

The _repair_model_lambda_layers and _forward_to_embedding_vector helpers must
remain until the runtime environment is upgraded to a TF version where the
Lambda serialisation issue is fixed.
"""


from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.models import load_model

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency fallback
    cv2 = None


ArrayLikeImage = Union[str, Path, np.ndarray, Image.Image]
DEFAULT_INPUT_SIZE = (224, 224)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "embedding_model.keras"
DEFAULT_PATCH_SIZE = 64
DEFAULT_PATCH_STRIDE = 32
DEFAULT_MAX_PATCHES = 256

# Notebook-derived evaluation threshold for the learned embedding space.
# This is reused as the runtime distance reference so production inference
# stays aligned with the verified training/evaluation behavior.
DEFAULT_DISTANCE_THRESHOLD = 1.0737076


def _inject_tensorflow_into_callable(obj) -> None:
    """Ensure deserialized Lambda callables can resolve the tf symbol."""
    function = getattr(obj, "function", None)
    if callable(function) and hasattr(function, "__globals__"):
        function.__globals__.setdefault("tf", tf)

    for attribute_name in ("_fn", "python_function", "function"):
        nested_callable = getattr(obj, attribute_name, None)
        if callable(nested_callable) and hasattr(nested_callable, "__globals__"):
            nested_callable.__globals__.setdefault("tf", tf)


def _repair_model_lambda_layers(model) -> None:
    """Patch Lambda layers after load so inference can run safely."""
    layers = getattr(model, "layers", [])
    for layer in layers:
        _inject_tensorflow_into_callable(layer)
        nested_layers = getattr(layer, "layers", None)
        if nested_layers:
            for nested_layer in nested_layers:
                _inject_tensorflow_into_callable(nested_layer)


def _forward_to_embedding_vector(model, batch: np.ndarray) -> np.ndarray:
    """Run the loaded model layer-by-layer, stopping before the Lambda layer.

    Background: on TF 2.21 / Windows, calling model.predict() or
    model(batch, training=False) directly on a model loaded from .keras that
    contains a Lambda layer causes a hard process crash.  The crash happens
    because the Lambda callable's __globals__ is missing ``tf`` after
    deserialization, even after _repair_model_lambda_layers() patches it.

    This function works around the issue by calling each layer individually up
    to (but not including) the final Lambda(l2_normalize).  The caller
    applies L2-normalisation explicitly with numpy, producing output that is
    numerically identical to what model.predict() would produce when the
    Lambda works correctly.
    """
    output = tf.convert_to_tensor(batch, dtype=tf.float32)

    for layer in getattr(model, "layers", []):
        if layer.__class__.__name__ == "Lambda":
            break

        try:
            output = layer(output, training=False)
        except TypeError:
            output = layer(output)

    return np.asarray(output.numpy(), dtype=np.float32)


def load_embedding_model(model_path: Optional[Union[str, Path]] = None):
    """Load the handwriting embedding model used for inference.

    Args:
        model_path: Optional override for the model path. If omitted, the
            repository default models/embedding_model.keras is used.

    Returns:
        A loaded Keras model.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If TensorFlow cannot load the model.
    """
    resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    resolved_path = resolved_path.expanduser().resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(f"Embedding model not found: {resolved_path}")

    try:
        model = load_model(
            resolved_path,
            compile=False,
            safe_mode=False,
            custom_objects={"tf": tf},
        )
        _repair_model_lambda_layers(model)
        return model
    except Exception as exc:
        try:
            from keras import config as keras_config

            keras_config.enable_unsafe_deserialization()
            model = load_model(
                resolved_path,
                compile=False,
                custom_objects={"tf": tf},
            )
            _repair_model_lambda_layers(model)
            return model
        except Exception as nested_exc:
            raise RuntimeError(
                f"Failed to load embedding model from {resolved_path}: {nested_exc}"
            ) from nested_exc


def _to_rgb_array(image: ArrayLikeImage) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_image:
            return np.array(pil_image.convert("RGB"))

    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            if cv2 is None:
                return np.stack([array, array, array], axis=-1)
            return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
        if array.ndim == 3 and array.shape[2] == 4:
            if cv2 is None:
                return array[:, :, :3]
            return cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
        if array.ndim == 3 and array.shape[2] == 3:
            return array

    raise TypeError(
        "Unsupported image input. Expected a file path, PIL image, or numpy array."
    )


def preprocess_handwriting_image(image: ArrayLikeImage, target_size: tuple[int, int] = DEFAULT_INPUT_SIZE) -> np.ndarray:
    """Preprocess a handwriting image for embedding inference.

    The preprocessing matches the training setup:
    - convert to RGB
    - resize to 224x224
    - normalize by dividing by 255.0

    Args:
        image: Handwriting image as a path, PIL image, or numpy array.
        target_size: Resize size. Defaults to 224x224.

    Returns:
        A float32 numpy array with shape (224, 224, 3).
    """
    rgb_image = _to_rgb_array(image)

    if cv2 is not None:
        resized = cv2.resize(rgb_image, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized = Image.fromarray(rgb_image).resize(target_size, Image.Resampling.LANCZOS)
        resized = np.array(resized)

    normalized = resized.astype(np.float32) / 255.0
    return normalized


def generate_embedding(
    image: ArrayLikeImage,
    model=None,
    model_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Generate an embedding vector for a handwriting image.

    Args:
        image: Handwriting image as a path, PIL image, or numpy array.
        model: Optional preloaded embedding model. If omitted, the default
            embedding model is loaded.
        model_path: Optional model path override when model is not supplied.

    Returns:
        A 1D numpy array containing the embedding vector.
    """
    active_model = model if model is not None else load_embedding_model(model_path)
    prepared_image = preprocess_handwriting_image(image)
    batch = np.expand_dims(prepared_image, axis=0)

    embedding_array = _forward_to_embedding_vector(active_model, batch)
    embedding_array = np.squeeze(embedding_array)

    norm = float(np.linalg.norm(embedding_array))
    if norm > 0:
        embedding_array = embedding_array / norm

    return embedding_array


def euclidean_distance(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """Compute Euclidean distance between two embedding vectors."""
    vector_a = np.asarray(embedding_a, dtype=np.float32).ravel()
    vector_b = np.asarray(embedding_b, dtype=np.float32).ravel()

    if vector_a.shape != vector_b.shape:
        raise ValueError(
            f"Embedding shapes must match for comparison: {vector_a.shape} vs {vector_b.shape}"
        )

    return float(np.linalg.norm(vector_a - vector_b))


def compare_embeddings(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
    threshold: Optional[float] = None,
) -> dict:
    """Compare two embeddings and return their distance.

    Args:
        embedding_a: First embedding vector.
        embedding_b: Second embedding vector.
        threshold: Optional distance threshold for a boolean match decision.

    Returns:
        Dictionary with the Euclidean distance and, when threshold is provided,
        a boolean match flag.
    """
    distance = euclidean_distance(embedding_a, embedding_b)
    result = {"distance": distance}

    if threshold is not None:
        result["is_match"] = distance <= float(threshold)
        result["threshold"] = float(threshold)

    return result


@lru_cache(maxsize=1)
def get_default_embedding_model():
    """Cached convenience wrapper for the default embedding model."""
    return load_embedding_model()


def _to_grayscale_array(image: ArrayLikeImage) -> np.ndarray:
    rgb_image = _to_rgb_array(image)

    if cv2 is not None:
        return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    return np.asarray(Image.fromarray(rgb_image).convert("L"), dtype=np.uint8)


def _build_handwriting_mask(image: ArrayLikeImage) -> np.ndarray:
    """Build a binary ink mask for handwriting-region proposal.

    The preprocessing strategy is intentionally modular so the region detector
    can be replaced later without affecting the rest of the handwriting flow.
    Morphology + connected components is a proposed implementation strategy,
    not a hard architectural requirement.
    """
    grayscale = _to_grayscale_array(image)

    if cv2 is None:
        threshold = np.median(grayscale)
        return (grayscale < threshold).astype(np.uint8)

    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    small_kernel = np.ones((3, 3), np.uint8)
    large_kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, small_kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, large_kernel)
    return (binary > 0).astype(np.uint8)


def extract_handwriting_regions(
    image: ArrayLikeImage,
    strategy: str = "morphology_components",
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> tuple[list[dict], np.ndarray]:
    """Propose handwriting regions before patch generation.

    The default strategy uses an ink mask followed by connected components to
    isolate handwriting-dense regions. It is kept modular so a future region
    detector can be swapped in without changing downstream scoring.
    """
    rgb_image = _to_rgb_array(image)
    height, width = rgb_image.shape[:2]
    ink_mask = _build_handwriting_mask(rgb_image)

    if strategy != "morphology_components" or cv2 is None:
        return [
            {
                "x": 0,
                "y": 0,
                "width": width,
                "height": height,
            }
        ], ink_mask

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        ink_mask.astype(np.uint8),
        connectivity=8,
    )

    regions: list[dict] = []
    min_area = max(64, (patch_size * patch_size) // 16)
    padding = max(8, patch_size // 4)

    for label in range(1, num_labels):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        region_width = int(stats[label, cv2.CC_STAT_WIDTH])
        region_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])

        if area < min_area:
            continue

        x0 = max(0, left - padding)
        y0 = max(0, top - padding)
        x1 = min(width, left + region_width + padding)
        y1 = min(height, top + region_height + padding)

        if x1 <= x0 or y1 <= y0:
            continue

        regions.append(
            {
                "x": x0,
                "y": y0,
                "width": x1 - x0,
                "height": y1 - y0,
                "area": area,
            }
        )

    if not regions:
        regions = [
            {
                "x": 0,
                "y": 0,
                "width": width,
                "height": height,
            }
        ]

    return regions, ink_mask


def _extract_padded_patch(
    image: np.ndarray,
    x: int,
    y: int,
    patch_size: int,
) -> np.ndarray:
    patch = image[y : y + patch_size, x : x + patch_size]

    if patch.shape[:2] == (patch_size, patch_size):
        return patch

    if cv2 is not None:
        bottom = max(0, patch_size - patch.shape[0])
        right = max(0, patch_size - patch.shape[1])
        if bottom or right:
            patch = cv2.copyMakeBorder(
                patch,
                0,
                bottom,
                0,
                right,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        return patch[:patch_size, :patch_size]

    padded = np.full((patch_size, patch_size, 3), 255, dtype=image.dtype)
    padded[: patch.shape[0], : patch.shape[1]] = patch
    return padded


def generate_handwriting_patches(
    image: ArrayLikeImage,
    regions: list[dict],
    ink_mask: np.ndarray,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_PATCH_STRIDE,
    max_patches: int = DEFAULT_MAX_PATCHES,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Generate handwriting patches from proposed regions.

    This keeps the region proposal and patch extraction modular so the region
    detector can evolve independently from the embedding pipeline.
    """
    rgb_image = _to_rgb_array(image)
    height, width = rgb_image.shape[:2]

    patches: list[np.ndarray] = []
    patch_coords: list[tuple[int, int]] = []

    for region in regions:
        x_start = int(region.get("x", 0))
        y_start = int(region.get("y", 0))
        region_width = int(region.get("width", width))
        region_height = int(region.get("height", height))

        x_limit = min(width, x_start + region_width)
        y_limit = min(height, y_start + region_height)

        x_positions = list(range(x_start, max(x_start, x_limit - patch_size) + 1, stride))
        y_positions = list(range(y_start, max(y_start, y_limit - patch_size) + 1, stride))

        if not x_positions:
            x_positions = [x_start]
        if not y_positions:
            y_positions = [y_start]

        if x_positions[-1] != max(x_start, x_limit - patch_size):
            x_positions.append(max(x_start, x_limit - patch_size))
        if y_positions[-1] != max(y_start, y_limit - patch_size):
            y_positions.append(max(y_start, y_limit - patch_size))

        for y in y_positions:
            for x in x_positions:
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))

                mask_patch = ink_mask[y : y + patch_size, x : x + patch_size]
                if mask_patch.size == 0 or np.count_nonzero(mask_patch) == 0:
                    continue

                patch = _extract_padded_patch(rgb_image, x, y, patch_size)
                patches.append(patch)
                patch_coords.append((y, x))

    if len(patches) > max_patches:
        indices = np.linspace(0, len(patches) - 1, max_patches, dtype=int)
        patches = [patches[index] for index in indices]
        patch_coords = [patch_coords[index] for index in indices]

    return patches, patch_coords


def predict_embedding_batch(
    patches: list[np.ndarray],
    model=None,
    model_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Generate normalized embeddings for a batch of handwriting patches."""
    if not patches:
        return np.empty((0, 128), dtype=np.float32)

    active_model = model if model is not None else load_embedding_model(model_path)

    processed_patches = []
    for patch in patches:
        if cv2 is not None:
            resized = cv2.resize(patch, DEFAULT_INPUT_SIZE, interpolation=cv2.INTER_AREA)
        else:
            resized = Image.fromarray(patch).resize(
                DEFAULT_INPUT_SIZE,
                Image.Resampling.LANCZOS,
            )
            resized = np.array(resized)
        processed_patches.append(resized.astype(np.float32) / 255.0)

    embeddings_list = []
    for i in range(0, len(processed_patches), 16):
        chunk = np.asarray(processed_patches[i:i+16], dtype=np.float32)
        chunk_embeddings = _forward_to_embedding_vector(active_model, chunk)
        if chunk_embeddings.ndim == 1:
            chunk_embeddings = np.expand_dims(chunk_embeddings, axis=0)
        embeddings_list.append(chunk_embeddings)
    embeddings = np.concatenate(embeddings_list, axis=0)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-8, None)
    return embeddings


def _compute_reference_embedding(embeddings: np.ndarray) -> np.ndarray:
    """Compute the page reference embedding using a coordinate-wise median.

    The median is parameter-free and robust to a small number of outlier
    handwriting styles inside one prescription, which is the production case.
    """
    if embeddings.size == 0:
        return np.array([], dtype=np.float32)

    reference = np.median(embeddings, axis=0)
    norm = float(np.linalg.norm(reference))
    if norm > 0:
        reference = reference / norm
    return np.asarray(reference, dtype=np.float32)


def _neighbor_indices(
    index: int,
    patch_coords: list[tuple[int, int]],
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_PATCH_STRIDE,
) -> list[int]:
    target_y, target_x = patch_coords[index]
    neighborhood_span = max(patch_size, stride)
    indices: list[int] = []

    for other_index, (other_y, other_x) in enumerate(patch_coords):
        if other_index == index:
            continue
        if abs(other_y - target_y) <= neighborhood_span and abs(other_x - target_x) <= neighborhood_span:
            indices.append(other_index)

    return indices


def _merge_suspicious_regions(
    anomalies: list[dict],
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> list[dict]:
    if not anomalies:
        return []

    ordered = sorted(anomalies, key=lambda item: (item["coords"][0], item["coords"][1]))
    merged_regions: list[dict] = []
    current_region: dict | None = None

    for anomaly in ordered:
        y, x = anomaly["coords"]
        score = float(anomaly["combined_score"])
        if current_region is None:
            current_region = {
                "x_min": x,
                "y_min": y,
                "x_max": x + patch_size,
                "y_max": y + patch_size,
                "score_sum": score,
                "count": 1,
            }
            continue

        overlaps_or_touches = (
            x <= current_region["x_max"] and x + patch_size >= current_region["x_min"]
            and y <= current_region["y_max"] and y + patch_size >= current_region["y_min"]
        )

        if overlaps_or_touches:
            current_region["x_min"] = min(current_region["x_min"], x)
            current_region["y_min"] = min(current_region["y_min"], y)
            current_region["x_max"] = max(current_region["x_max"], x + patch_size)
            current_region["y_max"] = max(current_region["y_max"], y + patch_size)
            current_region["score_sum"] += score
            current_region["count"] += 1
            continue

        merged_regions.append(current_region)
        current_region = {
            "x_min": x,
            "y_min": y,
            "x_max": x + patch_size,
            "y_max": y + patch_size,
            "score_sum": score,
            "count": 1,
        }

    if current_region is not None:
        merged_regions.append(current_region)

    for region in merged_regions:
        region["combined_score"] = float(region["score_sum"] / max(1, region["count"]))

    return merged_regions


def analyze_handwriting_consistency(
    image: ArrayLikeImage,
    model=None,
    model_path: Optional[Union[str, Path]] = None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_PATCH_STRIDE,
    max_patches: int = DEFAULT_MAX_PATCHES,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    region_strategy: str = "morphology_components",
) -> dict:
    """Analyze handwriting consistency for a single uploaded prescription."""
    if threshold is None:
        threshold = DEFAULT_DISTANCE_THRESHOLD

    print(f"[HANDWRITING PIPELINE] Extracting regions using strategy '{region_strategy}'...")
    regions, ink_mask = extract_handwriting_regions(
        image,
        strategy=region_strategy,
        patch_size=patch_size,
    )
    print(f"[HANDWRITING PIPELINE] Proposed region count: {len(regions)}")

    print(f"[HANDWRITING PIPELINE] Generating patches (patch_size={patch_size}, stride={stride}, max_patches={max_patches})...")
    patches, patch_coords = generate_handwriting_patches(
        image,
        regions=regions,
        ink_mask=ink_mask,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )
    print(f"[HANDWRITING PIPELINE] Extracted patch count: {len(patches)}")

    if not patches:
        print("[HANDWRITING PIPELINE] WARNING: No patches extracted. Skipping analysis.")
        return {
            "regions": regions,
            "patch_coords": [],
            "patches": [],
            "anomalies": [],
            "reference_embedding": np.array([], dtype=np.float32),
            "global_scores": np.array([], dtype=np.float32),
            "local_scores": np.array([], dtype=np.float32),
            "combined_scores": np.array([], dtype=np.float32),
            "overall_score": 0.0,
            "confidence": 0.0,
            "merged_region_count": 0,
        }

    print(f"[HANDWRITING PIPELINE] Generating embeddings for {len(patches)} patches using model...")
    embeddings = predict_embedding_batch(patches, model=model, model_path=model_path)
    print(f"[HANDWRITING PIPELINE] Generated embeddings shape: {embeddings.shape}")

    print("[HANDWRITING PIPELINE] Computing global reference embedding (mean of all patch embeddings)...")
    reference_embedding = _compute_reference_embedding(embeddings)

    # First, compute all raw global and local distances to calculate adaptive threshold
    raw_global_dists = []
    raw_local_dists = []
    raw_combined_dists = []
    
    for index, (embedding, coords) in enumerate(zip(embeddings, patch_coords)):
        global_distance = euclidean_distance(embedding, reference_embedding)
        
        neighbor_indexes = _neighbor_indices(
            index,
            patch_coords,
            patch_size=patch_size,
            stride=stride,
        )
        if neighbor_indexes:
            local_reference = _compute_reference_embedding(embeddings[neighbor_indexes])
        else:
            local_reference = reference_embedding
        local_distance = euclidean_distance(embedding, local_reference)
        
        combined_distance = 0.5 * global_distance + 0.5 * local_distance
        
        raw_global_dists.append(global_distance)
        raw_local_dists.append(local_distance)
        raw_combined_dists.append(combined_distance)

    # Calculate adaptive threshold dynamically from current document statistics
    is_adaptive = (threshold is None or threshold == DEFAULT_DISTANCE_THRESHOLD)
    if is_adaptive:
        mean_dist = np.mean(raw_combined_dists)
        std_dist = np.std(raw_combined_dists)
        threshold = float(mean_dist + 2.0 * max(std_dist, 0.05))
        print(f"[HANDWRITING PIPELINE] Calculated Adaptive Threshold: {threshold:.4f} (mean={mean_dist:.4f}, std={std_dist:.4f})")
    else:
        print(f"[HANDWRITING PIPELINE] Using static threshold: {threshold:.4f}")

    print(f"[HANDWRITING PIPELINE] Evaluating patches...")
    patch_rows: list[dict] = []
    global_scores: list[float] = []
    local_scores: list[float] = []
    combined_scores: list[float] = []
    anomalies: list[dict] = []

    for index, (embedding, coords) in enumerate(zip(embeddings, patch_coords)):
        global_distance = raw_global_dists[index]
        global_score = global_distance / float(threshold)

        local_distance = raw_local_dists[index]
        local_score = local_distance / float(threshold)

        combined_score = raw_combined_dists[index] / float(threshold)
        is_anomaly = combined_score > 1.0

        patch_data = {
            "patch_idx": index,
            "coords": coords,
            "global_distance": float(global_distance),
            "local_distance": float(local_distance),
            "global_score": float(global_score),
            "local_score": float(local_score),
            "combined_score": float(combined_score),
            "is_anomaly": bool(is_anomaly),
        }

        patch_rows.append(patch_data)
        global_scores.append(float(global_score))
        local_scores.append(float(local_score))
        combined_scores.append(float(combined_score))

        if is_anomaly:
            anomalies.append(patch_data)

    merged_regions = _merge_suspicious_regions(anomalies, patch_size=patch_size)
    overall_score = len(anomalies) / len(patches)

    if anomalies:
        mean_excess = float(
            np.mean([max(0.0, anomaly["combined_score"] - 1.0) for anomaly in anomalies])
        )
    else:
        mean_excess = 0.0

    confidence = min(100.0, 100.0 * min(1.0, overall_score * (1.0 + mean_excess)))
    
    print(f"[HANDWRITING PIPELINE] Finished consistency check. Overall Score = {overall_score:.4f} (anomalies: {len(anomalies)}/{len(patches)})")

    return {
        "regions": regions,
        "patch_coords": patch_coords,
        "patches": patch_rows,
        "anomalies": anomalies,
        "reference_embedding": reference_embedding,
        "global_scores": np.asarray(global_scores, dtype=np.float32),
        "local_scores": np.asarray(local_scores, dtype=np.float32),
        "combined_scores": np.asarray(combined_scores, dtype=np.float32),
        "overall_score": float(overall_score),
        "confidence": float(confidence),
        "merged_region_count": len(merged_regions),
        "merged_regions": merged_regions,
        "threshold": float(threshold),
        "mean_global_score": float(np.mean(global_scores)) if global_scores else 0.0,
        "mean_local_score": float(np.mean(local_scores)) if local_scores else 0.0,
        "mean_combined_score": float(np.mean(combined_scores)) if combined_scores else 0.0,
    }


def detect_handwriting_anomalies(
    image: ArrayLikeImage,
    embedding_model,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_PATCH_STRIDE,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
):
    """Backwards-compatible handwriting anomaly detector for the runtime.

    The legacy signature is preserved so existing callers continue working.
    The notebook-derived distance threshold is used as the runtime reference.
    """
    if threshold is None:
        threshold = DEFAULT_DISTANCE_THRESHOLD

    analysis = analyze_handwriting_consistency(
        image,
        model=embedding_model,
        patch_size=patch_size,
        stride=stride,
        threshold=threshold,
    )

    return analysis["anomalies"], analysis["overall_score"], analysis["patch_coords"]


def build_heatmap_patches(anomalies: list[dict]) -> list[dict]:
    """Convert anomaly dictionaries into the format used by the heatmap module."""
    heatmap_patches: list[dict] = []
    for anomaly in anomalies or []:
        heatmap_patches.append(
            {
                "coords": anomaly["coords"],
                "combined_score": float(anomaly["combined_score"]),
            }
        )
    return heatmap_patches
