"""
🔍 Optical Character Recognition (OCR) Module for MedForge
Primary engine  : Google Gemini Vision API (gemini-1.5-flash)
Fallback engine : Tesseract OCR (pytesseract)

Engine selection:
  - If GEMINI_API_KEY environment variable is set, Gemini is used.
  - If Gemini is unavailable / API call fails, Tesseract is used automatically.
  - If both fail, an empty string is returned — the pipeline continues safely.

Function signatures and return types are identical to the original Tesseract
implementation so no other module needs any change.
"""

import os
import sys
from typing import Dict, List, Optional, Union

import cv2
import numpy as np
from PIL import Image as PILImage

# ====== GEMINI SDK IMPORT ======
# Use the current google-genai SDK: pip install google-genai
# (google.generativeai is the old deprecated package — do not use it)
try:
    from google import genai
    from google.genai import types as genai_types
    _GEMINI_SDK_AVAILABLE = True
except ImportError:
    _GEMINI_SDK_AVAILABLE = False

# ====== TESSERACT IMPORT (kept as fallback) ======
try:
    import pytesseract
    _TESSERACT_AVAILABLE = True
    # Configure Tesseract path for Windows systems only.
    if sys.platform == "win32":
        _windows_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(_windows_path):
            pytesseract.pytesseract.tesseract_cmd = _windows_path
except ImportError:
    _TESSERACT_AVAILABLE = False

# ====== TESSERACT CONFIG STRINGS (kept for fallback compatibility) ======
OCR_CONFIG_STRUCTURED = "--oem 3 --psm 6"        # OEM=3 (neural), PSM=6 (uniform block of text)
OCR_CONFIG_MEDICAL    = "--oem 3 --psm 6 -l eng"  # Optimized for medical documents
OCR_CONFIG_TABLE      = "--oem 3 --psm 4"         # PSM=4 (single column, variable size text)

# ====== GEMINI MODEL CONFIGURATION ======
# gemini-3.5-flash: fast, multimodal, active developer free tier in 2026.
GEMINI_MODEL_NAME = "gemini-3.5-flash"

# Environment variable name where the caller stores their API key.
# Set it with:  export GEMINI_API_KEY="your-key-here"   (Linux/macOS)
#               $env:GEMINI_API_KEY="your-key-here"     (Windows PowerShell)
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

# ====== GEMINI OCR PROMPT ======
# Strict transcription-only prompt — no interpretation, no spell correction.
_GEMINI_OCR_PROMPT = (
    "You are an OCR transcription engine for handwritten medical prescriptions.\n\n"
    "Transcribe every visible handwritten and printed character exactly as it appears "
    "in the image.\n\n"
    "Requirements:\n"
    "- Preserve the original spelling, abbreviations, capitalization, punctuation, "
    "numbers, symbols, and line breaks.\n"
    "- Do not correct spelling.\n"
    "- Do not expand abbreviations.\n"
    "- Do not normalize medicine names or medical terminology.\n"
    "- Do not interpret, explain, summarize, or analyze the prescription.\n"
    "- Do not generate text that is not supported by the visible image.\n"
    "- If any word or character cannot be read with reasonable confidence, "
    "output \"[UNCLEAR]\" instead of guessing.\n\n"
    "Return only the extracted text."
)


# ======================================================================
# SECTION 1 — IMAGE UTILITIES
# (Identical to original; used by both the Gemini and Tesseract engines)
# ======================================================================

def _safe_load_image(image_path: str) -> Optional[np.ndarray]:
    """
    Safely load an image from file path.

    Args:
        image_path: Path to image file

    Returns:
        numpy array if successful, None if failed
    """
    try:
        if not os.path.exists(image_path):
            print(f"⚠️  Image file not found: {image_path}")
            return None

        image = cv2.imread(image_path)

        if image is None:
            print(f"⚠️  Failed to load image: {image_path}")
            return None

        return image

    except Exception as e:
        print(f"⚠️  Error loading image: {str(e)}")
        return None


def _is_valid_image(image) -> bool:
    """
    Validate if input is a valid numpy image array.

    Args:
        image: Object to validate

    Returns:
        True if valid image array, False otherwise
    """
    try:
        if not isinstance(image, np.ndarray):
            return False
        # Must have at least 2 dimensions (height, width)
        if len(image.shape) < 2:
            return False
        # Must be at least 10x10 pixels
        if image.shape[0] < 10 or image.shape[1] < 10:
            return False
        return True
    except Exception:
        return False


# ======================================================================
# SECTION 2 — IMAGE PREPROCESSING
# ======================================================================

def _preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Apply light preprocessing to improve Tesseract OCR accuracy.

    Steps:
    1. Convert to grayscale
    2. Apply Otsu threshold for better text contrast

    NOTE: This preprocessing is used ONLY by the Tesseract fallback engine.
    Gemini Vision receives the original BGR image because binarising the image
    discards colour and texture information that Gemini relies on for accurate
    handwriting recognition.

    Args:
        image: Input numpy image array (BGR format from cv2 or any format)

    Returns:
        Preprocessed image (grayscale with Otsu threshold applied)
    """
    try:
        # Convert to grayscale based on the number of channels
        if len(image.shape) == 2:
            gray = image
        elif len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

        # Otsu's automatic threshold selection for binary contrast
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    except Exception as e:
        print(f"⚠️  Preprocessing error: {str(e)}. Using original image.")
        return image


def _numpy_to_pil(image: np.ndarray) -> PILImage.Image:
    """
    Convert a numpy BGR or grayscale image array to a PIL Image (RGB).

    Gemini Vision API accepts PIL Image objects directly.
    OpenCV uses BGR channel order; PIL uses RGB — this function handles
    the conversion so the colour channels are correct.

    Args:
        image: numpy array in BGR or grayscale format

    Returns:
        PIL Image in RGB format
    """
    if len(image.shape) == 2:
        # Grayscale — convert to RGB so Gemini receives a standard 3-channel image
        return PILImage.fromarray(image).convert("RGB")
    elif image.shape[2] == 4:
        # BGRA — convert to RGBA, then drop alpha
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        return PILImage.fromarray(rgba).convert("RGB")
    else:
        # Standard BGR — swap channels to RGB for PIL
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return PILImage.fromarray(rgb)


# ======================================================================
# SECTION 3 — GEMINI OCR ENGINE (PRIMARY)
# ======================================================================

def _get_gemini_api_key() -> Optional[str]:
    """
    Read the Gemini API key from the GEMINI_API_KEY environment variable.

    Returns:
        API key string if set, None otherwise
    """
    key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    return key if key else None


def _is_gemini_available() -> bool:
    """
    Check if the Gemini OCR engine is ready to use.

    Both conditions must be true:
    1. google-generativeai SDK is installed.
    2. GEMINI_API_KEY environment variable is set and non-empty.

    Returns:
        True if Gemini can be used, False otherwise
    """
    return _GEMINI_SDK_AVAILABLE and bool(_get_gemini_api_key())


def _extract_text_with_gemini(image: np.ndarray) -> Optional[str]:
    """
    Send a BGR numpy image to Gemini Vision API for OCR transcription.

    The original (non-binarised) image is sent to Gemini because the model
    benefits from colour and texture information when reading handwriting.
    The Otsu preprocessing used by Tesseract is intentionally NOT applied here.

    Args:
        image: BGR numpy image array (as loaded by cv2.imread)

    Returns:
        Extracted text string if successful.
        None if the API call failed — triggers Tesseract fallback in caller.
    """
    api_key = _get_gemini_api_key()
    if not api_key:
        print("⚠️  GEMINI_API_KEY not set. Falling back to Tesseract.")
        return None

    if not _GEMINI_SDK_AVAILABLE:
        print("⚠️  google-generativeai not installed. Falling back to Tesseract.")
        return None

    try:
        # Initialise the google.genai client with the API key from the environment.
        # The SDK handles versioning and routing automatically for 2.x models.
        client = genai.Client(api_key=api_key)

        # Convert the numpy BGR array to a PIL RGB image for the API
        pil_image = _numpy_to_pil(image)

        # Build the request contents: strict OCR prompt + image
        # The new SDK accepts PIL Images directly in the content list.
        contents = [
            _GEMINI_OCR_PROMPT,
            pil_image,
        ]

        # Send the request to Gemini Vision
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=contents,
        )

        extracted = response.text

        if extracted is None:
            print("WARNING: Gemini returned an empty response.")
            return None

        return extracted.strip()

    except Exception as e:
        # Catch all API errors: network failures, auth errors, quota exceeded, etc.
        print(f"WARNING: Gemini OCR API call failed: {str(e)}")
        return None


# ======================================================================
# SECTION 4 — TESSERACT FALLBACK ENGINE
# ======================================================================

def _extract_text_with_tesseract(image: np.ndarray, config_mode: str = "medical") -> Optional[str]:
    """
    Extract text from an image using Tesseract OCR.

    This is the fallback engine used when Gemini is unavailable or fails.
    Applies Otsu preprocessing before running Tesseract (same as original).

    Args:
        image: BGR numpy image array
        config_mode: Tesseract configuration mode:
            - "medical" (default): --oem 3 --psm 6 -l eng
            - "structured": --oem 3 --psm 6
            - "table": --oem 3 --psm 4

    Returns:
        Extracted text string if successful.
        None if Tesseract failed — caller returns empty string.
    """
    if not _TESSERACT_AVAILABLE:
        print("⚠️  pytesseract not installed. Cannot use Tesseract fallback.")
        return None

    # Select Tesseract config string based on the requested mode
    if config_mode == "medical":
        ocr_config = OCR_CONFIG_MEDICAL
    elif config_mode == "table":
        ocr_config = OCR_CONFIG_TABLE
    else:
        ocr_config = OCR_CONFIG_STRUCTURED

    try:
        # Apply Otsu preprocessing — binary contrast helps Tesseract's LSTM engine
        processed = _preprocess_image(image)

        extracted = pytesseract.image_to_string(processed, config=ocr_config)
        return extracted.strip()

    except Exception as e:
        print(f"⚠️  Tesseract OCR failed: {str(e)}")
        return None


# ======================================================================
# SECTION 5 — PUBLIC API
# (Identical signatures to the original module — no downstream changes needed)
# ======================================================================

def extract_text_from_image(
    image_input: Union[str, np.ndarray],
    config_mode: str = "medical"
) -> Dict[str, str]:
    """
    Extract text from an image using OCR.

    Primary engine  : Google Gemini Vision API (if GEMINI_API_KEY is set)
    Fallback engine : Tesseract OCR (if Gemini is unavailable or fails)

    Supports:
    - File paths (string)
    - Numpy image arrays (from cv2.imread or PDF page conversion)

    Args:
        image_input: Either:
            - File path (str): Path to image file (JPG, PNG, etc.)
            - Numpy array: Image array (from cv2.imread or PIL conversion)
        config_mode: OCR configuration hint (used by Tesseract fallback only):
            - "medical" (default): Optimized for medical documents
            - "structured": General structured text extraction
            - "table": For table/column-based layouts
            Note: Gemini always uses the strict medical OCR prompt regardless
            of config_mode.

    Returns:
        Dictionary with extracted text:
        {
            "text": extracted_text_string
        }
        Returns {"text": ""} on any failure — never raises an exception.

    Example:
        >>> # From file path
        >>> result = extract_text_from_image("prescription.jpg")
        >>> print(result["text"])

        >>> # From numpy array
        >>> import cv2
        >>> img = cv2.imread("document.png")
        >>> result = extract_text_from_image(img, config_mode="medical")
        >>> print(result["text"])

        >>> # With different config (Tesseract fallback mode)
        >>> result = extract_text_from_image(img, config_mode="table")
    """
    try:
        # ========== STEP 1: LOAD / VALIDATE IMAGE ==========

        if isinstance(image_input, str):
            # Input is a file path — load it with OpenCV
            image = _safe_load_image(image_input)
            if image is None:
                return {"text": ""}

        elif isinstance(image_input, np.ndarray):
            # Input is already a numpy array
            if not _is_valid_image(image_input):
                print("⚠️  Invalid image array provided")
                return {"text": ""}
            image = image_input

        else:
            print(f"⚠️  Unsupported input type: {type(image_input)}")
            return {"text": ""}

        # ========== STEP 2: PRIMARY ENGINE — GEMINI VISION ==========

        if _is_gemini_available():
            print("  [Gemini] Using Gemini Vision API for OCR...")
            gemini_text = _extract_text_with_gemini(image)

            if gemini_text is not None:
                # Gemini succeeded — return without going to Tesseract
                return {"text": gemini_text}

            # Gemini call returned None (API error) — fall through to Tesseract
            print("  [Fallback] Gemini failed. Falling back to Tesseract OCR...")

        else:
            print("  [Info] Gemini unavailable (key not set or SDK missing). Using Tesseract...")

        # ========== STEP 3: FALLBACK ENGINE — TESSERACT ==========

        tesseract_text = _extract_text_with_tesseract(image, config_mode=config_mode)

        if tesseract_text is not None:
            return {"text": tesseract_text}

        # ========== STEP 4: BOTH ENGINES FAILED ==========

        print("⚠️  All OCR engines failed. Returning empty text.")
        return {"text": ""}

    except Exception as e:
        print(f"⚠️  Unexpected error in OCR extraction: {str(e)}")
        return {"text": ""}


def extract_text_from_images(image_inputs: list, config_mode: str = "medical") -> list:
    """
    Extract text from multiple images in batch.

    Processes each image individually using extract_text_from_image().

    Args:
        image_inputs: List of image paths or numpy arrays
        config_mode: OCR configuration mode (see extract_text_from_image)

    Returns:
        List of dictionaries with extracted text from each image:
        [{"text": "..."}, {"text": "..."}, ...]

    Example:
        >>> images = ["img1.jpg", "img2.jpg"]
        >>> results = extract_text_from_images(images, config_mode="medical")
        >>> for result in results:
        ...     print(result["text"])
    """
    results: List[Dict[str, str]] = []

    try:
        for image_input in image_inputs:
            result = extract_text_from_image(image_input, config_mode=config_mode)
            results.append(result)

    except Exception as e:
        print(f"⚠️  Batch processing error: {str(e)}")

    return results


def is_ocr_available() -> bool:
    """
    Check if at least one OCR engine is ready to use.

    Checks Gemini first (primary), then Tesseract (fallback).

    Returns:
        True if either Gemini or Tesseract is available, False if neither
    """
    # Gemini is available if the SDK is installed AND the API key is set
    if _is_gemini_available():
        return True

    # Tesseract is available if pytesseract is installed AND the binary exists
    if _TESSERACT_AVAILABLE:
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            pass

    return False


# ======================================================================
# SECTION 6 — INITIALIZATION / SELF-TEST
# ======================================================================

if __name__ == "__main__":
    print("[OK] OCR Module loaded successfully")
    print(f"     Primary engine  : Gemini Vision API ({GEMINI_MODEL_NAME})")
    print(f"     Fallback engine : Tesseract OCR")
    print()

    # Check Gemini availability
    if _GEMINI_SDK_AVAILABLE:
        api_key = _get_gemini_api_key()
        if api_key:
            print(f"[OK] Gemini SDK installed | API key found in {GEMINI_API_KEY_ENV}")
        else:
            print(f"[WARNING] Gemini SDK installed but {GEMINI_API_KEY_ENV} is not set.")
            print(f"   Set it with:  $env:{GEMINI_API_KEY_ENV}='your-api-key'  (PowerShell)")
            print(f"   Or:           set {GEMINI_API_KEY_ENV}=your-api-key       (CMD)")
    else:
        print("[WARNING] google-genai not installed.")
        print("   Run: pip install google-genai")

    # Check Tesseract fallback
    if _TESSERACT_AVAILABLE:
        try:
            version = pytesseract.get_tesseract_version()
            print(f"[OK] Tesseract fallback available | Version: {version}")
        except Exception:
            print("[WARNING] pytesseract installed but Tesseract binary not found.")
    else:
        print("[WARNING] pytesseract not installed (Tesseract fallback unavailable).")

    print()
    print("Tesseract config modes (fallback only):")
    print(f"   medical    : {OCR_CONFIG_MEDICAL}")
    print(f"   structured : {OCR_CONFIG_STRUCTURED}")
    print(f"   table      : {OCR_CONFIG_TABLE}")
    print()
    print(f"Overall OCR available: {is_ocr_available()}")
