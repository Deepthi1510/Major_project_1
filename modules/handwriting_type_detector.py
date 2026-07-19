"""Handwriting type detector helper for MedForge.

Distinguishes between handwritten ink on paper and printed or digital form text.
"""

import numpy as np
import cv2
from typing import Dict, Any

def detect_handwriting_type(image_path: str) -> Dict[str, Any]:
    """
    Analyze document text patterns using Connected Component Analysis (CCA).
    Printed text has uniform character sizes (low coefficient of variation of component areas).
    Handwritten text has highly variable sizes and stroke connections (high CV of areas).
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: {
            "is_handwritten": bool,
            "handwriting_probability": float,
            "details": dict
        }
    """
    fallback_result = {
        "is_handwritten": True, # Fail-safe to handwriting to be safe
        "handwriting_probability": 0.5,
        "details": {"error": "could_not_load_image"}
    }
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            return fallback_result
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold to segment text/ink
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        if num_labels <= 5: # Not enough elements to judge
            return {
                "is_handwritten": False,
                "handwriting_probability": 0.0,
                "details": {"component_count": num_labels, "note": "Too few components to determine"}
            }
            
        # Get areas of components, ignoring background label 0 and extremely small noise
        areas = []
        min_area = 10
        max_area = (gray.shape[0] * gray.shape[1]) // 100 # Ignore huge background blobs
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if min_area < area < max_area:
                areas.append(area)
                
        if len(areas) < 5:
            return {
                "is_handwritten": False,
                "handwriting_probability": 0.0,
                "details": {"filtered_component_count": len(areas), "note": "Too few valid text components"}
            }
            
        areas = np.array(areas)
        mean_area = np.mean(areas)
        std_area = np.std(areas)
        
        # Coefficient of variation (CV) of component areas
        # Printed text characters are very uniform, so CV is low (usually 0.5 - 1.2)
        # Handwritten text has joined characters, variable spacing, and varying sizes, so CV is high (usually 1.3 - 2.5)
        area_cv = std_area / mean_area if mean_area > 0 else 0.0
        
        # Map CV to probability
        # Let's say CV <= 0.8 is 0% prob, CV >= 1.5 is 100% prob
        prob = np.clip((area_cv - 0.8) / (1.5 - 0.8), 0.0, 1.0)
        is_handwritten = bool(prob > 0.5)
        
        return {
            "is_handwritten": is_handwritten,
            "handwriting_probability": float(prob),
            "details": {
                "component_count": int(num_labels),
                "filtered_count": int(len(areas)),
                "area_cv": float(area_cv),
                "mean_area": float(mean_area),
                "std_area": float(std_area)
            }
        }
        
    except Exception as e:
        return {
            "is_handwritten": True,
            "handwriting_probability": 0.5,
            "details": {"error": str(e)}
        }
