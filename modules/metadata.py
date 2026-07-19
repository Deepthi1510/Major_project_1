"""PDF metadata extraction and scoring helpers."""

from typing import Dict, Tuple

try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False

from pdf_processor import extract_pdf_metadata, analyze_metadata


def analyze_pdf_metadata(pdf_path: str) -> Tuple[Dict[str, object], Dict[str, object]]:
    if not FITZ_AVAILABLE:
        print("⚠️  PyMuPDF/fitz not available. Metadata analysis skipped.")
        return {}, {}
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return {}, {}

    try:
        metadata = extract_pdf_metadata(doc)
        analysis = analyze_metadata(metadata)
        return metadata, analysis
    finally:
        doc.close()


def score_metadata(metadata_analysis: Dict[str, object]) -> float:
    if not metadata_analysis:
        return 0.5

    risk_level = str(metadata_analysis.get("risk_level") or "unknown").lower()
    suspicious = metadata_analysis.get("suspicious")

    if risk_level == "high":
        base = 0.9
    elif risk_level == "medium":
        base = 0.6
    elif risk_level == "low":
        base = 0.2
    else:
        base = 0.5

    if suspicious is False:
        base = min(base, 0.2)

    return float(base)
