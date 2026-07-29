"""
Drug Detection and Dosage Validation Module for MedForge.

New standalone file — does NOT modify any existing file.

Pipeline:
    OCR text (from modules/ocr.py)
        → line-by-line analysis
        → Indian medicines DB lookup (modules/data/indian_medicines.csv)
        → scispacy NER fallback (for generic names not in DB)
        → strength extraction (regex)
        → strength validation against known marketed strengths
        → flags + evidence generation
        → structured JSON result

Usage:
    from modules.drug_detection import analyze_prescription

    result = analyze_prescription(ocr_text)
    print(result["overall_status"])
    for drug in result["drugs_found"]:
        print(drug["flags"], drug["evidence"])

Possible flag values:
    VERIFIED            All checks passed.
    UNKNOWN_DRUG        Drug not found in DB or NLP model.
    UNKNOWN_BRAND       Brand not in DB but generic detected by scispacy.
    UNKNOWN_STRENGTH    Prescribed strength not in any known marketed formulation.
    STRENGTHS_UNKNOWN   Drug found but DB has no strength data for comparison.
    STRENGTH_MISSING    No strength value found in prescription line.
    FREQUENCY_MISSING   No frequency instruction (OD/BD/TDS etc.) found.
"""

from __future__ import annotations

import os
import re
import warnings
from typing import Any, Dict, List, Optional, Set, Tuple

warnings.filterwarnings("ignore")

# ── File paths ─────────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CSV_PATH = os.path.join(_THIS_DIR, "data", "indian_medicines.csv")

# ── Dosage form / filler words stripped when building DB lookup keys ───────────
_FORM_WORDS: Set[str] = {
    "tab", "tabs", "tablet", "tablets",
    "cap", "caps", "capsule", "capsules",
    "syrup", "syr", "cream", "inj", "injection",
    "inhaler", "suspension", "susp", "gel", "ointment",
    "solution", "sol", "spray", "patch", "sachet",
    "drops", "drop", "lotion", "powder",
    "forte", "plus", "sr", "xr", "er", "pr", "ds",
    "junior", "sugar", "free", "duo", "oral",
}

# ── Compiled regex patterns ────────────────────────────────────────────────────

# Strength with unit: "500mg", "2.5 ml", "100 mcg", "10 iu"
_STRENGTH_RE = re.compile(
    r"(\d+\.?\d*)\s*(mg|ml|mcg|iu|g|units?)\b",
    re.IGNORECASE,
)

# Frequency abbreviations and natural language phrases
_FREQ_RE = re.compile(
    r"\b(od|bd|tds|qid|sos|prn|stat|"
    r"once\s+daily|twice\s+daily|thrice\s+daily|"
    r"once\s+a\s+day|twice\s+a\s+day|thrice\s+a\s+day|"
    r"four\s+times\s+(a\s+)?(day|daily)|"
    r"\d+\s+times?\s+(a\s+)?(day|daily)|"
    r"weekly|fortnightly|monthly)\b",
    re.IGNORECASE,
)

# Duration: "7 days", "2 weeks", "1 month"
_DURATION_RE = re.compile(
    r"\b(\d+)\s*(day|days|week|weeks|month|months)\b",
    re.IGNORECASE,
)

# Map normalized frequency text → daily multiplier (None = cannot calculate)
_FREQ_MULTIPLIER: Dict[str, Optional[int]] = {
    "od": 1, "once daily": 1, "once a day": 1,
    "bd": 2, "twice daily": 2, "twice a day": 2,
    "tds": 3, "thrice daily": 3, "thrice a day": 3,
    "qid": 4, "four times a day": 4, "four times daily": 4,
    "sos": None, "prn": None, "stat": None,
    "weekly": None, "fortnightly": None, "monthly": None,
}

# Frequency terms and common instruction/form words that should never be matched as drug brand names in lookup_drug()
_DRUG_IGNORE_WORDS: Set[str] = {
    "od", "bd", "tds", "qid", "sos", "prn", "stat",
    "once daily", "twice daily", "thrice daily",
    "once a day", "twice a day", "thrice a day",
    "weekly", "fortnightly", "monthly",
    "daily", "day", "days", "once", "twice", "thrice",
    "time", "times", "every", "each", "night", "morning",
    "evening", "noon", "bedtime", "food", "water", "mouth",
    "oral", "tablet", "tablets", "capsule", "capsules",
    "syrup", "injection", "cream", "ointment", "gel", "drops"
}

# ── Module-level state (loaded once per process) ───────────────────────────────
_db_search: Dict[str, Dict] = {}   # search_key → entry dict
_db_base: Dict[str, Dict] = {}     # base_name  → aggregated entry dict
_db_ready: bool = False

_nlp = None
_nlp_ready: bool = False


# ══════════════════════════════════════════════════════════════════════════════
# Text normalisation helpers
# ══════════════════════════════════════════════════════════════════════════════

def _normalize(text: str) -> str:
    """
    Lowercase and collapse whitespace.
    Keeps alphanumeric characters and dots between digits (e.g. 0.25).
    """
    text = text.lower()
    # Remove everything that is not a letter, digit, space, or decimal dot
    text = re.sub(r"[^a-z0-9\s\.]", " ", text)
    # Remove dots that are NOT part of a decimal number (e.g. end-of-sentence dots)
    text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _search_key(drug_name: str) -> str:
    """
    Strip dosage-form filler words to create a DB search key.

    Examples:
        'augmentin 625 duo tablet'  →  'augmentin 625'
        'allegra 120mg tablet'      →  'allegra 120mg'
        'ascoril d plus syrup'      →  'ascoril d'
    """
    norm = _normalize(drug_name)
    tokens = [t for t in norm.split() if t not in _FORM_WORDS]
    return " ".join(tokens).strip()


def _base_name(drug_name: str) -> str:
    """
    Strip form words AND numeric/unit tokens to get the bare drug name.

    Examples:
        'augmentin 625 duo tablet'  →  'augmentin'
        'allegra 120mg tablet'      →  'allegra'
        'albendazole 400mg tablet'  →  'albendazole'
        'aciloc rd 20 tablet'       →  'aciloc rd'
    """
    sk = _search_key(drug_name)
    base = re.sub(
        r"\d+\.?\d*\s*(mg|ml|mcg|iu|g|units?)?\b", " ", sk, flags=re.IGNORECASE
    )
    return re.sub(r"\s+", " ", base).strip()


def _extract_strengths_from_name(name: str) -> Set[float]:
    """
    Extract numeric strength values from a drug name string.

    Handles:
    - Named units:  'allegra 120mg tablet'     →  {120.0}
    - No unit:      'augmentin 625 duo tablet'  →  {625.0}
    - Decimal:      'alprax 0.25 tablet'        →  {0.25}
    """
    strengths: Set[float] = set()

    # Priority 1: strength WITH a recognised unit
    for m in _STRENGTH_RE.finditer(name):
        try:
            strengths.add(float(m.group(1)))
        except ValueError:
            pass

    # Priority 2: any standalone number in the search key (brand number)
    if not strengths:
        sk = _search_key(name)
        for m in re.finditer(r"\b(\d+\.?\d*)\b", sk):
            try:
                strengths.add(float(m.group(1)))
            except ValueError:
                pass

    return strengths


# ══════════════════════════════════════════════════════════════════════════════
# Database loading  (runs once; results cached in module globals)
# ══════════════════════════════════════════════════════════════════════════════

def _load_database() -> bool:
    """
    Read indian_medicines.csv and build the two lookup dictionaries.
    Safe to call multiple times — only loads on the first call.
    """
    global _db_search, _db_base, _db_ready

    if _db_ready:
        return bool(_db_search)

    _db_ready = True  # mark attempted regardless of success

    if not os.path.exists(_CSV_PATH):
        print(f"[drug_detection] WARNING: CSV not found: {_CSV_PATH}")
        return False

    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(
            _CSV_PATH,
            usecols=["name", "Therapeutic Class", "Chemical Class", "Action Class"],
            dtype=str,
        )
        df["name"] = df["name"].fillna("").str.strip()

        for _, row in df.iterrows():
            drug_name: str = row["name"]
            if not drug_name:
                continue

            sk = _search_key(drug_name)
            bn = _base_name(drug_name)
            strengths = _extract_strengths_from_name(drug_name)

            if not sk:
                continue

            meta: Dict[str, Any] = {
                "original_name": drug_name,
                "therapeutic_class": str(row.get("Therapeutic Class") or "").strip(),
                "chemical_class":    str(row.get("Chemical Class")    or "").strip(),
                "action_class":      str(row.get("Action Class")      or "").strip(),
            }

            # Build search-key lookup
            if sk not in _db_search:
                _db_search[sk] = {**meta, "strengths": set()}
            _db_search[sk]["strengths"].update(strengths)

            # Build base-name lookup (aggregates all strengths for that drug)
            if bn not in _db_base:
                _db_base[bn] = {**meta, "known_strengths": set()}
            _db_base[bn]["known_strengths"].update(strengths)

        print(
            f"[drug_detection] SUCCESS: Database loaded — "
            f"{len(_db_search):,} search keys, "
            f"{len(_db_base):,} unique base drug names"
        )
        return True

    except Exception as exc:  # pragma: no cover
        print(f"[drug_detection] ERROR: Error loading database: {exc}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# Drug lookup functions
# ══════════════════════════════════════════════════════════════════════════════

def _is_pure_dosage_or_number(text: str) -> bool:
    """Check if the text is a pure number or dosage format (e.g. '500', '500mg')."""
    # Standalone integer or decimal
    if re.match(r"^\d+(?:\.\d+)?$", text):
        return True
    # Matches strength regex
    if _STRENGTH_RE.match(text):
        return True
    return False


def lookup_drug(text: str) -> Dict[str, Any]:
    """
    Search normalised OCR text against the Indian medicines database.

    Uses n-gram matching (up to 6 tokens). Longest match wins.

    Args:
        text: a single prescription line or full OCR text.

    Returns:
        Dict with match info (including 'known_strengths') if found,
        or empty dict if no match.
    """
    if not _db_search:
        return {}

    normalized = _normalize(text)
    tokens = normalized.split()

    best_key = ""
    best_entry: Dict[str, Any] = {}

    max_n = min(6, len(tokens))
    for n in range(max_n, 0, -1):
        for i in range(len(tokens) - n + 1):
            candidate = " ".join(tokens[i:i + n])
            if candidate in _DRUG_IGNORE_WORDS:
                continue
            if _is_pure_dosage_or_number(candidate):
                continue
            if candidate in _db_search and len(candidate) > len(best_key):
                best_key = candidate
                # Shallow copy to avoid mutating the global cache
                best_entry = {**_db_search[candidate]}
                best_entry["strengths"] = set(best_entry.get("strengths", set()))

    if best_entry:
        bn = _base_name(best_key)
        base_data = _db_base.get(bn, {})
        best_entry["known_strengths"] = sorted(
            base_data.get("known_strengths", set())
        )
        best_entry["matched_key"] = best_key
        best_entry["source"] = "database"
        best_entry["confidence"] = 1.0
        best_entry["found_in_db"] = True

    return best_entry


def _load_nlp():
    """Load scispacy NER model once; returns None if unavailable."""
    global _nlp, _nlp_ready
    if _nlp_ready:
        return _nlp
    _nlp_ready = True
    try:
        import spacy  # type: ignore
        _nlp = spacy.load("en_ner_bc5cdr_md")
    except Exception as exc:
        print(f"[drug_detection] WARNING: scispacy model unavailable: {exc}")
        _nlp = None
    return _nlp


def fallback_scispacy_lookup(text: str) -> List[Dict[str, Any]]:
    """
    Fallback: use scispacy NER to find CHEMICAL entities when DB lookup fails.

    Useful for generic drug names (e.g. 'Metformin', 'Warfarin') that appear
    in the prescription without an Indian brand name.

    Args:
        text: prescription line.

    Returns:
        List of detected CHEMICAL entities with available DB metadata.
    """
    nlp = _load_nlp()
    if nlp is None:
        return []

    results: List[Dict[str, Any]] = []
    try:
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ != "CHEMICAL":
                continue

            bn = _normalize(ent.text)
            base_data = _db_base.get(bn, {})

            results.append({
                "name_as_written": ent.text,
                "matched_key": bn,
                "original_name": base_data.get("original_name", ent.text),
                "therapeutic_class": base_data.get("therapeutic_class", ""),
                "chemical_class": base_data.get("chemical_class", ""),
                "known_strengths": sorted(
                    base_data.get("known_strengths", set())
                ),
                "source": "scispacy",
                "confidence": 0.80,
                "found_in_db": bool(base_data),
            })
    except Exception as exc:
        print(f"[drug_detection] WARNING: scispacy error: {exc}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Dosage extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_strength(text: str) -> Dict[str, Any]:
    """
    Extract the first strength (value + unit) found in text.

    Returns:
        {value: float, unit: str, raw: str}   — if found
        {value: None,  unit: None, raw: None}  — if not found

    Note: daily dose is NOT calculated here because SOS/PRN/liquid
    concentrations require additional patient context to be meaningful.
    """
    match = _STRENGTH_RE.search(text)
    if match:
        try:
            return {
                "value": float(match.group(1)),
                "unit":  match.group(2).lower(),
                "raw":   match.group(0).strip(),
            }
        except ValueError:
            pass
    return {"value": None, "unit": None, "raw": None}


def extract_frequency(text: str) -> Dict[str, Any]:
    """
    Extract frequency instruction from prescription text.

    Returns:
        {raw: str, times_per_day: int or None}
        times_per_day is None for SOS/PRN/weekly/monthly
        where a fixed daily count cannot be assumed.
    """
    match = _FREQ_RE.search(text)
    if not match:
        return {"raw": None, "times_per_day": None}

    raw = re.sub(r"\s+", " ", match.group(0).strip().lower())
    times_per_day = _FREQ_MULTIPLIER.get(raw)

    return {"raw": raw, "times_per_day": times_per_day}


def extract_duration(text: str) -> Dict[str, Any]:
    """
    Extract treatment duration from prescription text.

    Returns:
        {value: int, unit: str, raw: str}   — if found
        {value: None, unit: None, raw: None} — if not found
    """
    match = _DURATION_RE.search(text)
    if not match:
        return {"value": None, "unit": None, "raw": None}
    return {
        "value": int(match.group(1)),
        "unit":  match.group(2).lower(),
        "raw":   match.group(0).strip(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Strength validation
# ══════════════════════════════════════════════════════════════════════════════

def validate_strength(
    known_strengths: List[float],
    prescribed_value: Optional[float],
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """
    Compare prescribed strength against the DB's known marketed strengths.

    A 5% tolerance is applied to absorb minor OCR rounding differences
    (e.g. 500 vs 499.8).

    Args:
        known_strengths:  list of numeric strength values from the database.
        prescribed_value: numeric value extracted from OCR text.
        tolerance:        fractional tolerance (default 0.05 = 5%).

    Returns dict with one of these status values:
        STRENGTH_VERIFIED   Matches a known marketed strength.
        UNKNOWN_STRENGTH    Does not match — possible tampering or typo.
        STRENGTH_MISSING    No strength value found in prescription line.
        STRENGTHS_UNKNOWN   Drug found but DB has no strength data to compare.
    """
    if prescribed_value is None:
        return {
            "status": "STRENGTH_MISSING",
            "message": "No dosage strength found in prescription text",
            "prescribed": None,
            "known_strengths": known_strengths,
        }

    if not known_strengths:
        return {
            "status": "STRENGTHS_UNKNOWN",
            "message": (
                "Drug recognized but no strength data available in database "
                "for comparison"
            ),
            "prescribed": prescribed_value,
            "known_strengths": [],
        }

    for known in known_strengths:
        if known == 0:
            continue
        diff = abs(prescribed_value - known) / max(known, 1)
        if diff <= tolerance:
            return {
                "status": "STRENGTH_VERIFIED",
                "message": (
                    f"{prescribed_value} matches known marketed strength {known}"
                ),
                "prescribed": prescribed_value,
                "matched_strength": known,
                "known_strengths": known_strengths,
            }

    return {
        "status": "UNKNOWN_STRENGTH",
        "message": (
            f"Prescribed strength {prescribed_value} does not match any known "
            f"marketed strength {known_strengths}. "
            f"Verify with prescriber - possible OCR error or tampering."
        ),
        "prescribed": prescribed_value,
        "known_strengths": known_strengths,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Flag and evidence generation
# ══════════════════════════════════════════════════════════════════════════════

def _generate_flags(
    db_result: Dict[str, Any],
    scispacy_results: List[Dict[str, Any]],
    strength_val: Dict[str, Any],
    freq: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """
    Produce a flags list and a human-readable evidence list.

    flags    — machine-readable status codes (see module docstring).
    evidence — plain-English sentences suitable for a report or frontend.
    """
    flags: List[str] = []
    evidence: List[str] = []

    # ── Drug recognition ────────────────────────────────────────────────────
    if db_result:
        evidence.append(
            f"Drug recognized in Indian medicines database: "
            f"'{db_result.get('original_name', '')}' "
            f"(matched on: '{db_result.get('matched_key', '')}')"
        )
        tc = db_result.get("therapeutic_class", "")
        if tc:
            evidence.append(f"Therapeutic class: {tc}")
    elif scispacy_results:
        flags.append("UNKNOWN_BRAND")
        sp = scispacy_results[0]
        evidence.append(
            f"Brand name not found in Indian medicines database. "
            f"Generic entity detected by medical NLP: "
            f"'{sp.get('name_as_written', '')}' "
            f"(database match: {'yes' if sp.get('found_in_db') else 'no'})"
        )
    else:
        flags.append("UNKNOWN_DRUG")
        evidence.append(
            "Drug name not recognized in Indian medicines database "
            "or medical NLP model (scispacy)."
        )

    # ── Strength validation ─────────────────────────────────────────────────
    sv_status = strength_val.get("status", "")
    if sv_status == "STRENGTH_VERIFIED":
        evidence.append(
            f"Strength verified: {strength_val.get('message', '')}"
        )
    elif sv_status == "UNKNOWN_STRENGTH":
        flags.append("UNKNOWN_STRENGTH")
        evidence.append(f"WARNING: {strength_val.get('message', '')}")
    elif sv_status == "STRENGTH_MISSING":
        flags.append("STRENGTH_MISSING")
        evidence.append(
            "No dosage strength (e.g. 500mg, 2ml) found in prescription line."
        )
    elif sv_status == "STRENGTHS_UNKNOWN":
        flags.append("STRENGTHS_UNKNOWN")
        evidence.append(
            "Drug recognized but strength cannot be validated — "
            "no strength reference data in database for this drug."
        )

    # ── Frequency ────────────────────────────────────────────────────────────
    if freq.get("raw") is None:
        flags.append("FREQUENCY_MISSING")
        evidence.append(
            "No frequency instruction (OD / BD / TDS / SOS etc.) found in line."
        )

    # ── Overall ──────────────────────────────────────────────────────────────
    if not flags:
        flags.append("VERIFIED")

    return flags, evidence


# ══════════════════════════════════════════════════════════════════════════════
# Main public API
# ══════════════════════════════════════════════════════════════════════════════

def analyze_prescription(ocr_text: str) -> Dict[str, Any]:
    """
    Analyze OCR-extracted prescription text for drug names and dosage validity.

    Processes the text line by line so multi-drug prescriptions are handled
    correctly. Falls back to full-text analysis if no line yields a match.

    Args:
        ocr_text: raw text from OCR (e.g. output of modules/ocr.py).

    Returns:
        {
            "drugs_found":      list of per-drug analysis dicts,
            "total_drugs_found": int,
            "suspicious_count":  int,   # drugs flagged UNKNOWN_* or similar
            "overall_status":    str,   # VERIFIED / REVIEW_NEEDED /
                                        # NO_DRUGS_DETECTED / NO_TEXT
            "recommendation":    str,   # plain-English summary
        }

    Each entry in drugs_found contains:
        name_as_written, original_db_name, therapeutic_class,
        found_in_database, detection_source, confidence,
        strength {value, unit, raw},
        known_strengths_in_db,
        strength_validation {status, message, prescribed, ...},
        frequency {raw, times_per_day},
        duration  {value, unit, raw},
        flags     [list of flag strings],
        evidence  [list of plain-English sentences],
        ocr_line  (the original text line analysed)
    """
    # Ensure DB is in memory
    _load_database()

    if not ocr_text or not ocr_text.strip():
        return {
            "drugs_found": [],
            "total_drugs_found": 0,
            "suspicious_count": 0,
            "overall_status": "NO_TEXT",
            "recommendation": "No OCR text was provided to analyze.",
        }

    # Split into individual lines; non-empty only
    lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    if not lines:
        lines = [ocr_text.strip()]

    _suspicious_flags = {"UNKNOWN_DRUG", "UNKNOWN_BRAND", "UNKNOWN_STRENGTH"}
    drug_results: List[Dict[str, Any]] = []

    def _analyze_line(line: str) -> Optional[Dict[str, Any]]:
        """Analyze a single prescription line. Returns None if no drug found."""

        # Step 1: primary lookup in Indian medicines DB
        db_result = lookup_drug(line)

        # Step 2: scispacy fallback when DB returns nothing
        scispacy_results: List[Dict] = []
        if not db_result:
            scispacy_results = fallback_scispacy_lookup(line)
            if not scispacy_results:
                return None  # no drug entity found in this line at all

        # Step 3: extract dosage components from the same line
        strength  = extract_strength(line)
        frequency = extract_frequency(line)
        duration  = extract_duration(line)

        # Step 4: resolve known strengths list
        known_strengths: List[float] = []
        if db_result:
            known_strengths = db_result.get("known_strengths", [])
        elif scispacy_results:
            known_strengths = scispacy_results[0].get("known_strengths", [])

        # Step 5: validate prescribed strength
        strength_validation = validate_strength(
            known_strengths, strength.get("value")
        )

        # Step 6: generate flags and evidence
        flags, evidence = _generate_flags(
            db_result, scispacy_results, strength_validation, frequency
        )

        # Step 7: resolve display fields
        if db_result:
            name_as_written  = db_result.get("matched_key", "")
            original_db_name = db_result.get("original_name", "")
            therapeutic_class = db_result.get("therapeutic_class", "")
            detection_source  = "database"
            confidence        = db_result.get("confidence", 1.0)
        else:
            sp = scispacy_results[0]
            name_as_written   = sp.get("name_as_written", "")
            original_db_name  = sp.get("original_name", "")
            therapeutic_class = sp.get("therapeutic_class", "")
            detection_source  = "scispacy"
            confidence        = sp.get("confidence", 0.80)

        return {
            "name_as_written":      name_as_written,
            "original_db_name":     original_db_name,
            "therapeutic_class":    therapeutic_class,
            "found_in_database":    bool(db_result),
            "detection_source":     detection_source,
            "confidence":           confidence,
            "strength":             strength,
            "known_strengths_in_db": known_strengths,
            "strength_validation":  strength_validation,
            "frequency":            frequency,
            "duration":             duration,
            "flags":                flags,
            "evidence":             evidence,
            "ocr_line":             line,
        }

    # Analyse each line individually
    for line in lines:
        result = _analyze_line(line)
        if result is not None:
            drug_results.append(result)

    # If no line yielded a drug, try the full text as one block
    if not drug_results and len(lines) > 1:
        result = _analyze_line(ocr_text.strip())
        if result is not None:
            drug_results.append(result)

    # Compute summary stats
    suspicious_count = sum(
        1 for d in drug_results
        if set(d.get("flags", [])) & _suspicious_flags
    )

    if not drug_results:
        overall_status = "NO_DRUGS_DETECTED"
        recommendation = (
            "No drug names were found in the OCR text. "
            "Check OCR quality or whether this is a drug prescription."
        )
    elif suspicious_count > 0:
        overall_status = "REVIEW_NEEDED"
        recommendation = (
            f"{suspicious_count} drug(s) could not be fully verified against "
            f"the Indian medicines database. "
            f"Manual review by a pharmacist is recommended."
        )
    else:
        overall_status = "VERIFIED"
        recommendation = (
            "All detected drugs and strengths match known Indian marketed formulations."
        )

    return {
        "drugs_found":       drug_results,
        "total_drugs_found": len(drug_results),
        "suspicious_count":  suspicious_count,
        "overall_status":    overall_status,
        "recommendation":    recommendation,
    }
