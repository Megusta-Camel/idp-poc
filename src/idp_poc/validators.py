"""ML-2.5: Post-extraction field validators and normalizers."""

import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional, Tuple

from dateutil.parser import parse as parse_date
from dateutil.parser import ParserError

# ---------------------------------------------------------------------------
# Type-specific validators
# ---------------------------------------------------------------------------

HS_CODE_PATTERN = re.compile(r"^\d{4,10}(\.\d{2,4})?$")

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY",
                    "NOK": "NOK", "SEK": "SEK", "DKK": "DKK", "CHF": "CHF"}


def validate_hs_code(value: str) -> Tuple[Optional[str], bool, str]:
    """Validate and normalize an HS code. Returns (normalized, is_valid, reason)."""
    cleaned = re.sub(r"[.\s\-]", "", value.strip())
    if HS_CODE_PATTERN.match(value.strip()):
        return value.strip(), True, ""
    if len(cleaned) >= 4 and len(cleaned) <= 10 and cleaned.isdigit():
        return cleaned, True, ""
    return value, False, f"Invalid HS code format: {value}"


def validate_date(value: str, tolerance_days: int = 1) -> Tuple[Optional[str], bool, str]:
    """Parse and normalize a date to ISO format."""
    try:
        dt = parse_date(value.strip(), fuzzy=True, dayfirst=False)
        if dt.date() > date.today() + timedelta(days=30):
            return dt.date().isoformat(), False, f"Date is in the far future: {dt.date()}"
        if dt.date() < date(1990, 1, 1):
            return dt.date().isoformat(), False, f"Date before 1990: {dt.date()}"
        return dt.date().isoformat(), True, ""
    except (ParserError, ValueError, TypeError):
        return value, False, f"Cannot parse date: {value}"


def validate_number(value: str, tolerance_pct: float = 1.0) -> Tuple[Optional[float], bool, str]:
    """Parse a numeric value, handling European and US formats."""
    cleaned = value.strip().replace(",", "")
    # Handle European decimal: 1.234,56 -> 1234.56
    if re.match(r"^\d{1,3}(\.\d{3})*,\d{1,2}$", value.strip()):
        cleaned = value.strip().replace(".", "").replace(",", ".")
    try:
        num = float(cleaned)
        if num < 0:
            return num, False, f"Negative number: {num}"
        return num, True, ""
    except ValueError:
        return None, False, f"Cannot parse number: {value}"


def validate_currency(value: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """Parse currency value, extracting amount and detecting currency code."""
    cleaned = value.strip()
    currency = None
    for symbol, code in CURRENCY_SYMBOLS.items():
        if symbol in cleaned:
            currency = code
            cleaned = cleaned.replace(symbol, "").strip()
            break

    try:
        amount = float(cleaned.replace(",", "").replace(" ", ""))
        return {"amount": amount, "currency": currency or "UNKNOWN"}, True, ""
    except ValueError:
        return None, False, f"Cannot parse currency: {value}"


def validate_reference(value: str) -> Tuple[Optional[str], bool, str]:
    """Normalize a reference number."""
    cleaned = re.sub(r"\s+", " ", value.strip())
    if len(cleaned) < 1:
        return cleaned, False, "Empty reference"
    return cleaned, True, ""


# ---------------------------------------------------------------------------
# Field-level validator dispatcher
# ---------------------------------------------------------------------------

FIELD_VALIDATORS = {
    "string": lambda v: (v.strip(), True, "") if v and v.strip() else (v, False, "Empty string"),
    "date": lambda v: validate_date(v),
    "number": lambda v: validate_number(v),
    "hs_code": lambda v: validate_hs_code(v),
    "currency": lambda v: validate_currency(v),
    "reference": lambda v: validate_reference(v),
}


def validate_field(value: Any, field_type: str, tolerance: Optional[str] = None
                   ) -> Tuple[Any, bool, str]:
    """Validate and normalize a single extracted field value."""
    if value is None:
        return None, False, "Null value"

    str_value = str(value)
    validator = FIELD_VALIDATORS.get(field_type)
    if validator is None:
        return str_value, True, ""

    # Parse tolerance if specified
    kwargs = {}
    if tolerance:
        if "date" in tolerance:
            kwargs["tolerance_days"] = 1
        elif "numeric" in tolerance or "pct" in tolerance:
            pass  # use default 1%

    try:
        if kwargs:
            return validator(str_value, **kwargs)
        return validator(str_value)
    except Exception as e:
        return str_value, False, f"Validation error: {e}"


def validate_extracted_fields(
    fields: Dict[str, Any], schema: Any
) -> Dict[str, Dict[str, Any]]:
    """Validate all extracted fields against a DocumentTypeSchema.
    Returns {field_name: {value, is_valid, reason}}."""
    results = {}
    for field_def in schema.fields:
        raw = fields.get(field_def.name)
        normalized, is_valid, reason = validate_field(
            raw, field_def.field_type.value, field_def.fuzzy_tolerance
        )
        results[field_def.name] = {
            "raw_value": raw,
            "normalized_value": normalized,
            "is_valid": is_valid,
            "reason": reason,
            "required": field_def.required,
        }

    # Flag missing required fields
    for field_def in schema.fields:
        if field_def.required and field_def.name not in fields:
            results[field_def.name] = {
                "raw_value": None,
                "normalized_value": None,
                "is_valid": False,
                "reason": "Required field missing",
                "required": True,
            }

    return results
