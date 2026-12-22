"""Input validation for API payloads. Returns clean values or raises ValidationError."""
import math

from config import CHOICES, FIELD_SPECS


class ValidationError(ValueError):
    def __init__(self, errors: dict):
        super().__init__("Invalid input")
        self.errors = errors


def _to_number(value) -> float:
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        return float(value.strip().replace(",", ""))
    raise ValueError


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off", ""}:
            return False
    raise ValueError


def validate_payload(payload) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError({"_": "Send a JSON object with the property's details."})
    errors, clean = {}, {}

    for name, spec in FIELD_SPECS.items():
        raw = payload.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec["required"]:
                errors[name] = "This field is required."
            else:
                clean[name] = float("nan")  # imputed by the model pipeline
            continue
        try:
            value = _to_number(raw)
        except (ValueError, TypeError):
            errors[name] = "Enter a number."
            continue
        if not math.isfinite(value):
            errors[name] = "Enter a number."
        elif not spec["min"] <= value <= spec["max"]:
            errors[name] = f"Must be between {spec['min']:,} and {spec['max']:,}."
        elif value != int(value):
            errors[name] = "Must be a whole number."
        else:
            clean[name] = value

    for name, options in CHOICES.items():
        if payload.get(name) in options:
            clean[name] = payload[name]
        else:
            errors[name] = "Choose one of: " + ", ".join(options) + "."

    for name in ("has_lift", "gated_society", "near_metro"):
        try:
            clean[name] = int(_to_bool(payload.get(name, False)))
        except ValueError:
            errors[name] = "Use true or false."

    if "floor" not in errors and "total_floors" not in errors and clean["floor"] > clean["total_floors"]:
        errors["floor"] = "Floor can't be higher than the floors in the building (ground floor is 0)."
    if "bhk" not in errors and "bathrooms" not in errors and clean["bathrooms"] > clean["bhk"] + 3:
        errors["bathrooms"] = "That is a lot of bathrooms for this BHK. Check the numbers."

    if errors:
        raise ValidationError(errors)
    return clean
