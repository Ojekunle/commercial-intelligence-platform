import re
import unicodedata

from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
)


FORM_ALIASES = {
    "Cream": [
        "cream", "creme", "crema",
    ],
    "Lotion": [
        "lotion", "lozione",
    ],
    "Gel": [
        "gel",
    ],
    "Serum": [
        "serum", "siero",
    ],
    "Tablet": [
        "tablet", "tablets", "tablette", "tabletten",
        "comprime", "comprimes", "compressa", "compresse",
    ],
    "Capsule": [
        "capsule", "capsules", "kapsel", "kapseln",
        "gelule", "gelules", "capsula",
    ],
    "Shampoo": [
        "shampoo", "shampooing",
    ],
    "Conditioner": [
        "conditioner", "spulung", "apres-shampooing",
    ],
    "Body Wash": [
        "body wash", "duschgel", "gel douche",
        "bagnoschiuma",
    ],
    "Toothpaste": [
        "toothpaste", "zahnpasta", "dentifrice",
        "dentifricio",
    ],
    "Mouthwash": [
        "mouthwash", "mundspulung", "bain de bouche",
        "collutorio",
    ],
    "Wash": [
        "wash", "waschlotion", "gel lavant",
        "detergente",
    ],
    "Dressing": [
        "dressing", "wundauflage", "pansement",
        "medicazione",
    ],
    "Bandage": [
        "bandage", "verband", "benda",
    ],
    "Test Strip": [
        "test strip", "test strips", "teststreifen",
        "bandelette", "bandelettes",
        "striscia reattiva", "strisce reattive",
    ],
}


COUNT_UNITS = (
    r"count|pcs|pieces|stk|stuck|unites|"
    r"unita|pezzi|pz"
)

NUMBER = r"\d+(?:[.,]\d+)?"

UNIT = rf"ml|mg|mcg|kg|iu|l|g|{COUNT_UNITS}"


QUANTITY_PATTERN = re.compile(
    rf"(?P<value>{NUMBER})\s*"
    rf"(?P<unit>{UNIT})(?!\w)",
    re.IGNORECASE,
)


MULTIPACK_PATTERN = re.compile(
    rf"(?<![\d.,])(?P<pack>\d+)\s*[x×]\s*"
    rf"(?P<value>{NUMBER})\s*"
    rf"(?P<unit>{UNIT})(?!\w)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Remove accents and normalize text for rule matching."""

    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return text.casefold().strip()


def parse_number(value: str) -> float:
    return float(value.replace(",", "."))


def normalize_unit(unit: str) -> str:

    unit = normalize_text(unit)

    if re.fullmatch(COUNT_UNITS, unit):
        return "count"

    if unit == "iu":
        return "IU"

    return unit


def extract_product_form(text: str) -> str | None:
    """Identify explicitly stated product formulations."""

    text = normalize_text(text)

    matches = []

    for canonical_form, aliases in FORM_ALIASES.items():

        for alias in aliases:

            pattern = (
                rf"(?<!\w){re.escape(alias)}(?!\w)"
            )

            for match in re.finditer(pattern, text):

                matches.append(
                    (
                        match.start(),
                        match.end(),
                        canonical_form,
                    )
                )

    # Remove shorter matches contained within longer ones.
    # Example: "Gel" inside "Gel douche".

    retained = [
        match
        for match in matches
        if not any(
            other[0] <= match[0]
            and other[1] >= match[1]
            and (other[1] - other[0])
            > (match[1] - match[0])
            for other in matches
        )
    ]

    forms = {match[2] for match in retained}

    if len(forms) == 1:
        return next(iter(forms))

    # Context-specific interpretation of Italian "Balsamo".
    if not forms and re.search(r"\bbalsamo\b", text):

        if re.search(
            r"\b(capelli|hair|personalcare)\b",
            text,
        ):
            return "Conditioner"

    # Conflicting or ambiguous formulations.
    return None


def extract_rule_based_attributes(
    raw_title: str,
) -> ExtractedProductAttributes:
    """Extract explicit attributes without LLM inference."""

    if not isinstance(raw_title, str):
        raise TypeError("Product title must be a string")

    if not raw_title.strip():
        raise ValueError("Product title cannot be empty")

    text = normalize_text(raw_title)

    product_form = extract_product_form(text)

    size_value = None
    size_unit = None
    pack_count = None
    strength_value = None
    strength_unit = None

    multipacks = list(
        MULTIPACK_PATTERN.finditer(text)
    )

    quantities = []

    for match in QUANTITY_PATTERN.finditer(text):

        value = parse_number(match.group("value"))
        unit = normalize_unit(match.group("unit"))

        if value > 0:
            quantities.append((value, unit))

    is_supplement = product_form in {
        "Tablet",
        "Capsule",
    }

    if is_supplement:

        strengths = {
            (value, unit)
            for value, unit in quantities
            if unit in {"mg", "g", "mcg", "IU"}
        }

        if len(strengths) == 1:

            strength_value, strength_unit = (
                next(iter(strengths))
            )

    if len(multipacks) == 1:

        match = multipacks[0]

        candidate_value = parse_number(
            match.group("value")
        )

        candidate_unit = normalize_unit(
            match.group("unit")
        )

        candidate_pack = int(match.group("pack"))

        valid_size = (
            candidate_unit == "count"
            if is_supplement
            else candidate_unit in {
                "ml", "l", "mg", "g", "kg", "count"
            }
        )

        if (
            valid_size
            and candidate_value > 0
            and candidate_pack > 0
        ):
            size_value = candidate_value
            size_unit = candidate_unit
            pack_count = candidate_pack

    elif not multipacks:

        if is_supplement:

            allowed_units = {"count"}

        elif product_form in {
            "Dressing",
            "Bandage",
            "Test Strip",
        }:

            allowed_units = {"count"}

        elif product_form is not None:

            allowed_units = {
                "ml", "l", "mg", "g", "kg"
            }

        else:

            # Avoid interpreting an unknown product's
            # dosage as its package size.
            allowed_units = {
                "ml", "l", "count"
            }

        sizes = {
            (value, unit)
            for value, unit in quantities
            if unit in allowed_units
        }

        if len(sizes) == 1:

            size_value, size_unit = (
                next(iter(sizes))
            )

            pack_count = 1

    return ExtractedProductAttributes(
        product_form=product_form,
        size_value=size_value,
        size_unit=size_unit,
        pack_count=pack_count,
        strength_value=strength_value,
        strength_unit=strength_unit,
    )