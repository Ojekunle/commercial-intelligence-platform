from itertools import product

import pandas as pd


CATEGORY_ATTRIBUTES = {
    "Skincare": {
        "forms": ["Cream", "Lotion", "Gel", "Serum"],
        "sizes": [50, 100, 200, 400],
        "unit": "ml",
    },
    "Supplements": {
        "forms": ["Tablet", "Capsule"],
        "sizes": [30, 60, 90, 120],
        "unit": "count",
    },
    "Personal Care": {
        "forms": ["Shampoo", "Conditioner", "Body Wash"],
        "sizes": [100, 200, 250, 500],
        "unit": "ml",
    },
    "Oral Care": {
        "forms": ["Toothpaste", "Mouthwash"],
        "sizes": [50, 75, 100, 250],
        "unit": "ml",
    },
    "Baby Care": {
        "forms": ["Cream", "Lotion", "Wash"],
        "sizes": [100, 200, 250, 500],
        "unit": "ml",
    },
    "Medical Devices": {
        "forms": ["Dressing", "Bandage", "Test Strip"],
        "sizes": [10, 20, 50, 100],
        "unit": "count",
    },
}


BRANDS = [
    "DermaNova",
    "VitaNexa",
    "PureVanta",
    "CareVero",
    "NutriVela",
    "BioLuma",
    "Medivanta",
    "SanaVero",
]


def generate_ean13(index: int) -> str:
    """Generate a synthetic EAN-13 with a valid check digit."""

    if not 0 <= index < 10**9:
        raise ValueError("EAN index out of range")

    base = f"200{index:09d}"

    checksum = sum(
        int(digit) * (1 if position % 2 == 0 else 3)
        for position, digit in enumerate(base)
    )

    check_digit = (10 - checksum % 10) % 10

    return f"{base}{check_digit}"


class ProductCatalogGenerator:
    """Enrich existing synthetic products for matching experiments."""

    REQUIRED_COLUMNS = {
        "product_id",
        "category",
        "unit_cost_eur",
        "base_price_eur",
    }

    def generate(self, products: pd.DataFrame) -> pd.DataFrame:

        missing = self.REQUIRED_COLUMNS - set(products.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if products.empty:
            raise ValueError("Product catalogue cannot be empty")

        if products["product_id"].isna().any():
            raise ValueError("Product IDs cannot be null")

        if products["product_id"].duplicated().any():
            raise ValueError("Product IDs must be unique")

        if products["category"].isna().any():
            raise ValueError("Product categories cannot be null")

        unknown_categories = (
            set(products["category"]) - set(CATEGORY_ATTRIBUTES)
        )

        if unknown_categories:
            raise ValueError(
                f"Unsupported categories: {sorted(unknown_categories)}"
            )

        records = []
        identifier_index = 1

        ordered_products = products.sort_values(
            ["category", "product_id"]
        )

        for category, group in ordered_products.groupby(
            "category",
            sort=True,
        ):

            attributes = CATEGORY_ATTRIBUTES[category]

            variants = list(
                product(
                    attributes["forms"],
                    attributes["sizes"],
                    [1, 2, 3],
                )
            )

            for position, row in enumerate(
                group.itertuples(index=False)
            ):

                family_index, variant_index = divmod(
                    position,
                    len(variants),
                )

                brand = BRANDS[family_index % len(BRANDS)]

                family_name = (
                    f"{category.replace(' ', '')}"
                    f" Series {family_index + 1}"
                )

                form, size, pack_count = variants[variant_index]

                unit = attributes["unit"]

                strength_value = None
                strength_unit = None

                if category == "Supplements":
                    strength_value = [100, 250, 500][
                        family_index % 3
                    ]
                    strength_unit = "mg"

                strength_text = (
                    f" {strength_value} {strength_unit}"
                    if strength_value is not None
                    else ""
                )

                size_text = f"{size} {unit}"

                pack_text = (
                    f"{pack_count} x {size_text}"
                    if pack_count > 1
                    else size_text
                )

                product_name = (
                    f"{brand} {family_name} "
                    f"{form}{strength_text} {pack_text}"
                )

                description = (
                    f"{brand} {family_name}. "
                    f"Product form: {form}. "
                    f"Unit size: {size_text}. "
                    f"Pack quantity: {pack_count}."
                )

                if strength_value is not None:
                    description += (
                        f" Strength: {strength_value} "
                        f"{strength_unit} per unit."
                    )

                records.append({
                    "product_id": row.product_id,
                    "category": category,
                    "brand": brand,
                    "product_family": family_name,
                    "product_name": product_name,
                    "description": description,
                    "product_form": form,
                    "size_value": size,
                    "size_unit": unit,
                    "pack_count": pack_count,
                    "total_quantity": size * pack_count,
                    "strength_value": strength_value,
                    "strength_unit": strength_unit,
                    "ean": generate_ean13(identifier_index),
                    "unit_cost_eur": row.unit_cost_eur,
                    "base_price_eur": row.base_price_eur,
                    "is_synthetic": True,
                })

                identifier_index += 1

        catalog = pd.DataFrame(records)

        if catalog["ean"].duplicated().any():
            raise RuntimeError("Duplicate EAN generated")

        if catalog["product_name"].duplicated().any():
            raise RuntimeError("Duplicate product name generated")

        return catalog.sort_values(
            "product_id"
        ).reset_index(drop=True)