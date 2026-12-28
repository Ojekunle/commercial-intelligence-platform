from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractedProductAttributes(BaseModel):
    """Structured attributes extracted from raw competitor text."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    brand: str | None = None

    product_family: str | None = None

    product_form: str | None = None

    size_value: float | None = Field(
        default=None,
        gt=0,
    )

    size_unit: Literal[
        "ml", "l", "mg", "g", "kg", "count"
    ] | None = None

    pack_count: int | None = Field(
        default=None,
        ge=1,
    )

    strength_value: float | None = Field(
        default=None,
        gt=0,
    )

    strength_unit: Literal[
        "mg", "g", "mcg", "IU"
    ] | None = None

    @model_validator(mode="after")
    def validate_attribute_pairs(self):

        if (self.size_value is None) != (
            self.size_unit is None
        ):
            raise ValueError(
                "Size value and unit must appear together"
            )

        if (self.strength_value is None) != (
            self.strength_unit is None
        ):
            raise ValueError(
                "Strength value and unit must appear together"
            )

        return self


class NormalizedProductAttributes(
    ExtractedProductAttributes
):
    """Attributes after deterministic unit normalization."""

    total_quantity: float | None = Field(
        default=None,
        gt=0,
    )


def normalize_attributes(
    attributes: ExtractedProductAttributes,
) -> NormalizedProductAttributes:

    data = attributes.model_dump()

    size_conversions = {
        "l": (1000, "ml"),
        "kg": (1000, "g"),
        "mg": (0.001, "g"),
    }

    strength_conversions = {
        "g": (1000, "mg"),
        "mcg": (0.001, "mg"),
    }

    size_unit = data["size_unit"]

    if size_unit in size_conversions:
        factor, target_unit = size_conversions[size_unit]

        data["size_value"] = round(
            data["size_value"] * factor,
            9,
        )

        data["size_unit"] = target_unit

    strength_unit = data["strength_unit"]

    if strength_unit in strength_conversions:
        factor, target_unit = (
            strength_conversions[strength_unit]
        )

        data["strength_value"] = round(
            data["strength_value"] * factor,
            9,
        )

        data["strength_unit"] = target_unit

    total_quantity = None

    if (
        data["size_value"] is not None
        and data["pack_count"] is not None
    ):
        total_quantity = round(
            data["size_value"] * data["pack_count"],
            9,
        )

    return NormalizedProductAttributes(
        **data,
        total_quantity=total_quantity,
    )
