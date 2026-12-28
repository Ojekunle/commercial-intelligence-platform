from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
    normalize_attributes,
)
from commercial_intelligence.extraction.prompts import (
    build_extraction_prompt,
)
from commercial_intelligence.extraction.rules import (
    extract_rule_based_attributes,
    extract_product_form,
)
from commercial_intelligence.extraction.extractor import (
    ExtractionResult,
    ProductAttributeExtractor,
)
from commercial_intelligence.extraction.reconciliation import (
    HybridProductExtractor,
)


# --------------------------------------------------
# Schema validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size_value": 100},
        {"size_unit": "ml"},
        {"size_value": -100, "size_unit": "ml"},
        {"size_value": 0, "size_unit": "ml"},
        {"pack_count": 0},
        {"pack_count": -1},
        {"strength_value": 250},
        {"strength_unit": "mg"},
        {"size_value": 100, "size_unit": "invalid"},
        {"unknown_attribute": "value"},
    ],
)
def test_invalid_attributes(kwargs):

    with pytest.raises(ValidationError):
        ExtractedProductAttributes(**kwargs)


def test_empty_attributes():

    attributes = ExtractedProductAttributes()

    assert attributes.brand is None
    assert attributes.size_value is None
    assert attributes.pack_count is None


# --------------------------------------------------
# Deterministic normalization
# --------------------------------------------------


@pytest.mark.parametrize(
    "value,unit,expected_value,expected_unit",
    [
        (0.1, "l", 100, "ml"),
        (0.5, "l", 500, "ml"),
        (1, "kg", 1000, "g"),
        (500, "mg", 0.5, "g"),
        (100, "ml", 100, "ml"),
        (60, "count", 60, "count"),
    ],
)
def test_size_normalization(
    value,
    unit,
    expected_value,
    expected_unit,
):

    attributes = ExtractedProductAttributes(
        size_value=value,
        size_unit=unit,
        pack_count=2,
    )

    result = normalize_attributes(attributes)

    assert result.size_value == expected_value
    assert result.size_unit == expected_unit
    assert result.total_quantity == expected_value * 2


@pytest.mark.parametrize(
    "value,unit,expected_value,expected_unit",
    [
        (0.5, "g", 500, "mg"),
        (250, "mg", 250, "mg"),
        (500, "mcg", 0.5, "mg"),
        (1000, "IU", 1000, "IU"),
    ],
)
def test_strength_normalization(
    value,
    unit,
    expected_value,
    expected_unit,
):

    attributes = ExtractedProductAttributes(
        strength_value=value,
        strength_unit=unit,
    )

    result = normalize_attributes(attributes)

    assert result.strength_value == expected_value
    assert result.strength_unit == expected_unit


def test_missing_pack_count():

    attributes = ExtractedProductAttributes(
        size_value=100,
        size_unit="ml",
    )

    result = normalize_attributes(attributes)

    assert result.total_quantity is None


def test_normalization_idempotence():

    attributes = ExtractedProductAttributes(
        size_value=0.1,
        size_unit="l",
        pack_count=2,
    )

    first = normalize_attributes(attributes)

    second = normalize_attributes(
        ExtractedProductAttributes(
            **first.model_dump(
                exclude={"total_quantity"}
            )
        )
    )

    assert first == second


# --------------------------------------------------
# Prompt construction
# --------------------------------------------------


def test_prompt_contains_listing():

    prompt = build_extraction_prompt(
        raw_title="DermaNova Creme 100 ml",
        raw_description="Skin care cream",
        language="de",
    )

    assert "DermaNova Creme 100 ml" in prompt
    assert "Skin care cream" in prompt
    assert '"language_hint": "de"' in prompt


def test_empty_prompt_title():

    with pytest.raises(ValueError):
        build_extraction_prompt("   ")


def test_invalid_prompt_title():

    with pytest.raises(TypeError):
        build_extraction_prompt(None)


# --------------------------------------------------
# Rule-based extraction
# --------------------------------------------------


@pytest.mark.parametrize(
    "title,expected_form",
    [
        ("DermaNova Creme", "Cream"),
        ("VitaNexa Gélules", "Capsule"),
        ("BioLuma Comprimés", "Tablet"),
        ("PureVanta PersonalCare Balsamo", "Conditioner"),
        ("CareVero Zahnpasta", "Toothpaste"),
        ("SanaVero Crema", "Cream"),
        ("PureVanta Gel douche", "Body Wash"),
        ("CareVero Bain de bouche", "Mouthwash"),
        ("Medivanta Teststreifen", "Test Strip"),
        ("Medivanta Pansement", "Dressing"),
        ("Unknown product", None),
        ("Balsamo", None),
        ("Cream and Shampoo", None),
    ],
)
def test_multilingual_product_forms(
    title,
    expected_form,
):

    assert extract_product_form(title) == expected_form


@pytest.mark.parametrize(
    "title,form,size,unit,pack,strength",
    [
        (
            "DermaNova Creme 2 x 0,1 L",
            "Cream", 100, "ml", 2, None,
        ),
        (
            "VitaNexa Gélules 250 mg 60 unités",
            "Capsule", 60, "count", 1, 250,
        ),
        (
            "BioLuma Comprimés 0,5 g 90 unités",
            "Tablet", 90, "count", 1, 500,
        ),
        (
            "PureVanta Shampoo 3 × 200 ml",
            "Shampoo", 200, "ml", 3, None,
        ),
        (
            "CareVero Zahnpasta 75 ml",
            "Toothpaste", 75, "ml", 1, None,
        ),
        (
            "Medivanta Teststreifen 50 Stk",
            "Test Strip", 50, "count", 1, None,
        ),
    ],
)
def test_rule_based_quantities(
    title,
    form,
    size,
    unit,
    pack,
    strength,
):

    result = normalize_attributes(
        extract_rule_based_attributes(title)
    )

    assert result.product_form == form
    assert result.size_value == size
    assert result.size_unit == unit
    assert result.pack_count == pack
    assert result.strength_value == strength
    assert result.total_quantity == size * pack


def test_missing_quantities():

    result = extract_rule_based_attributes(
        "SanaVero Crema"
    )

    assert result.product_form == "Cream"
    assert result.size_value is None
    assert result.pack_count is None


def test_ambiguous_quantities():

    result = extract_rule_based_attributes(
        "DermaNova Cream 100 ml 200 ml"
    )

    assert result.size_value is None
    assert result.pack_count is None


def test_ambiguous_strength():

    result = extract_rule_based_attributes(
        "BioLuma Tablet 250 mg 500 mg 90 count"
    )

    assert result.strength_value is None
    assert result.size_value == 90


# --------------------------------------------------
# Mocked LLM inference
# --------------------------------------------------


def make_mock_response(content):

    response = Mock()

    response.message.content = content
    response.prompt_eval_count = 100
    response.eval_count = 50

    return response


def test_llm_success():

    client = Mock()

    attributes = ExtractedProductAttributes(
        brand="DermaNova",
        product_family="Skincare Series 1",
        product_form="Cream",
        size_value=0.1,
        size_unit="l",
        pack_count=2,
    )

    client.chat.return_value = make_mock_response(
        attributes.model_dump_json()
    )

    extractor = ProductAttributeExtractor(
        client=client
    )

    result = extractor.extract(
        "DermaNova Skincare Series 1 Creme 2 x 0,1 L"
    )

    assert result.status == "success"
    assert result.attempts == 1
    assert result.normalized_attributes.size_value == 100
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50


def test_llm_retry():

    client = Mock()

    attributes = ExtractedProductAttributes(
        brand="DermaNova",
        product_form="Cream",
    )

    client.chat.side_effect = [
        make_mock_response("invalid JSON"),
        make_mock_response(
            attributes.model_dump_json()
        ),
    ]

    extractor = ProductAttributeExtractor(
        client=client,
        max_retries=1,
    )

    result = extractor.extract("DermaNova Creme")

    assert result.status == "success"
    assert result.attempts == 2
    assert client.chat.call_count == 2


def test_llm_connection_failure():

    client = Mock()

    client.chat.side_effect = ConnectionError(
        "Ollama unavailable"
    )

    extractor = ProductAttributeExtractor(
        client=client,
        max_retries=1,
    )

    result = extractor.extract("DermaNova Creme")

    assert result.status == "failed"
    assert result.attempts == 2
    assert result.normalized_attributes is None
    assert "ConnectionError" in result.error


def test_llm_invalid_schema():

    client = Mock()

    client.chat.return_value = make_mock_response(
        '{"size_value": -100, "size_unit": "ml"}'
    )

    extractor = ProductAttributeExtractor(
        client=client,
        max_retries=0,
    )

    result = extractor.extract("DermaNova Creme")

    assert result.status == "failed"
    assert result.attempts == 1
    assert "Schema validation failed" in result.error


# --------------------------------------------------
# Hybrid reconciliation
# --------------------------------------------------


def make_mock_extractor(attributes):

    extractor = Mock()

    extractor.extract.return_value = ExtractionResult(
        model_name="mock-model",
        status="success",
        extracted_attributes=attributes,
        normalized_attributes=normalize_attributes(
            attributes
        ),
        latency_ms=1,
        attempts=1,
    )

    return extractor


def test_hybrid_agreement():

    attributes = ExtractedProductAttributes(
        brand="DermaNova",
        product_family="Skincare Series 1",
        product_form="Cream",
        size_value=0.1,
        size_unit="l",
        pack_count=2,
    )

    extractor = HybridProductExtractor(
        llm_extractor=make_mock_extractor(attributes)
    )

    result = extractor.extract(
        "DermaNova Skincare Series 1 Creme 2 x 0,1 L"
    )

    assert result.status == "success"
    assert result.requires_review is False
    assert result.disagreements == []
    assert result.attributes.total_quantity == 200


def test_hybrid_corrects_form():

    attributes = ExtractedProductAttributes(
        brand="PureVanta",
        product_family="PersonalCare Series 1",
        product_form="Balm",
        size_value=200,
        size_unit="ml",
        pack_count=3,
    )

    extractor = HybridProductExtractor(
        llm_extractor=make_mock_extractor(attributes)
    )

    result = extractor.extract(
        "PureVanta PersonalCare Series 1 Balsamo 3 x 200 ml"
    )

    assert result.attributes.product_form == "Conditioner"
    assert result.requires_review is True
    assert len(result.disagreements) == 1
    assert result.attribute_sources["product_form"] == "rules"


def test_hybrid_corrects_dosage():

    attributes = ExtractedProductAttributes(
        brand="BioLuma",
        product_family="Supplements Series 1",
        product_form="Capsule",
        size_value=0.5,
        size_unit="g",
        pack_count=90,
    )

    extractor = HybridProductExtractor(
        llm_extractor=make_mock_extractor(attributes)
    )

    result = extractor.extract(
        "BioLuma Supplements Series 1 "
        "Comprimés 0,5 g 90 unités"
    )

    assert result.attributes.product_form == "Tablet"
    assert result.attributes.size_value == 90
    assert result.attributes.size_unit == "count"
    assert result.attributes.pack_count == 1
    assert result.attributes.strength_value == 500
    assert result.attributes.strength_unit == "mg"
    assert result.requires_review is True


def test_hybrid_missing_quantities():

    attributes = ExtractedProductAttributes(
        brand="SanaVero",
        product_family="BabyCare Series 1",
        product_form="Cream",
    )

    extractor = HybridProductExtractor(
        llm_extractor=make_mock_extractor(attributes)
    )

    result = extractor.extract(
        "SanaVero BabyCare Series 1 Crema"
    )

    assert result.status == "partial"
    assert result.requires_review is True
    assert result.attributes.size_value is None
    assert result.attributes.total_quantity is None


def test_hybrid_llm_failure():

    mock_extractor = Mock()

    mock_extractor.extract.return_value = ExtractionResult(
        model_name="mock-model",
        status="failed",
        latency_ms=1,
        attempts=1,
        error="Connection failure",
    )

    extractor = HybridProductExtractor(
        llm_extractor=mock_extractor
    )

    result = extractor.extract(
        "DermaNova Creme 100 ml"
    )

    assert result.status == "partial"
    assert result.requires_review is True
    assert result.attributes.product_form == "Cream"
    assert result.attributes.size_value == 100
    assert result.attributes.brand is None


def test_hybrid_llm_only_attributes():

    attributes = ExtractedProductAttributes(
        brand="ExampleBrand",
        product_family="Series 1",
        product_form="Serum",
        size_value=100,
        size_unit="ml",
        pack_count=1,
    )

    extractor = HybridProductExtractor(
        llm_extractor=make_mock_extractor(attributes)
    )

    result = extractor.extract(
        "ExampleBrand Series 1"
    )

    assert result.requires_review is True
    assert result.attribute_sources["product_form"] == "llm"
    assert result.attribute_sources["size_value"] == "llm"