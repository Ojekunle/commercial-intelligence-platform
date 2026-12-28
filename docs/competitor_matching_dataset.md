# Product Catalogue and Competitor Matching Dataset

## Objective

Create a reproducible evaluation environment for AI-powered competitor product discovery, semantic product matching and deeplink validation in a multi-market e-commerce setting.

## Dataset Architecture

| Layer | Table | Purpose |
|---|---|---|
| Silver | product_catalog | Enriched internal product catalogue |
| Bronze | competitor_listings | Raw competitor offers |
| Evaluation | matching_ground_truth | Independent matching labels |

## Dataset Configuration

- Internal products: 500
- Markets: 6
- Competitors per market: 5
- Standard competitor listings: 15,000
- Additional matching challenges: 2,500 plus one per supplement product
- Matching scenarios: 17
- Random seeds: 42 and 43
- Storage format: Delta Lake

## Matching Challenges

- Missing and incorrect EANs
- Brand spelling and formatting variations
- Multilingual product descriptions
- Unit conversions
- Package quantity variations
- Abbreviated product titles
- Stale deeplinks
- Unavailable products
- Price anomalies
- Out-of-catalogue products
- Incorrect dosage
- Incorrect formulation
- Incorrect product size
- Incorrect package configuration
- Conflicting identifiers
- Combined textual noise

## Engineering Decisions

- Preserve existing internal product identifiers and commercial attributes.
- Generate realistic product families with closely related variants.
- Separate raw competitor observations from evaluation labels.
- Resolve modified product identities against the complete catalogue.
- Preserve direct and channel-specific URLs independently.
- Use explicit Spark schemas and fixed-precision monetary values.
- Maintain reproducibility through deterministic generation.

## Data Quality

The validation framework contains 15 structural and referential integrity checks covering uniqueness, completeness, market coverage, product references, price validity and ground truth separation.

## Limitations

All product identities, competitor offers, URLs and HTTP responses are synthetic. Scenario probabilities are configured assumptions rather than empirical estimates.

The dataset does not establish real-world matching accuracy or operational cost savings. Competitor prices are not reconciled with historical simulated price observations.

Schema separation does not independently enforce access control. Delta writes use full refreshes and are not jointly atomic.

## Next Phase

Implement structured LLM-based product attribute extraction, semantic retrieval, deterministic attribute verification and confidence-based matching decisions. Compare performance against identifier-based and conventional fuzzy matching baselines.