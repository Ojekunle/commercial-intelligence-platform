# Gold Analytics Benchmark

## Execution Environment

- Platform: Databricks Serverless
- Processing engine: PySpark
- Storage format: Delta Lake
- Data catalog: Unity Catalog
- Dataset: Synthetic multi-market retail data
- Products: 500
- Markets: 6
- Competitors: 5
- Historical period: 730 days

## Execution Results

| Gold table | Records | Runtime (s) |
|---|---:|---:|
| pricing_intelligence | 2,190,000 | 8.991 |
| competitor_intelligence | 2,190,000 | 9.614 |
| pricing_opportunities | 2,190,000 | 5.765 |
| commercial_performance | 26,280 | 3.559 |
| **Total** | **6,596,280** | **27.93** |

## Performance

- Successful table executions: 4/4
- Effective output throughput: approximately 236,000 records/second
- All output row counts matched expectations.

## Validation

- Local unit tests
- Primary key uniqueness
- Non-null primary keys
- Financial reconciliation between Silver and Gold
- Competitor coverage validation
- Minimum margin constraint validation

## Limitations

- Results represent a single execution on synthetic data.
- Throughput measures output records rather than source records processed.
- Compute costs and peak memory consumption were not measured.
- Full-refresh processing is used instead of incremental processing.
- Individual Delta writes are transactional, but the entire pipeline is not jointly atomic.
- Pricing thresholds are configurable prototype assumptions.
- Pricing opportunities require further policy validation and human approval.
