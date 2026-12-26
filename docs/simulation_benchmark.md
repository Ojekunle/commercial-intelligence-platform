# Simulation Performance Benchmark

## Execution Environment

- Platform: Databricks Serverless Compute
- Python: 3.12.3
- Operating system: Linux
- Architecture: x86_64
- Processing: NumPy and Pandas
- Storage: Unity Catalog managed volume
- File format: Partitioned Parquet (Snappy compression)
- Benchmark date: 26 December 2026

## Simulation Configuration

- Simulation period: January 2025 – December 2026
- Duration: 730 days
- Products: 500
- Markets: 6
- Customers: 1,000,000
- Competitors: 5
- Random seed: 42

## Dataset Results

| Dataset | Records |
|---|---:|
| Products | 500 |
| Markets | 6 |
| Customers | 1,000,000 |
| Prices | 2,190,000 |
| Competitor prices | 10,950,000 |
| Demand | 2,190,000 |
| Inventory | 2,190,000 |
| Sales | 2,190,000 |
| Transactions | 61,818,914 |
| **Total** | **82,529,420** |

## Performance

| Metric | Result |
|---|---:|
| Execution time | 625.155 seconds |
| Average throughput | 132,014 records/second |
| Compressed storage | 1.077 GiB |
| Completed simulation days | 730/730 |
| Persisted dataset row-count validations | 9/9 passed |
| Local automated tests | 161/161 passed |

## Limitations

- All datasets are synthetic.
- Simulation uses sequential NumPy and Pandas processing rather than distributed Spark execution.
- Throughput includes data generation, reconciliation and storage writes.
- Compute cost and peak memory consumption have not been benchmarked.
- Results represent a single full-scale cloud execution.
- Persisted row-count validation does not establish complete semantic data correctness.