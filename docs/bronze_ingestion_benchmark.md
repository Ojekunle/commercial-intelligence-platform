# Bronze Ingestion Benchmark

## Environment

- Platform: Databricks Serverless
- Processing engine: PySpark 4.2.0
- Storage: Delta Lake
- Governance: Unity Catalog
- Catalog: commercial_intelligence
- Schema: bronze

## Performance Results

| Metric | Result |
|---|---:|
| Total records | 82,529,420 |
| Tables ingested | 9 |
| Runtime | 62.75 seconds |
| Throughput | 1,315,245 rows/second |
| Delta data size | 718.28 MiB |
| Delta data files | 19 |

## Storage Distribution

| Dataset | Records | Files | Size (MiB) |
|---|---:|---:|---:|
| products | 500 | 1 | 0.01 |
| markets | 6 | 1 | 0.00 |
| customers | 1,000,000 | 1 | 11.53 |
| prices | 2,190,000 | 1 | 2.57 |
| competitor_prices | 10,950,000 | 1 | 15.51 |
| demand | 2,190,000 | 1 | 10.35 |
| inventory | 2,190,000 | 1 | 13.56 |
| sales | 2,190,000 | 2 | 25.45 |
| transactions | 61,818,914 | 10 | 639.30 |

## Validation

- All nine source row counts matched the simulation manifest.
- All nine persisted table row counts matched the source.
- All tables use Delta format.
- All tables reference the same source run.
- Snapshot overwrite prevents duplicate accumulation.
- Source file, run ID and ingestion timestamp are retained.

## Architectural Decisions

- Distributed processing using PySpark.
- Managed Delta tables under Unity Catalog.
- Full-snapshot overwrite for initial ingestion.
- Source-independent downstream architecture.
- Raw business attributes preserved in Bronze.

## Limitations

- Single benchmark execution on Serverless compute.
- Compute cost and peak memory were not measured.
- Table writes are individually transactional, not jointly atomic.
- Incremental ingestion is not yet implemented.
- Explicit source schema contracts remain to be implemented.
- Row-count validation does not establish semantic correctness.
- Reported storage excludes Delta transaction logs and
  historical files retained after overwrite.
- Storage sizes are rounded.
- Synthetic data may compress differently from real-world data.
