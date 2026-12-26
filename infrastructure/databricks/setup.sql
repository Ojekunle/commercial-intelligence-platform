-- Commercial Intelligence and Agentic AI Platform
-- Databricks Unity Catalog infrastructure setup

-- 1. Create project catalog
CREATE CATALOG IF NOT EXISTS commercial_intelligence
COMMENT 'Commercial Intelligence and Agentic AI Platform';

-- 2. Create medallion architecture schemas
CREATE SCHEMA IF NOT EXISTS commercial_intelligence.bronze
COMMENT 'Raw source data and synthetic simulation outputs';

CREATE SCHEMA IF NOT EXISTS commercial_intelligence.silver
COMMENT 'Validated, cleaned and standardised commercial data';

CREATE SCHEMA IF NOT EXISTS commercial_intelligence.gold
COMMENT 'Business metrics, ML features and pricing intelligence';

-- 3. Create managed storage volume
CREATE VOLUME IF NOT EXISTS commercial_intelligence.bronze.raw_data
COMMENT 'Raw commercial datasets in partitioned Parquet format';

-- 4. Verify infrastructure
SHOW SCHEMAS IN commercial_intelligence;

SHOW VOLUMES IN commercial_intelligence.bronze;