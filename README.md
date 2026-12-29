# Commercial Intelligence & Agentic AI Platform

**End-to-end Data Science, Data Engineering and Applied AI for commercial decision intelligence.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![Databricks](https://img.shields.io/badge/Databricks-Data%20Engineering-FF3621)
![PySpark](https://img.shields.io/badge/PySpark-Distributed%20Processing-E25A1C)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B)
![Pytest](https://img.shields.io/badge/Testing-Pytest-0A9EDC)
![Data](https://img.shields.io/badge/Data-Synthetic-blue)

---

## Overview

An independently developed commercial intelligence platform
demonstrating the complete lifecycle of a data-driven solution:
from business problem formulation and large-scale data engineering
to statistical evaluation, intelligent decision systems,
applied AI and reproducible application deployment.

Using international e-commerce as the demonstration domain,
the platform combines conventional analytical methods with
modern AI techniques to solve complex commercial problems
while maintaining computational efficiency, reliability,
explainability and human oversight.

The flagship use case is **Instant Competitive Pricing**:
transforming noisy multilingual competitor listings into
verified, policy-constrained and explainable pricing
recommendations.

### Core Capabilities

| Domain | Demonstrated Capabilities |
|---|---|
| Data Science | Statistical simulation, stratified sampling, comparative model evaluation, quantitative decision modelling |
| Data Engineering | Distributed data processing, Databricks, PySpark, Delta Lake, medallion architecture, data quality |
| Applied AI | Structured LLM extraction, semantic retrieval, hybrid matching, RAG, agentic workflows |
| Software Engineering | Modular Python architecture, API development, automated testing, reproducible deployment |
| Commercial Analytics | Competitor intelligence, margin analysis, pricing strategies, business constraints |
| AI Governance | Grounded recommendations, human approval, evidence tracking, persistent audit records |

The project emphasizes selecting the appropriate analytical
or engineering approach for a business problem rather than
using AI indiscriminately.

---

## 1. Project Highlights

| Metric | Result |
|---|---:|
| Synthetic commercial records generated and processed | 82,529,420 |
| Products | 500 |
| Markets | 6 |
| Synthetic customers | 1,000,000 |
| Historical simulation period | 730 days |
| Competitor product listings | 17,599 |
| Silver data quality checks passed | 211 |
| Gold analytical records | 6,596,280 |
| Matching development benchmark | 510 listings |
| Cascading matching precision | 100% observed |
| Cascading matching recall | 78.25% |
| Cascading matching F1 score | 87.80% |
| Hybrid matching invocations avoided | 56.86% |
| Mean latency reduction vs hybrid-only matching | 55.40% |
| Core automated regression tests | 386 passed |
| Additional API integration tests | 20 passed |

All commercial data is synthetic.

Matching metrics are measured on a synthetic development
benchmark used during system refinement. They do not establish
production accuracy, causal business impact or realized
financial savings.

---

## 2. Business Problem

International e-commerce businesses require reliable
commercial intelligence across products, competitors,
markets and acquisition channels.

Competitive pricing decisions depend on identifying
equivalent products and validating competitor observations
before comparing prices.

Conventional product matching approaches often rely on:

- Product identifiers such as EANs.
- String similarity and fuzzy matching.
- Structured product attributes.
- Manually maintained competitor deeplinks.
- Repeated data validation and operational monitoring.

These approaches become challenging when product identifiers
are missing, incorrect or inconsistent.

Additional complications include:

- Multilingual product descriptions.
- Abbreviated product names.
- Different measurement units.
- Package quantity variations.
- Different product strengths and formulations.
- Stale or unavailable competitor offers.
- Abnormal competitor prices.
- Products that do not exist in the internal catalogue.

Incorrect matches can produce misleading competitor
comparisons and commercially harmful pricing decisions.

The platform investigates how data engineering, deterministic
analytics, semantic retrieval and selective AI augmentation
can improve decision reliability.

---

## 3. Professional Motivation and Methodology

The project builds on general professional experience in
e-commerce pricing analytics, competitor data integration,
automation, data quality monitoring and commercial decision
support.

It demonstrates a transferable problem-solving methodology:

1. Understand the business objective.
2. Identify operational and analytical bottlenecks.
3. Translate business requirements into technical specifications.
4. Establish conventional analytical baselines.
5. Design and evaluate alternative solutions.
6. Introduce AI where it provides measurable additional value.
7. Incorporate financial, operational and governance constraints.
8. Deliver an accessible application.
9. Evaluate reliability, computational cost and limitations.
10. Support human decision-making and operational adoption.

This methodology is applicable beyond competitive pricing
to other commercial, analytical and operational problems.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Synthetic Commercial Environment] --> B[Databricks Bronze]
    B --> C[Silver Data Quality and Validation]
    C --> D[Gold Commercial Intelligence]

    A --> E[Synthetic Product Catalogue and Listings]
    E --> F[Deterministic Matching]
    F --> G{Identity Verified?}

    G -->|Yes| J[Verified Product Match]
    G -->|Uncertain| H[LLM Extraction and Semantic Retrieval]
    H --> I[Attribute and Source Verification]
    I --> J
    I --> K[Manual Review or Rejection]

    J --> L[Competitor Offer Validation]
    L --> M[Deterministic Pricing Engine]
    D -.->|Future live integration| M

    N[Pricing Policy Knowledge Base] --> O[Qdrant Policy Retrieval]
    O --> P[LangGraph AI Assistant]
    M --> P

    P --> Q[FastAPI]
    Q --> R[Streamlit Application]
    R --> S[Human Approval]
    S --> T[SQLite Audit Trail]
```

The architecture separates:

- Large-scale data processing.
- Statistical and analytical evaluation.
- Product identity verification.
- Numerical pricing calculations.
- Language-model orchestration.
- Application services.
- Human governance.

This separation improves maintainability, testability and
control over numerical decision-making.

The current application uses exported synthetic catalogue
and evaluation snapshots locally.

Databricks supports the upstream data engineering workflow.
Direct runtime connectivity to Databricks is a planned
extension rather than an implemented feature.

---

## 5. Data Science and Commercial Simulation

The platform includes a configurable synthetic commercial
environment representing multiple markets, products,
customers and competitors over two years.

### Simulated Commercial Processes

- Product catalogue generation.
- Customer population and behaviour.
- Product pricing.
- Competitor pricing strategies.
- Demand generation.
- Inventory dynamics.
- Sales generation.
- Transaction generation.
- Promotional activity.
- Missing competitor observations.

The simulation provides a controlled environment for
evaluating data pipelines, commercial analytics and
decision-support systems without using confidential
commercial records.

Configuration files control simulation parameters,
random seeds and execution scale.

### Simulation Design

| Dimension | Configuration |
|---|---|
| Products | 500 |
| Markets | 6 |
| Customers | 1,000,000 |
| Competitors | 5 |
| Historical observations | 730 days |
| Random seed | 42 |

The simulation is reproducible under its configured
environment and random seed.

Synthetic demand and pricing processes are implemented.
Statistical estimation of price elasticity and causal
demand modelling remain future extensions.

---

## 6. Data Engineering

### Databricks Medallion Architecture

```mermaid
flowchart LR
    A[Synthetic Raw Data] --> B[Bronze]
    B --> C[Silver]
    C --> D[Gold]
    D --> E[Commercial Analytics]
```

| Layer | Responsibility |
|---|---|
| Bronze | Raw ingestion, persistence and source-level records |
| Silver | Schema enforcement, business validation and referential integrity |
| Gold | Analytical data models, commercial KPIs and pricing opportunities |

### Silver Data Model

| Dataset | Records |
|---|---:|
| Products | 500 |
| Markets | 6 |
| Customers | 1,000,000 |
| Prices | 2,190,000 |
| Competitor observations | 10,950,000 |
| Demand | 2,190,000 |
| Inventory | 2,190,000 |
| Sales | 2,190,000 |
| Transactions | 61,818,914 |
| Total | 82,529,420 |

### Gold Analytical Models

The Gold layer produces analytical datasets for:

- Pricing intelligence.
- Competitor intelligence.
- Pricing opportunities.
- Commercial performance.

These models support the analysis of:

- Selling prices and unit costs.
- Gross margins.
- Competitor price positioning.
- Competitor coverage.
- Inventory availability.
- Sales performance.
- Potential pricing opportunities.
- Commercial exceptions.

### Processing Benchmarks

| Stage | Records | Processing Time |
|---|---:|---:|
| Synthetic data generation | 82,529,420 | 625.16 s |
| Bronze ingestion | 82,529,420 | 62.75 s |
| Silver processing | 82,529,420 | 102.83 s |
| Gold analytics | 6,596,280 | 27.93 s |

The Silver pipeline completed 211 data quality checks
successfully.

These benchmarks describe the development execution
environment and are not general infrastructure performance
guarantees.

### Engineering Principles

- Configurable and reproducible data generation.
- Explicit schema validation.
- Referential integrity.
- Business-rule validation.
- Separation of ingestion and transformation.
- Distributed analytical processing.
- Modular pipeline components.
- Persistent columnar storage.

### Technical Documentation

- [Simulation benchmark](docs/simulation_benchmark.md)
- [Bronze ingestion benchmark](docs/bronze_ingestion_benchmark.md)
- [Gold analytics benchmark](docs/gold_analytics_benchmark.md)
- [Competitor matching dataset](docs/competitor_matching_dataset.md)

---

## 7. Intelligent Product Matching

The product matching system combines conventional information
retrieval, structured LLM extraction and deterministic
identity verification.

The objective is to identify equivalent products without
automatically accepting ambiguous or unsupported matches.

### Supported Matching Challenges

- Missing and incorrect EANs.
- Multilingual product descriptions.
- Brand and naming variations.
- Unit conversions.
- Abbreviated titles.
- Multipack differences.
- Incorrect product strength.
- Incorrect formulation or size.
- Out-of-catalogue products.
- Conflicting identifiers.
- Combined listing noise.

### Conventional Baseline

The conventional baseline uses:

- Product identifier matching.
- Text normalization.
- RapidFuzz string similarity.
- Candidate ranking.
- Similarity thresholds.
- Minimum score-gap requirements.

This establishes a reference point against which more
complex matching approaches can be evaluated.

### Structured LLM Extraction

The extraction workflow identifies:

- Brand.
- Product family.
- Product formulation.
- Unit size.
- Measurement unit.
- Package quantity.
- Product strength.

The language model returns structured outputs validated
through Pydantic schemas.

Deterministic extraction rules provide an additional
source of evidence.

Disagreements and missing attributes are handled
conservatively through review decisions.

### Semantic Retrieval

Product representations are embedded using BGE-M3 and
indexed in Qdrant.

Semantic retrieval identifies candidate products, while
deterministic attribute verification determines whether
the candidate represents the same product.

High semantic similarity alone is not sufficient for
automatic acceptance.

---

## 8. Cost-Aware Cascading Architecture

```mermaid
flowchart TD
    A[Raw Competitor Listing] --> B[Fuzzy Matching and Rule Extraction]
    B --> C[Deterministic Identity Verification]
    C --> D{Confident Unique Match?}
    D -->|Yes| E[Accept]
    D -->|No| F[Structured LLM Extraction]
    F --> G[Qdrant Semantic Retrieval]
    G --> H[Attribute Verification]
    H --> I[Source Evidence Verification]
    I --> J{Sufficient Evidence?}
    J -->|Yes| E
    J -->|Uncertain| K[Manual Review]
    J -->|Incompatible| L[Reject]
```

The system first attempts to resolve product identity
using computationally inexpensive deterministic methods.

The hybrid AI workflow is invoked when conventional
matching and verification cannot confidently resolve
the product identity.

This architecture balances:

- Matching precision.
- Matching recall.
- Computational latency.
- AI invocation frequency.
- Manual review requirements.
- Commercial decision risk.

The design does not assume that a more complex AI
solution is automatically superior to conventional
methods.

---

## 9. Statistical Evaluation and Model Comparison

Four matching approaches were evaluated on the same
stratified synthetic development sample.

### Evaluation Dataset

| Property | Value |
|---|---:|
| Full synthetic listing population | 17,599 |
| Development sample | 510 |
| Matching scenarios | 17 |
| Listings per scenario | 30 |
| True catalogue matches | 400 |
| True non-matches | 110 |

The sample deliberately includes difficult matching
scenarios rather than relying only on randomly selected
clean listings.

Sampling weights are retained to support population-weighted
descriptive evaluation.

### Matching Performance

| Approach | Correct Accepts | Incorrect Accepts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Conventional fuzzy matching | 279 | 76 | 78.59% | 69.75% | 73.91% |
| Verified deterministic matching | 290 | 0 | 100% | 72.50% | 84.06% |
| Safeguarded hybrid matching | 220 | 0 | 100% | 55.00% | 70.97% |
| Cascading matching | 313 | 0 | 100% | 78.25% | 87.80% |

### Evaluation Metrics

Precision measures the proportion of accepted matches
that are correct.

    Precision = Correct accepts / All accepted matches

Recall measures the proportion of true catalogue matches
that are correctly accepted.

    Recall = Correct accepts / All true catalogue matches

The F1 score summarizes the balance between precision
and recall.

    F1 = 2 * Precision * Recall / (Precision + Recall)

Additional evaluation metrics include:

- Incorrect acceptance rate.
- Candidate retrieval coverage.
- Manual review rate.
- Rejection rate.
- Failure rate.
- Mean latency.
- Tail latency.
- Hybrid invocation frequency.

### Computational Efficiency

| Approach | Mean Latency | Hybrid Invocation Rate |
|---|---:|---:|
| Conventional fuzzy matching | 0.09 ms | 0% |
| Verified deterministic matching | 12.15 ms | 0% |
| Safeguarded hybrid matching | 1,452.31 ms | 100% |
| Cascading matching | 647.68 ms | 43.14% |

Compared with hybrid-only matching, the cascading architecture:

- Avoided 290 of 510 hybrid invocations.
- Reduced mean latency by 55.40%.
- Improved recall from 55.00% to 78.25%.

Compared with verified deterministic matching, the cascade
recovered 23 additional correct product matches.

Compared with conventional fuzzy matching, the cascade
recovered 34 additional correct matches and reduced
observed incorrect acceptances from 76 to zero.

### Interpretation

The results demonstrate the value of combining conventional
methods with selective AI augmentation.

The hybrid-only approach did not outperform the verified
deterministic approach on recall or F1.

The cascading architecture achieved the strongest observed
F1 score while preserving the conservative acceptance
criteria.

This is an empirical design decision rather than an
assumption that AI improves every analytical task.

### Evaluation Limitations

The benchmark was used during development and safeguard
refinement.

An independent holdout benchmark is required to assess
generalization to unseen product listings.

Observed zero incorrect acceptances do not guarantee
error-free production performance.

The cascading approach is slower than deterministic
matching alone, and tail latency remains influenced by
hybrid fallback.

Reduced model invocation frequency represents potential
computational savings, not measured monetary savings.

---

## 10. Competitor Offer Validation

Product identity alone is insufficient for commercial
decision-making.

The offer validation layer evaluates:

- Recorded HTTP response status.
- URL structure.
- Product availability.
- Positive and finite competitor prices.
- Observation freshness.
- Verified product identity.
- Abnormal price ratios.

### Validation Results

| Status | Listings |
|---|---:|
| Valid and eligible for pricing | 206 |
| Requires review | 244 |
| Invalid | 60 |
| Total | 510 |

The validated offers cover 171 products across 204
product-market-channel combinations.

Only two combinations satisfy the demonstration policy
requiring at least two distinct eligible competitors.

The system intentionally withholds automated pricing
recommendations when competitor evidence is insufficient.

The validation workflow uses recorded synthetic observations,
not live HTTP requests or real-time competitor scraping.

---

## 11. Quantitative Pricing and Decision Modelling

The pricing engine translates commercial requirements
into explicit mathematical constraints.

Pricing recommendations are calculated deterministically
rather than by a language model.

### Pricing Strategies

- Competitor price matching.
- Percentage-based undercutting.
- Premium positioning.

### Commercial Constraints

- Minimum gross margin.
- Maximum price movement.
- Minimum competitor coverage.
- Stock availability.
- Market-specific policies.
- Channel-specific policies.
- Mandatory human approval.

### Margin Constraint

For selling price p and unit cost c:

    Gross margin = (p - c) / p

For minimum required gross margin m:

    Minimum permissible price = c / (1 - m)

The proposed selling price must satisfy the margin
requirement and permitted price movement.

### Feasible Pricing Interval

For current price p0 and maximum relative price
movement d:

    Lower bound = max(Margin floor, p0 * (1 - d))

    Upper bound = p0 * (1 + d)

The strategy-derived target is constrained to the
feasible pricing interval.

If the constraints cannot be satisfied, the engine
returns a review decision rather than forcing an
infeasible recommendation.

Monetary calculations use decimal arithmetic with
explicit cent-level rounding.

The current engine implements policy-constrained
competitive pricing.

It does not yet estimate demand elasticity or optimize
expected economic profit.

---

## 12. Applied AI and Agentic Workflows

LangGraph orchestrates commercial tools and policy retrieval.

The AI assistant can:

- Retrieve product information.
- Retrieve eligible competitor offers.
- Calculate policy-constrained pricing recommendations.
- Retrieve relevant commercial and governance policies.
- Explain decision constraints and commercial evidence.

### Retrieval-Augmented Generation

The policy knowledge base contains independently designed
documents covering:

- Competitive pricing strategies.
- Financial constraints.
- Competitor validation.
- Approval governance.

Policy documents are embedded and retrieved using
Qdrant semantic search.

Actionable pricing recommendations require mandatory
policy evidence.

### Grounding by Design

During development, unrestricted language-model-generated
explanations occasionally misrepresented numerical results
despite receiving correct pricing calculations.

The architecture was revised to separate:

1. Language-model interpretation and tool selection.
2. Deterministic numerical calculation.
3. Mandatory policy evidence retrieval.
4. Deterministic formatting of pricing recommendations.

Numerical pricing explanations are generated from
validated structured outputs.

This design reduces numerical hallucination risk
without claiming that all possible agent failures
have been eliminated.

---

## 13. Human Governance and Auditability

Every actionable recommendation requires human approval.

The governance workflow supports:

- Recommendation submission.
- Approval or rejection.
- Mandatory review justification.
- Prevention of self-review.
- Prevention of duplicate decisions.
- Persistent SQLite approval records.
- Transactional audit event recording.

```mermaid
flowchart LR
    A[Recommendation] --> B[Pending Approval]
    B --> C[Approved]
    B --> D[Rejected]
    B --> E[Audit Event]
    C --> E
    D --> E
```

Approval does not execute a price change.

Requester and reviewer identities are demonstration
identifiers rather than authenticated enterprise
user accounts.

---

## 14. Application and API

The platform exposes commercial intelligence through
FastAPI and Streamlit.

### Application Views

| View | Function |
|---|---|
| Commercial Overview | Competitor coverage and pricing readiness |
| AI Pricing Assistant | Grounded commercial recommendations |
| Approval Centre | Human review and decision-making |
| Audit Trail | Historical decisions and supporting evidence |

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application health |
| GET | /coverage | Competitor coverage |
| POST | /chat | AI-assisted commercial queries |
| POST | /approvals | Submit a recommendation |
| GET | /approvals | List approval records |
| GET | /approvals/{approval_id} | Retrieve an approval |
| POST | /approvals/{approval_id}/decision | Approve or reject |
| GET | /approvals/{approval_id}/audit | Retrieve audit history |

The application separates the presentation layer,
business logic, AI orchestration and persistence.

---

## 15. Quick Start

The local demonstration runs on bundled synthetic snapshots. No Databricks
account, paid LLM API, employer data or cloud server is needed.

### Option A — Streamlit Community Cloud (no local installation)

The lightweight cloud demo uses the original pricing and approval services,
recorded synthetic benchmark and optional hosted agent. No setup is required
for visitors. See [cloud deployment instructions](cloud/README.md).
The default cloud mode does not run live LLM inference or persist approvals
between browser sessions.

### Option B — Docker (full local demonstration)

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
on macOS or Windows, or Docker Engine with Compose v2 on Linux.
On Windows use a Bash shell such as WSL2 with Docker integration.
Start Docker, then run:

```bash
git clone https://github.com/Ojekunle/commercial-intelligence-platform.git
cd commercial-intelligence-platform
bash scripts/run_demo_docker.sh
```

Open **http://127.0.0.1:8501** when startup and the automated API checks pass.

The launcher builds the existing dependency-locked application image, starts
Ollama, downloads Qwen 2.5 3B and BGE-M3 when missing, initializes the bundled
data, and starts the API and Streamlit. It checks backend health, API key
authentication, coverage and disabled price execution.

Allow time and network access for the initial image and model downloads.
For comfortable CPU-only use, allow approximately 16 GB of host RAM and
25 GB free disk space (planning estimates; actual requirements vary).
On Apple Silicon, Option C may be faster because native Ollama can use Metal.
The Python dependency versions are locked; Docker base images and Ollama
model tags can change. This demo uses a single inference worker.

```bash
bash scripts/run_demo_docker.sh status
bash scripts/run_demo_docker.sh verify
bash scripts/run_demo_docker.sh logs
bash scripts/run_demo_docker.sh stop
```

If port 8501 is already occupied:

```bash
DEMO_PORT=8503 bash scripts/run_demo_docker.sh
```

Only Streamlit is exposed, bound to localhost. FastAPI and Ollama communicate
over a private container network. A local API key is generated automatically
in a Git-ignored file. Docker volumes retain models, policy vectors and
approval/audit data between runs. This is a local demo, not a public service;
each reviewer has their own local instance.

### Option C — Native Python and Ollama

Install Python 3.12, uv, Ollama, Bash and curl. Start Ollama and run:

```bash
uv sync --locked
ollama pull qwen2.5:3b
ollama pull bge-m3
export COMMERCIAL_API_KEY="$(openssl rand -hex 32)"
bash scripts/run_demo.sh
```

Open http://127.0.0.1:8501. The native API listens at
http://127.0.0.1:8000; requests other than health require the API key.
Press Ctrl+C to stop the native demo.

The bundled data represents an evaluated synthetic snapshot, so none of the
quick-start options repeats the large simulation or matching benchmark.

---

## 16. Demonstration Scenarios

### Scenario A: Price Increase

Request a pricing recommendation for product P000088
in Italy on Amazon.

Inspect:

- Current selling price.
- Eligible competitor evidence.
- Proposed selling price.
- Expected unit gross margin.
- Maximum price movement.
- Policy evidence.

Submit the recommendation for human approval and
inspect the audit trail.

### Scenario B: Price Reduction

Request a pricing recommendation for product P000395
in Switzerland on Google Shopping.

Inspect the competitive price reference and the
financial constraints applied by the pricing engine.

Reject the recommendation using a separate reviewer
identity and provide a justification.

### Scenario C: Governance

Ask the assistant:

> Can the system execute a price change without
> human approval?

Inspect the retrieved governance policy and the
assistant's explanation.

### Scenario D: Insufficient Evidence

Request a pricing recommendation for a product-market-channel
combination with insufficient eligible competitor coverage.

The pricing engine should withhold an actionable
recommendation rather than fabricate supporting evidence.

All displayed commercial values are synthetic.

---

## 17. Software Engineering and Testing

The codebase uses modular components with explicit
responsibilities and typed data contracts.

### Engineering Practices

- Modular Python packages.
- Structured configuration.
- Typed validation schemas.
- Separation of concerns.
- Deterministic financial calculations.
- Explicit exception handling.
- Persistent transactional storage.
- Dependency locking.
- Automated regression testing.
- Reproducible local application startup.

### Run Tests

```bash
uv run pytest -q --tb=short
```

The automated test suite covers:

- Synthetic data generation.
- Customer behaviour simulation.
- Competitor simulation.
- Demand and inventory generation.
- Pricing and sales simulation.
- Transaction generation.
- Data storage and processing.
- Product catalogue generation.
- Multilingual extraction.
- Semantic retrieval.
- Product identity verification.
- Source verification regression cases.
- API request handling.
- Human approval.
- Audit persistence.

The API integration tests use mocked agent responses
and temporary SQLite databases.

They do not require a live language model or Databricks.

Live agent behaviour was evaluated separately through
local integration and demonstration scenarios.

---

## 18. Technology Stack

| Domain | Technologies |
|---|---|
| Programming | Python, SQL, Bash |
| Data Engineering | Databricks, PySpark, Delta Lake, Parquet |
| Data Processing | Pandas, NumPy, PyArrow |
| Statistical Evaluation | Stratified sampling, weighted metrics, comparative benchmarking |
| Conventional Matching | RapidFuzz, deterministic extraction rules |
| Applied AI | Ollama, Qwen 2.5 3B |
| Semantic Retrieval | BGE-M3, Qdrant |
| AI Orchestration | LangGraph, LangChain |
| Validation | Pydantic, business rules |
| Backend Engineering | FastAPI |
| Application | Streamlit |
| Persistence | SQLite |
| Testing | Pytest |
| Dependency Management | uv |
| Version Control | Git, GitHub |

---

## 19. Repository Structure

```text
commercial-intelligence-platform/
├── app/
│   └── streamlit_app.py
├── benchmarks/
├── cloud/
│   ├── streamlit_app.py
│   └── requirements.txt
├── configs/
│   ├── pricing/
│   ├── simulation.yaml
│   └── simulation_test.yaml
├── demo/
│   ├── data/
│   └── evaluation/
├── docs/
├── infrastructure/
│   └── databricks/
├── knowledge_base/
│   └── pricing/
├── scripts/
│   ├── setup_demo.py
│   ├── run_demo.sh
│   └── run_demo_docker.sh
├── src/commercial_intelligence/
│   ├── agent/
│   ├── analytics/
│   ├── api/
│   ├── evaluation/
│   ├── extraction/
│   ├── governance/
│   ├── ingestion/
│   ├── matching/
│   ├── pricing/
│   ├── quality/
│   ├── rag/
│   ├── simulation/
│   └── storage/
├── tests/
├── Dockerfile
├── compose.demo.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 20. Technical Design Decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Synthetic data | Reproducibility and confidentiality | Limited real-world generalization |
| Medallion architecture | Separation of raw, validated and analytical data | Additional pipeline complexity |
| Deterministic-first matching | Lower computational overhead | Conservative handling of ambiguity |
| Hybrid AI fallback | Recover difficult product matches | Additional inference latency |
| Attribute verification | Reduce incorrect product acceptance | Potential reduction in recall |
| Source verification | Reduce unsupported LLM extractions | May reject incomplete titles |
| Deterministic pricing | Financial reliability and testability | Requires explicit business rules |
| Grounded response formatting | Reduce numerical hallucination risk | Less flexible natural-language output |
| Local LLM inference | Avoid paid inference dependencies | Hardware-dependent performance |
| Human approval | Preserve commercial oversight | Additional operational review |
| SQLite persistence | Lightweight transactional storage | Limited enterprise scalability |
| Local snapshot deployment | Portable demonstration | No live cloud-data connectivity |

---

## 21. Transferability Across Business Domains

Competitive pricing is the flagship demonstration domain.

The underlying analytical, engineering and AI methodology
can be adapted to other business functions.

| Business Domain | Potential Application |
|---|---|
| Procurement | Supplier catalogue matching, offer validation and exception review |
| Marketing | Campaign intelligence and analytical decision support |
| Retail Media | Advertising performance and policy-aware recommendations |
| Logistics | Inventory monitoring and operational risk identification |
| Customer Service | Grounded knowledge retrieval and escalation workflows |
| Finance | Reconciliation, anomaly identification and exception review |
| Product Analytics | Behavioural analysis and commercial opportunity identification |

These are potential applications rather than implemented
or validated capabilities of the current platform.

The transferable pattern is:

    Business problem
        -> Data understanding
        -> Data engineering
        -> Statistical evaluation
        -> Conventional baseline
        -> Selective AI augmentation
        -> Decision modelling
        -> Application delivery
        -> Governance and adoption

---

## 22. Limitations and Future Development

The current release is a functional local portfolio
prototype rather than an enterprise production deployment.

### Data Science Extensions

- Independent matching holdout evaluation.
- Price elasticity estimation.
- Hierarchical demand modelling.
- Demand forecasting.
- Expected profit optimization.
- Uncertainty quantification.
- Causal evaluation of pricing interventions.
- Commercial experimentation.

### Data Engineering Extensions

- Optional live Databricks SQL connectivity.
- Incremental data refresh.
- Scheduled pipeline orchestration.
- Data lineage and operational monitoring.
- Real-world validation using authorized data sources.

### AI and Software Engineering Extensions

- Enterprise authentication and role-based access.
- Durable recommendation storage.
- Session isolation.
- Agent evaluation and observability.
- Hosted container deployment with production security controls.
- Continuous integration.
- Operational monitoring.
- Enterprise-scale persistence.

The current recommendation cache is in memory.
Approval records persist locally in SQLite.

The audit trail is transactional but is not a
tamper-proof enterprise audit system.

The full local application should not be exposed publicly
without additional security and operational controls. The separate cloud
demo isolates temporary approvals per browser session and disables live AI
by default; it is not an enterprise deployment.

---

## 23. Related Portfolio Project

### E-Pharmacy Retail Media Intelligence

A complementary applied data science and machine learning
project focused on:

- Randomized advertising holdout design.
- Causal inference.
- Treatment effect estimation.
- Uplift modelling.
- Incremental return on advertising spend.
- ML inference services.
- Experiment tracking.
- Model monitoring.
- Automated testing.

Repository:

https://github.com/Ojekunle/epharmacy-retail-media

Together, these projects demonstrate complementary
capabilities in statistical modelling, commercial analytics,
data engineering, machine learning and applied AI systems.

---

## 24. Data Privacy and Independence

This project is independently developed for portfolio
and educational purposes.

The demonstration uses synthetic commercial records,
simulated product listings and independently designed
pricing policies.

Competitor URLs use fictional example domains.

The project is not affiliated with or endorsed by
any employer.

It does not connect to employer production systems
or execute live commercial pricing decisions.

---

## Author

**Taiwo Ojekunle**

Data Scientist | Data Engineering | Applied AI

Background in Statistics and Data Science, with professional
experience in commercial analytics, pricing automation,
data engineering and data-driven decision support.

GitHub: https://github.com/Ojekunle
