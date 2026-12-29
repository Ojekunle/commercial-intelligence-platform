# Streamlit Community Cloud demo

Deploy the browser-accessible demo from this branch. It uses the original
pricing and approval services, bundled synthetic records and recorded benchmark.
No Docker daemon, Databricks account, downloaded model weights or paid API is
required for the default experience.

## Deploy

1. Visit https://share.streamlit.io and sign in with GitHub.
2. Select **Create app**, then **Yup, I have an app**.
3. Repository: `Ojekunle/commercial-intelligence-platform`.
4. Branch: `streamlit-cloud-demo` (or `main` once the changes are merged).
5. Main file path: `cloud/streamlit_app.py`.
6. Under Advanced settings choose **Python 3.12**. The separate dependency
   file `cloud/requirements.txt` is next to the entry point.
7. Deploy, check app logs, and test the URL in a private browser window before
   sharing. No secrets are needed for the default app.

## What runs live

- Coverage analytics over the bundled data, via the original pricing service.
- Policy-constrained competitive pricing with the existing engine.
- Human approval and audit recording with the original SQLite service.
- Per-session temporary SQLite databases, no shared approvals and no live
  execution; the history disappears when the session is reset or expires.

Matching results are recorded from the synthetic development benchmark, not
fresh inference. The cloud app does not reproduce the large simulation, run
Databricks, scrape live offers, run local Ollama or use BGE-M3/Qdrant retrieval.
Prices are based on the synthetic catalogue and assumed stock of 100 units.
The full local Docker demonstration remains unchanged.

## Optional live AI (requires owner authorization and external inference)

To activate the original LangGraph tool-calling workflow with a hosted OpenAI
chat model, add these values to the app's **Secrets** through Streamlit's UI:

```toml
OPENAI_API_KEY = "YOUR_SERVER_SIDE_KEY"
CLOUD_AI_MODEL = "gpt-4.1-mini"
CLOUD_AI_ACCESS_CODE = "A_LONG_RANDOM_REVIEWER_ACCESS_CODE"
```

Do not commit these values or send an API key to reviewers. Use a private app
when possible, give the reviewer only the access code, and set provider-side
usage limits. The optional agent has a process-local 30-request cap and a
two-tool-round limit; these do not constitute a durable global spending cap.
Hosted AI may incur charges. The cloud agent uses lexical retrieval over the
same original policy documents instead of the local BGE-M3/Qdrant stack.
Never enter real employer or personal data in prompts. No live hosted API call
is part of the regression tests; confirm actual provider access separately.

## Test locally without Docker

From the repository root, create a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv-cloud
source .venv-cloud/bin/activate
pip install -r cloud/requirements.txt
python -m unittest cloud.test_demo -v
streamlit run cloud/streamlit_app.py
```

Open http://localhost:8501.

This is an independently developed synthetic portfolio demonstration. It is
not enterprise authentication, a production service or a durable audit system.
