"""Shared test setup. No test touches the network, a real model or .env:
every key is cleared here, before hr_assistant.config is imported."""

import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for name in (
    "PROJECT_ID", "LOCATION", "GCS_BUCKET_NAME", "JINA_API_KEY", "QDRANT_URL", "QDRANT_API_KEY",
    "GROQ_API_KEY", "LANGSMITH_API_KEY", "APP_MODE", "LLM_PROVIDER", "GUARDRAIL_PROVIDER",
    "DATABASE_URL", "HR_TODAY", "DEMO_MODE", "EMPLOYEE_EMAIL_MAP",
):
    os.environ.pop(name, None)
os.environ["LANGSMITH_TRACING"] = "false"
