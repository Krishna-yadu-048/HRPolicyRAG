FROM python:3.11-slim
WORKDIR /app

# uv, copied straight from its own image — no pip/curl install step needed.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Exact versions from uv.lock, without the dev tools.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache --python /usr/local/bin/python
ENV PATH="/app/.venv/bin:$PATH"

# Pre-download the BM25 model at BUILD time (see docs/12) so the container
# never has to fetch it from HuggingFace on a cold start.
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

COPY hr_assistant/ ./hr_assistant/
COPY ui/ ./ui/
COPY data/ ./data/
COPY app.py ingest.py evaluate.py main.py demo_reliability.py redteam_test.py ./

ENV PORT=8080
EXPOSE 8080

# Default command: the Streamlit app. docker-compose / `docker compose run`
# override this to run evaluate.py etc.
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false"]
