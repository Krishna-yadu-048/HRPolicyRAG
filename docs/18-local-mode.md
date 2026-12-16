# 18. Local Mode

Run the whole assistant on one machine with a single free key from
[console.groq.com](https://console.groq.com). No Google Cloud, Qdrant Cloud
or Jina account is needed.

## Quick start

```powershell
uv sync
Copy-Item .env.example .env        # then set GROQ_API_KEY
uv run python ingest.py
uv run streamlit run app.py
```

The first `ingest.py` downloads the embedding model (about 0.5 GB). The first
question downloads the reranker (about 1.1 GB). Both are cached after that.

## What changes between the modes

| Part | Cloud mode | Local mode |
|---|---|---|
| Policy files | Cloud Storage | `data/` folder |
| Vector store | Qdrant Cloud | Qdrant on disk, in `.local/` |
| Embeddings | Jina API, `jina-embeddings-v2-base-en` | The same model through FastEmbed |
| Reranker | Jina API, `jina-reranker-v2-base-multilingual` | The same model through FastEmbed |
| Chat model | Gemini, with Groq as fallback | Groq |
| Safety check | Model Armor | One call to the chat model |

`APP_MODE` picks the mode. If it isn't set, the app uses cloud mode when
`PROJECT_ID` is set, so an existing deployment needs no change.

`LLM_PROVIDER` is separate. `APP_MODE=local` with `LLM_PROVIDER=vertex` keeps
the documents and search on your machine and asks Gemini.

## Good to know

- **One program at a time.** Only one process can open the on-disk store.
  Stop the Streamlit app before running `ingest.py` or an evaluation.
- **Scores can differ slightly from cloud mode.** The models are the same, but
  the local versions run in ONNX. Recheck `RELEVANCE_THRESHOLD` if good
  answers come back as "not found".
- **Smaller download.** Set
  `LOCAL_RERANKER_MODEL=jinaai/jina-reranker-v1-turbo-en` (0.15 GB). Its scores
  are on a different scale, so recheck the threshold.
- **Licence.** `jina-reranker-v2-base-multilingual` is licensed for
  non-commercial use (CC BY-NC 4.0).
