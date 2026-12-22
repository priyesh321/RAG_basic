import time
from typing import Any

import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import Settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768 # all-mpnet-base-v2

_active_model: Any = None
_model_type: str | None = None


class EmbeddingFallbackTriggered(RuntimeError):
    """Signals that ingestion must restart after switching embedding providers."""


def _probe_gemini():
    """Probes the Gemini API to check if it's available and working."""
    try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=Settings.GEMINI_API_KEY
        )
        test_embedding = model.embed_query("test")
        if len(test_embedding) == _GEMINI_DIM:
            logfire.info("✅ Gemini API is available and working.")
            return model
        else:
            logfire.warning("⚠️ Gemini API returned unexpected embedding dimension.")
            return None
    except Exception as e:
        logfire.warning(f"⚠️ Gemini API probe failed: {e}")
        return None    
    

def _load_fallback():
    """Loads the fallback embedding model."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-mpnet-base-v2')
    logfire.info("✅ Fallback embedding model loaded.")
    return model


def _init():
    global _active_model, _model_type

    if _active_model is not None:
        return
    gemini_model = _probe_gemini()
    if gemini_model:
        _active_model = gemini_model
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embeddings_dim() -> int:
     """Return the dimension of the embeddings based on the active model."""
     _init()
     return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


def embed_batch(batch: list[str]) -> list[list[float]]:
    """Embeds a batch of texts using the active model."""
    global _active_model, _model_type

    if _model_type == "gemini":
        try:
            return _active_model.embed_documents(batch)
        except Exception as error:
            message = str(error).lower()
            quota_exhausted = any(
                marker in message
                for marker in ("resource_exhausted", "quota exceeded", "429")
            )
            if quota_exhausted:
                logfire.warning(
                    "Gemini embedding quota exhausted; loading the local fallback "
                    "and restarting ingestion to avoid mixing embedding dimensions."
                )
                fallback_model = _load_fallback()
                _active_model = fallback_model
                _model_type = "fallback"
                raise EmbeddingFallbackTriggered(
                    "Gemini quota exhausted; restart ingestion with local embeddings."
                ) from error

            logfire.error(f"❌ Gemini embedding failed: {error}")
            raise
    else:
        return _active_model.encode(batch, convert_to_numpy=True).tolist()


def embed_query(query: str) -> list[float]:
    """Embeds a single query using the active model."""
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embeds a list of texts in batches."""
    _init()

    embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        with logfire.span(f"Embedding batch {i // BATCH_SIZE + 1}/{(len(texts) + BATCH_SIZE - 1) // BATCH_SIZE}"):
            logfire.info(f"Embedding {len(batch)} texts...")
            embeddings.extend(embed_batch(batch))
            time.sleep(0.1)  # To avoid rate limits
    return embeddings
  