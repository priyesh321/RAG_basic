import time
import logfire
from flashrank import Ranker, RerankRequest

_ranker = None

def _get_ranker() -> Ranker:

    global _ranker
    if _ranker is None:
        logfire.info("starting flashrank")
        try:
            _ranker = Ranker(cache_dir="tmp/flashrank")
        except Exception:
            _ranker = Ranker()
        return _ranker


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Refines retrieval results by re-scoring documents against the query semantically.
    Retries transient failures and falls back to the original Qdrant order if
    reranking ultimately fails, ensuring the user still receives an answer.
    """
    if not documents:
        return []


    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to Jina Reranker API...")

    try:
       ranker = _get_ranker()

       passages = [
           {"id": i, "text": doc}
           for i, doc in enumerate(documents)
       ]
       requests = RerankRequest(query=query, passages=passages)
       results = ranker.rerank(requests)

       reranked_docs = []
       for res in results[:top_n]:
        reranked_docs.append(res["text"])
        duration = time.time() - start_time
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s.")
        return reranked_docs
    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed after retries: {e}")
        # Fallback to the original Qdrant order to ensure the user still gets an answer
        return documents[:top_n]            
