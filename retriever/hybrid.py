from retriever.dense import similarity_search
from retriever.sparse import build_bm25_index, bm25_search

# Load BM25 index once at module load time
bm25_model, chunks = build_bm25_index()

def hybrid_search(query: str, k: int = 10, alpha: float = 0.7) -> list[dict]:
    """
    Combines dense and sparse results using a weighted score fusion.
    final_score = alpha * dense_score + (1 - alpha) * bm25_score
    """
    # 1. Get results from both retrievers
    # Request more results initially to ensure a good intersection
    dense_results = similarity_search(query, k=k)
    sparse_results = bm25_search(query, bm25_model, chunks, k=k)
    
    # 2. Extract scores and metadata into dictionaries indexed by chunk_id
    dense_scores = {res["chunk_id"]: res["score"] for res in dense_results}
    sparse_scores = {res["chunk_id"]: res["score"] for res in sparse_results}
    
    # 3. Create a unified pool of unique chunk_ids
    all_chunk_ids = set(dense_scores.keys()).union(set(sparse_scores.keys()))
    
    # 4. Create a mapping for chunk_id -> document details
    # This allows us to retrieve text, source, etc. later
    chunk_details = {}
    for res in dense_results + sparse_results:
        if res["chunk_id"] not in chunk_details:
            chunk_details[res["chunk_id"]] = {
                "text": res["text"],
                "source": res["source"],
                "section": res["section"],
                "chunk_id": res["chunk_id"],
            }
            
    # 5. Compute final scores
    merged_results = []
    for chunk_id in all_chunk_ids:
        d_score = dense_scores.get(chunk_id, 0.0)
        s_score = sparse_scores.get(chunk_id, 0.0)
        
        final_score = (alpha * d_score) + ((1 - alpha) * s_score)
        
        details = chunk_details[chunk_id].copy()
        details["score"] = final_score
        merged_results.append(details)
        
    # 6. Sort by final score descending
    merged_results.sort(key=lambda x: x["score"], reverse=True)
    
    # 7. Return top k
    return merged_results[:k]

if __name__ == "__main__":
    # Test Query 1
    query_1 = "1-bit LLM inference on CPU"
    print(f"🔍 Hybrid Top 5: \"{query_1}\"")
    results_1 = hybrid_search(query_1, k=5)
    for i, res in enumerate(results_1):
         print(f"  [{i+1}] score: {res['score']:.2f} | chunk: {res['chunk_id']} | text: {res['text'][:120]}...")
         
    print("\n" + "-"*50 + "\n")
    
    # Test Query 2
    query_2 = "statement of contribution authors"
    print(f"🔍 Hybrid Top 5: \"{query_2}\"")
    results_2 = hybrid_search(query_2, k=5)
    for i, res in enumerate(results_2):
         print(f"  [{i+1}] score: {res['score']:.2f} | chunk: {res['chunk_id']} | text: {res['text'][:120]}...")
