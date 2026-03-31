import os
import json
from rank_bm25 import BM25Okapi

def build_bm25_index(chunks_path: str = "data/chunks.json") -> tuple:
    """Loads chunks and builds a BM25 index."""
    if not os.path.exists(chunks_path):
        print(f"Error: {chunks_path} not found.")
        return None, []
        
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    # Tokenize each chunk by lowercasing and splitting on whitespace
    tokenized_corpus = [chunk["text"].lower().split() for chunk in chunks]
    
    # Initialize BM25 Model
    bm25_model = BM25Okapi(tokenized_corpus)
    return bm25_model, chunks

def bm25_search(query: str, bm25_model, chunks: list[dict], k: int = 10) -> list[dict]:
    """Retrieves top-k results using the BM25 index."""
    if bm25_model is None or not chunks:
        return []
        
    # Tokenize query
    tokenized_query = query.lower().split()
    
    # Get scores for all chunks
    scores = bm25_model.get_scores(tokenized_query)
    
    # Check max score for normalization
    max_score = max(scores) if len(scores) > 0 else 0
    if max_score <= 0:
        return []
        
    # Normalize scores and pair with chunk indexes
    scored_chunks = []
    for i, score in enumerate(scores):
        if score > 0:
            norm_score = score / max_score
            scored_chunks.append((norm_score, chunks[i]))
            
    # Sort by score descending and take top k
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_results = scored_chunks[:k]
    
    # Format the results
    formatted_results = []
    for score, chunk in top_results:
        formatted_results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "section": chunk["section"],
            "chunk_id": chunk["chunk_id"],
            "score": score
        })
        
    return formatted_results

if __name__ == "__main__":
    bm25_model, chunks = build_bm25_index()
    if bm25_model:
        query = "1-bit LLM inference CPU kernel"
        print(f"🔍 BM25 Top 3 results for: \"{query}\"")
        results = bm25_search(query, bm25_model, chunks, k=3)
        for i, res in enumerate(results):
             print(f"  [{i+1}] score: {res['score']:.2f} | chunk_id: {res['chunk_id']} | text: {res['text'][:100]}...")
