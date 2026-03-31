import os
import json
import chromadb
from sentence_transformers import SentenceTransformer

# Initialize the embedding model globally so it's only loaded once
embedding_model = SentenceTransformer("BAAI/bge-small-en")

# Initialize ChromaDB persistent client globally
CHROMA_DB_PATH = "data/chroma_db"
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

def build_vector_store(chunks_path: str = "data/chunks.json") -> None:
    """Embeds all chunks and stores them in ChromaDB."""
    # 1. Load chunks from the JSON file
    if not os.path.exists(chunks_path):
        print(f"Error: {chunks_path} not found.")
        return
        
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    print(f"Loading {len(chunks)} chunks into ChromaDB...")

    # 2. Create (or get existing) a ChromaDB collection named "rag_chunks"
    collection = chroma_client.get_or_create_collection(
        name="rag_chunks",
        metadata={"hnsw:space": "cosine"} # cosine similarity is standard for bge models
    )
    
    # 3. Embed chunks and add to ChromaDB
    # We can batch sentences for faster embedding
    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = [{"source": chunk["source"], "section": chunk["section"]} for chunk in chunks]
    
    # Generate embeddings
    print("Generating embeddings (this may take a minute)...")
    embeddings = embedding_model.encode(texts, show_progress_bar=True).tolist()
    
    # Add to ChromaDB in batches
    batch_size = 10
    total_added = 0
    for i in range(0, len(chunks), batch_size):
        end_idx = min(i + batch_size, len(chunks))
        collection.upsert(
            ids=ids[i:end_idx],
            embeddings=embeddings[i:end_idx],
            metadatas=metadatas[i:end_idx],
            documents=texts[i:end_idx]
        )
        total_added += (end_idx - i)
        print(f"Added {total_added}/{len(chunks)} chunks...")
        
    print(f"✅ Embedded and stored {total_added} chunks in ChromaDB")


def similarity_search(query: str, k: int = 10) -> list[dict]:
    """Embeds a query and returns top k similar chunks from ChromaDB."""
    # Create (or get) the collection
    collection = chroma_client.get_or_create_collection(name="rag_chunks")
    
    if collection.count() == 0:
        print("Collection is empty. Build the vector store first.")
        return []
        
    # Generate embedding for the query
    query_embedding = embedding_model.encode([query]).tolist()[0]
    
    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    
    # Process results into list of dicts
    formatted_results = []
    
    # results["documents"], results["metadatas"], results["distances"] are lists of lists
    if results["ids"] and len(results["ids"][0]) > 0:
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        
        for i in range(len(ids)):
            # Convert cosine distance to cosine similarity (1 - distance)
            score = 1.0 - distances[i]
            
            formatted_results.append({
                "text": docs[i],
                "source": metas[i]["source"],
                "section": metas[i]["section"],
                "chunk_id": ids[i],
                "score": score
            })
            
    return formatted_results


if __name__ == "__main__":
    # 1. Build Vector Store
    build_vector_store()
    
    # 2. Run Similarity Search
    query = "what is this document about?"
    print(f"\n🔍 Top 3 results for: \"{query}\"")
    results = similarity_search(query, k=3)
    
    # 3. Pretty print the results
    for i, res in enumerate(results):
        print(f"  [{i+1}] score: {res['score']:.2f} | source: {res['source']} | text: {res['text'][:100]}...")
