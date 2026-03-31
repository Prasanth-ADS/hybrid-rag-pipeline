import os
import sys
import json

# Ensure the parent directory is in sys.path for direct execution
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.loader import load_documents
from ingestion.chunker import chunk_documents

def run_ingestion(sources: list[str], output_path: str = "data/chunks.json") -> list[dict]:
    """Runs the full ingestion pipeline: load, chunk, and save."""
    print(f"Starting ingestion for {len(sources)} sources...")
    
    # 1. Load documents
    docs = load_documents(sources)
    print(f"✅ Loaded {len(docs)} documents")
    
    # 2. Chunk documents
    chunks = chunk_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")
    
    # 3. Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=4)
        print(f"✅ Saved to {output_path}")
    except Exception as e:
        print(f"Error saving to {output_path}: {e}")
        
    return chunks

if __name__ == "__main__":
    # Ingest the specific PDF file
    pdf_file = r"c:\Users\mostr\OneDrive\Desktop\papers\1-bit AI Infra.pdf"
    
    # Run ingestion
    run_ingestion([pdf_file])
