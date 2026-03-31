import tiktoken
import nltk
import os

# Download NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

def chunk_documents(docs: list[dict], max_tokens: int = 400, overlap_tokens: int = 50) -> list[dict]:
    """Splits documents into sentence-aware chunks using tiktoken for counting."""
    encoding = tiktoken.get_encoding("cl100k_base")
    chunked_docs = []

    for doc in docs:
        text = doc["text"]
        source = doc["source"]
        section = doc["section"]
        
        sentences = nltk.sent_tokenize(text)
        
        current_chunk_sentences = []
        current_chunk_tokens = 0
        chunk_count = 0
        
        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            sentence_tokens = len(encoding.encode(sentence))
            
            # If a single sentence exceeds max_tokens, we might need to truncate or split it, 
            # but for now we follow the logic of accumulating until limit.
            if current_chunk_tokens + sentence_tokens > max_tokens and current_chunk_sentences:
                # Save current chunk
                chunk_text = " ".join(current_chunk_sentences)
                chunk_count += 1
                chunked_docs.append({
                    "text": chunk_text,
                    "source": source,
                    "section": section,
                    "chunk_id": f"{os.path.basename(source)}_{section}_chunk_{chunk_count}"
                })
                
                # Handle overlap: backtrack sentences to fulfill overlap_tokens
                overlap_text = ""
                overlap_sentences = []
                overlap_tokens_count = 0
                
                for back_idx in range(len(current_chunk_sentences) - 1, -1, -1):
                    s = current_chunk_sentences[back_idx]
                    s_tokens = len(encoding.encode(s))
                    if overlap_tokens_count + s_tokens <= overlap_tokens:
                        overlap_sentences.insert(0, s)
                        overlap_tokens_count += s_tokens
                    else:
                        break
                
                current_chunk_sentences = overlap_sentences
                current_chunk_tokens = overlap_tokens_count
                # Move to next sentence in current loop iteration
            
            current_chunk_sentences.append(sentence)
            current_chunk_tokens += sentence_tokens
            i += 1
            
        # Add final chunk if exists
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunk_count += 1
            chunked_docs.append({
                "text": chunk_text,
                "source": source,
                "section": section,
                "chunk_id": f"{os.path.basename(source)}_{section}_chunk_{chunk_count}"
            })

    return chunked_docs

if __name__ == "__main__":
    # Test block
    fake_docs = [
        {
            "text": "This is a sentence. This is another sentence. It should be long enough to test chunking. " * 20,
            "source": "test.txt",
            "section": "full"
        },
        {
            "text": "Short document here.",
            "source": "short.txt",
            "section": "full"
        }
    ]
    
    chunks = chunk_documents(fake_docs, max_tokens=50, overlap_tokens=10)
    print(f"Generated {len(chunks)} chunks.")
    for chunk in chunks[:3]:
        print(f"--- {chunk['chunk_id']} ---\n{chunk['text'][:100]}...\n")
