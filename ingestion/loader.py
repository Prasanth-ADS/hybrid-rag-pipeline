import pdfplumber
import requests
from bs4 import BeautifulSoup
import os

def load_pdf(filepath: str) -> list[dict]:
    """Loads text from a PDF file using pdfplumber."""
    docs = []
    try:
        with pdfplumber.open(filepath) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    docs.append({
                        "text": text,
                        "source": filepath,
                        "section": f"page_{i+1}"
                    })
    except Exception as e:
        print(f"Error loading PDF {filepath}: {e}")
    return docs

def load_txt(filepath: str) -> list[dict]:
    """Reads a plain text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
            return [{
                "text": text,
                "source": os.path.basename(filepath),
                "section": "full"
            }]
    except Exception as e:
        print(f"Error loading TXT {filepath}: {e}")
        return []

def load_web(url: str) -> list[dict]:
    """Scrapes visible paragraph text from a URL."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract text from paragraphs
        paragraphs = soup.find_all('p')
        text = "\n".join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
        
        if text:
            return [{
                "text": text,
                "source": url,
                "section": "web"
            }]
    except Exception as e:
        print(f"Error loading web URL {url}: {e}")
    return []

def load_documents(sources: list[str]) -> list[dict]:
    """Unified loader that auto-detects type and combines results."""
    all_docs = []
    for source in sources:
        if source.startswith("http://") or source.startswith("https://"):
            all_docs.extend(load_web(source))
        elif source.lower().endswith(".pdf"):
            all_docs.extend(load_pdf(source))
        elif source.lower().endswith(".txt"):
            all_docs.extend(load_txt(source))
        else:
            print(f"Skipping unknown source type: {source}")
    return all_docs

if __name__ == "__main__":
    # Small test if run directly
    print("Testing loader.py...")
    # Add a dummy test here if needed, or just let pipeline.py handle it.
