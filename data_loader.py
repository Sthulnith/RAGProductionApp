# data_loader.py
import os
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF for PDF text extraction

load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Use Gemini text embedding model
EMBED_MODEL = "text-embedding-004"


def load_and_chunk_pdf(pdf_path, chunk_size=1000, overlap=200):
    """Load PDF and split text into chunks."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text")

    # Split text into overlapping chunks
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def embed_texts(texts):
    """Generate embeddings for a list of texts using Gemini Embeddings API."""
    model = genai.GenerativeModel(EMBED_MODEL)
    vectors = []
    for text in texts:
        try:
            response = genai.embed_content(model=EMBED_MODEL, content=text)
            vectors.append(response["embedding"])
        except Exception as e:
            print(f"[ERROR] Gemini embedding failed: {e}")
            vectors.append([0.0] * 768)  # fallback vector length
    return vectors
