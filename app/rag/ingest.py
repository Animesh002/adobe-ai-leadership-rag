import os
from pypdf import PdfReader
import numpy as np
from openai import OpenAI
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_DIM, OPENAI_API_KEY, USE_PINECONE

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

client = OpenAI(api_key=OPENAI_API_KEY)

def load_documents():
    texts = []
    raw_dir = "data/raw"
    if not os.listdir(raw_dir):
        raise ValueError("No documents uploaded yet! Please upload PDFs/TXT in the UI first.")
    
    for filename in os.listdir(raw_dir):
        path = os.path.join(raw_dir, filename)
        if filename.endswith(".pdf"):
            reader = PdfReader(path)
            full_text = "".join(page.extract_text() or "" for page in reader.pages)
            texts.append((filename, full_text))
        elif filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                texts.append((filename, f.read()))
    return texts

def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start = end - CHUNK_OVERLAP
    return chunks

def embed_chunks(chunks):
    embeddings = []
    for chunk in chunks:
        if not chunk.strip():
            embeddings.append([0.0] * EMBEDDING_DIM)
            continue
        resp = client.embeddings.create(model="text-embedding-3-small", input=chunk)
        embeddings.append(resp.data[0].embedding)
    return embeddings

def ingest():
    docs = load_documents()
    all_chunks = []
    all_metadata = []
    
    for doc_name, full_text in docs:
        chunks = chunk_text(full_text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({
                "doc_name": doc_name,
                "chunk_id": i,
                "source": f"{doc_name} - chunk {i}"
            })

    embeddings = embed_chunks(all_chunks)

    if USE_PINECONE:
        from app.vectorstore.pinecone_store import store_in_pinecone
        store_in_pinecone(all_chunks, embeddings, all_metadata)
    else:
        from app.vectorstore.faiss_store import store_in_faiss
        store_in_faiss(all_chunks, embeddings, all_metadata)

    print(f"✅ Successfully ingested {len(all_chunks)} chunks from {len(docs)} documents")
    return all_chunks, embeddings, all_metadata