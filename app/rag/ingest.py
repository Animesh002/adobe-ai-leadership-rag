import os
from pathlib import Path
import time
from datetime import datetime
from pypdf import PdfReader
from docx import Document
import numpy as np
from openai import OpenAI
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_DIM, OPENAI_API_KEY, USE_PINECONE
from concurrent.futures import ThreadPoolExecutor, as_completed

os.makedirs("data/raw", exist_ok=True)
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=OPENAI_API_KEY)


def log(msg, level="INFO"):
    """Clear timestamped logs so you can see exactly what's happening"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prefix = {"INFO": "[INFO]", "START": "[START]", "DONE": "[DONE]", "WARN": "[WARN]", "ERROR": "[ERROR]"}.get(level, "[INFO]")
    print(f"{ts} {prefix} {msg}")


def _load_single_file(path: Path, filename: str):
    """Helper to avoid code duplication when reading PDF/DOCX/TXT"""
    try:
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(path)
            full_text = "".join(page.extract_text() or "" for page in reader.pages)
            return full_text
        elif filename.lower().endswith(".docx"):
            doc = Document(path)
            full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            return full_text
        elif filename.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                full_text = f.read()
            return full_text
        return None
    except Exception as e:
        log(f"⚠️ Could not read {filename}: {e}", "WARN")
        return None


def load_documents():
    """Load ONLY new files from data/raw/ (never raises anymore in incremental mode)"""
    documents = []
    raw_dir = Path("data/raw")
    files = [f for f in os.listdir(raw_dir) if (raw_dir / f).is_file()]
    
    if not files:
        log("No new files in data/raw/ → this is normal in incremental mode", "INFO")
        return []

    log(f"Found {len(files)} new file(s) in data/raw/")
    
    for filename in files:
        path = raw_dir / filename
        start_time = time.time()
        full_text = _load_single_file(path, filename)
        if full_text is not None:
            documents.append((filename, full_text))
            duration = time.time() - start_time
            log(f"Loaded NEW: {filename} ({len(full_text):,} chars, {duration:.2f}s)")
    
    return documents


def load_processed_documents():
    """Load previously processed files (only used in FAISS full-rebuild mode)"""
    documents = []
    if not PROCESSED_DIR.exists():
        return documents

    log("FAISS mode → also loading all files from data/processed/ for full index rebuild...")
    for filename in os.listdir(PROCESSED_DIR):
        path = PROCESSED_DIR / filename
        if path.is_file():
            start_time = time.time()
            full_text = _load_single_file(path, filename)
            if full_text is not None:
                documents.append((filename, full_text))
                duration = time.time() - start_time
                log(f"Loaded PREVIOUS: {filename} ({len(full_text):,} chars, {duration:.2f}s)")
    log(f"Loaded {len(documents)} previously processed document(s)")
    return documents


def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP
    return chunks


def embed_single_chunk(chunk):
    if not chunk.strip():
        return [0.0] * EMBEDDING_DIM
    try:
        resp = client.embeddings.create(model="text-embedding-3-small", input=chunk)
        return resp.data[0].embedding
    except Exception as e:
        log(f"Embedding error for a chunk: {e}", "ERROR")
        return [0.0] * EMBEDDING_DIM


def embed_chunks(chunks, max_workers=8):
    if not chunks:
        return []
    log(f"Starting parallel embedding of {len(chunks)} chunks (workers={max_workers})...", "START")
    start_time = time.time()
    embeddings = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {executor.submit(embed_single_chunk, chunk): i for i, chunk in enumerate(chunks)}
        completed = 0
        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            try:
                embeddings[idx] = future.result()
                completed += 1
                if completed % 20 == 0 or completed == len(chunks):
                    log(f"Embedded {completed}/{len(chunks)} chunks")
            except Exception as e:
                log(f"Thread failed for chunk {idx}: {e}", "ERROR")
                embeddings[idx] = [0.0] * EMBEDDING_DIM
    log(f"Embedding finished — {len(chunks)} vectors ready ({time.time() - start_time:.2f}s)", "DONE")
    return embeddings


def ingest():
    log("===== Starting ingestion process =====", "START")
    overall_start = time.time()

    # === THIS FIXES BOTH YOUR ISSUES ===
    log(f"Vector store mode → {'Pinecone (incremental upsert - only new files)' if USE_PINECONE else 'FAISS (full index rebuild - all files)' }", "INFO")

    # Always load new files from raw/
    raw_docs = load_documents()

    if USE_PINECONE:
        docs_to_process = raw_docs
    else:
        processed_docs = load_processed_documents()
        docs_to_process = raw_docs + processed_docs
        log(f"FAISS full rebuild: {len(raw_docs)} new + {len(processed_docs)} previous = {len(docs_to_process)} total documents")

    if not docs_to_process:
        log("No documents to process this time", "INFO")
        return [], [], []

    all_chunks = []
    all_metadata = []
    successfully_moved_files = []   # only the new ones from raw/

    raw_doc_names = {name for name, _ in raw_docs}   # used to know which files to move

    for doc_name, full_text in docs_to_process:
        try:
            is_new = doc_name in raw_doc_names
            log(f"Processing {'NEW' if is_new else 'PREVIOUS (FAISS only)'} document: {doc_name}")

            chunks = chunk_text(full_text)
            doc_chunks_start = len(all_chunks)

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "doc_name": doc_name,
                    "chunk_id": i,
                    "source": f"{doc_name} - chunk {i}"
                })

            doc_embeddings = embed_chunks(chunks)

            if USE_PINECONE:
                from app.vectorstore.pinecone_store import store_in_pinecone
                store_in_pinecone(chunks, doc_embeddings, all_metadata[doc_chunks_start:], batch_size=50)
            # FAISS store happens once at the end (full rebuild)

            if is_new:
                successfully_moved_files.append(doc_name)

            log(f"✓ Processed: {doc_name} ({len(chunks)} chunks)")

        except Exception as e:
            log(f"Failed to process {doc_name}: {e}", "ERROR")
            continue

    # === FAISS full rebuild (this was the bug causing "only one document") ===
    if not USE_PINECONE:
        log("FAISS: Rebuilding complete index with ALL documents...", "START")
        store_start = time.time()
        from app.vectorstore.faiss_store import store_in_faiss
        full_embeddings = embed_chunks(all_chunks)
        store_in_faiss(all_chunks, full_embeddings, all_metadata)
        log(f"FAISS index rebuilt successfully ({time.time() - store_start:.2f}s)", "DONE")

    # Move only the NEW files from raw → processed
    if successfully_moved_files:
        log(f"Moving {len(successfully_moved_files)} new file(s) to data/processed/")
        raw_path = Path("data/raw")
        moved_count = 0
        for filename in list(raw_path.iterdir()):
            if filename.name in successfully_moved_files:
                dest = PROCESSED_DIR / filename.name
                if dest.exists():
                    dest.unlink()
                filename.rename(dest)
                log(f"  → Moved: {filename.name}")
                moved_count += 1
        log(f"Moved {moved_count} file(s)")

    total_time = time.time() - overall_start
    log(f"✅ Ingestion finished — {len(all_chunks)} chunks from {len(docs_to_process)} document(s) ({total_time:.2f}s total)", "DONE")
    log("===== Ingestion complete =====", "DONE")

    # Return new chunks only (Pinecone) or everything (FAISS) — doesn't affect retrieval
    return all_chunks, embed_chunks(all_chunks) if all_chunks else [], all_metadata