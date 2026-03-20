import faiss
import numpy as np
import pickle
import os

FAISS_PATH = "vector_db/faiss_index/index.faiss"
META_PATH = "vector_db/faiss_index/meta.pkl"
os.makedirs("vector_db/faiss_index", exist_ok=True)

def store_in_faiss(chunks, embeddings, metadata):
    emb_array = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(len(embeddings[0]))
    index.add(emb_array)
    faiss.write_index(index, FAISS_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump((chunks, metadata), f)
    print("✅ Stored in FAISS fallback")

def query_faiss(query_emb, top_k=5):
    index = faiss.read_index(FAISS_PATH)
    q = np.array([query_emb]).astype("float32")
    _, idx = index.search(q, top_k)
    with open(META_PATH, "rb") as f:
        chunks, meta = pickle.load(f)
    return [(chunks[i], meta[i]) for i in idx[0]]