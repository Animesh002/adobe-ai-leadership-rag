import numpy as np
from openai import OpenAI
import os
from config.settings import USE_PINECONE, OPENAI_API_KEY
from config.settings import FAISS_INDEX_PATH, FAISS_META_PATH

client = OpenAI(api_key=OPENAI_API_KEY)

def embed_query(question):
    resp = client.embeddings.create(model="text-embedding-3-small", input=question)
    return resp.data[0].embedding

def retrieve(question, top_k=5):
    q_emb = embed_query(question)
    
    results = None
    
    if USE_PINECONE:
        try:
            from app.vectorstore.pinecone_store import query_pinecone
            results = query_pinecone(q_emb, top_k)
            if results:
                return results
        except Exception as e:
            print(f"Pinecone failed: {str(e)} → falling back to FAISS")
    
    # FAISS fallback
    try:
        from app.vectorstore.faiss_store import query_faiss
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
            results = query_faiss(q_emb, top_k)
        else:
            print("FAISS index not found — no documents processed yet")
            return []  # ← return empty instead of crashing
    except Exception as e:
        print(f"FAISS fallback also failed: {str(e)}")
        return []
    
    if not results:
        print("No relevant chunks found in any store")
    
    return results or []