import numpy as np
from openai import OpenAI
import os
from config.settings import USE_PINECONE, OPENAI_API_KEY
from config.settings import FAISS_INDEX_PATH, FAISS_META_PATH

client = OpenAI(api_key=OPENAI_API_KEY)

def embed_query(question):
    print(f"[DEBUG] Embedding query: '{question[:60]}...'")
    resp = client.embeddings.create(model="text-embedding-3-small", input=question)
    emb = resp.data[0].embedding
    print(f"[DEBUG] Query embedding length: {len(emb)} (should be 1536)")
    return emb

def retrieve(question, top_k=5):
    print("\n[RETRIEVAL START] ========================================")
    print(f"Question: {question}")
    print(f"top_k = {top_k} | Using {'Pinecone' if USE_PINECONE else 'FAISS'}")

    q_emb = embed_query(question)
    
    results = None
    
    if USE_PINECONE:
        print("[DEBUG] Trying Pinecone ...")
        try:
            from app.vectorstore.pinecone_store import query_pinecone
            results = query_pinecone(q_emb, top_k)
            print(f"[DEBUG] Pinecone returned {len(results) if results else 0} matches")
            if results:
                print(f"First match sample: {results[0][0][:70]}... | score: {results[0][1].get('score','n/a') if isinstance(results[0][1], dict) else 'n/a'}")
                return results
            else:
                print("[DEBUG] Pinecone returned empty list")
        except Exception as e:
            print(f"[ERROR] Pinecone failed: {str(e)} → falling back to FAISS")
    
    # FAISS fallback / primary
    print("[DEBUG] Trying FAISS ...")
    try:
        if not (os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH)):
            print(f"[WARN] FAISS files missing:")
            print(f"  Index: {FAISS_INDEX_PATH} → {'exists' if os.path.exists(FAISS_INDEX_PATH) else 'MISSING'}")
            print(f"  Meta:  {FAISS_META_PATH}  → {'exists' if os.path.exists(FAISS_META_PATH) else 'MISSING'}")
            print("[RETRIEVAL END] → Returning empty []")
            return []
        
        from app.vectorstore.faiss_store import query_faiss
        results = query_faiss(q_emb, top_k)
        print(f"[DEBUG] FAISS returned {len(results) if results else 0} matches")
        if results:
            print(f"First match sample: {results[0][0][:70]}... | doc: {results[0][1].get('doc_name','?')}")
        else:
            print("[DEBUG] FAISS returned empty list")
    except Exception as e:
        print(f"[ERROR] FAISS query failed: {str(e)}")
        return []
    
    if not results:
        print("[RETRIEVAL END] No relevant chunks found in any store → []")
    else:
        print(f"[RETRIEVAL END] Found {len(results)} chunks")
    
    return results or []