import uuid
from pinecone import Pinecone, ServerlessSpec
from config.settings import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_DIM
import time

pc = Pinecone(api_key=PINECONE_API_KEY)

def init_pinecone():
    if not pc.has_index(PINECONE_INDEX_NAME):
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"✅ Created new Pinecone index: {PINECONE_INDEX_NAME}")
    return pc.Index(PINECONE_INDEX_NAME)

def store_in_pinecone(chunks, embeddings, metadata, batch_size=50):   # ← lowered default
    index = init_pinecone()
    
    total = len(chunks)
    print(f"→ Upserting {total} vectors in batches of {batch_size} ...")
    
    for start in range(0, total, batch_size):
        end = start + batch_size
        batch_chunks = chunks[start:end]
        batch_embs   = embeddings[start:end]
        batch_meta   = metadata[start:end]
        
        vectors = []
        for chunk, emb, meta in zip(batch_chunks, batch_embs, batch_meta):
            vectors.append({
                "id": str(uuid.uuid4()),
                "values": emb,
                "metadata": {
                    "text": chunk[:300] + "..." if len(chunk) > 300 else chunk,  # ← truncate to reduce size
                    "doc_name": meta["doc_name"],
                    "chunk_id": meta["chunk_id"],
                    "source": meta["source"]
                }
            })
        
        try:
            index.upsert(vectors=vectors, namespace="adobe-leadership")
            print(f"  Batch {start//batch_size + 1} done ({len(vectors)} vectors)")
        except Exception as e:
            print(f"Batch failed: {str(e)}")
            raise
        
        time.sleep(0.3)  # polite delay
    
    print("✅ Pinecone upsert finished")