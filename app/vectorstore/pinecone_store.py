# app/vectorstore/pinecone_store.py
import uuid
import time
from typing import List, Dict, Any
from pinecone import Pinecone, ServerlessSpec
from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    EMBEDDING_DIM
)

pc = Pinecone(api_key=PINECONE_API_KEY)

NAMESPACE = "adobe-leadership"


def get_or_create_index():
    """Idempotent: create index only if it doesn't exist"""
    if not pc.has_index(PINECONE_INDEX_NAME):
        print(f"Creating Pinecone index '{PINECONE_INDEX_NAME}' (dim={EMBEDDING_DIM}) ...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        # Wait a bit for serverless index to become ready
        time.sleep(5)
        print(f"→ Index '{PINECONE_INDEX_NAME}' created")
    else:
        print(f"→ Using existing index '{PINECONE_INDEX_NAME}'")

    return pc.Index(PINECONE_INDEX_NAME)


def store_in_pinecone(
    chunks: List[str],
    embeddings: List[List[float]],
    metadata: List[Dict[str, Any]],
    batch_size: int = 50
):
    """Upsert vectors + full text + metadata"""
    if len(chunks) != len(embeddings) or len(chunks) != len(metadata):
        raise ValueError("chunks, embeddings and metadata must have same length")

    index = get_or_create_index()

    total = len(chunks)
    print(f"Upserting {total} vectors into namespace '{NAMESPACE}' (batch={batch_size})")

    for i in range(0, total, batch_size):
        batch_end = min(i + batch_size, total)
        batch_chunks = chunks[i:batch_end]
        batch_embs = embeddings[i:batch_end]
        batch_meta = metadata[i:batch_end]

        vectors = []
        for chunk, emb, meta in zip(batch_chunks, batch_embs, batch_meta):
            vec_id = str(uuid.uuid4())
            vectors.append({
                "id": vec_id,
                "values": emb,
                "metadata": {
                    "text": chunk,                     # ← FULL text, not truncated
                    "doc_name": meta["doc_name"],
                    "chunk_id": meta["chunk_id"],
                    "source": meta.get("source", ""),
                }
            })

        try:
            index.upsert(vectors=vectors, namespace=NAMESPACE)
            print(f"  → Batch {i//batch_size + 1}/{ (total-1)//batch_size + 1 } upserted ({len(vectors)} vectors)")
        except Exception as e:
            print(f"Upsert batch failed: {str(e)}")
            raise

        time.sleep(0.2)  # gentle backoff

    print(f"✅ Successfully upserted {total} vectors")


def query_pinecone(
    query_embedding: List[float],
    top_k: int = 5,
    min_score: float = 0.45,          # ← tunable filter
    namespace: str = NAMESPACE
) -> List[tuple[str, dict]]:
    """
    Query Pinecone → returns list of (full_text, metadata) tuples
    Format expected by your retrieve.py and generate_answer
    """
    index = get_or_create_index()

    try:
        response = index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            include_values=False,
            filter=None,                    # add metadata filter here if needed later
        )

        results = []
        for match in response.matches:
            if match.score < min_score:
                continue

            meta = match.metadata or {}
            text = meta.get("text", "")
            if not text:
                continue  # skip broken records

            clean_meta = {
                "doc_name": meta.get("doc_name", "Unknown"),
                "chunk_id": meta.get("chunk_id", 0),
                "source": meta.get("source", ""),
                "score": round(match.score, 4),
            }

            results.append((text, clean_meta))

        print(f"[Pinecone query] Found {len(results)} matches (top_k={top_k}, min_score>{min_score})")
        return results

    except Exception as e:
        print(f"Pinecone query failed: {str(e)}")
        return []