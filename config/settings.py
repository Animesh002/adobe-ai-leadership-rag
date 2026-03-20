import os
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 5
EMBEDDING_DIM = 1536

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "adobe-leadership-agent")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
USE_PINECONE = os.getenv("USE_PINECONE", "true").lower() == "true"

# FAISS storage paths
FAISS_INDEX_PATH = "vector_db/faiss_index/index.faiss"
FAISS_META_PATH  = "vector_db/faiss_index/meta.pkl"