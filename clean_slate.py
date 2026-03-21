# clean_slate.py
# Deletes ALL data from FAISS local index + Pinecone index + data/raw folder
# Run this standalone with: python clean_slate.py

import os
import shutil
import sys
from pathlib import Path

# ── Your project paths (adjust if needed)
DATA_RAW_FOLDER = Path("data/raw")
FAISS_INDEX_FOLDER = Path("vector_db/faiss_index")

# ── Pinecone (will be deleted only if you set the variables)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")          # ← must exist in env
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "adobe-leadership-agent")

def delete_local_faiss():
    if FAISS_INDEX_FOLDER.exists():
        print(f"Removing FAISS index folder: {FAISS_INDEX_FOLDER}")
        shutil.rmtree(FAISS_INDEX_FOLDER, ignore_errors=True)
    else:
        print("No FAISS index folder found → nothing to delete locally")

def delete_pinecone_index():
    if not PINECONE_API_KEY:
        print("PINECONE_API_KEY not found in environment → skipping Pinecone delete")
        return

    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=PINECONE_API_KEY)
        
        existing = pc.list_indexes().names()
        if PINECONE_INDEX_NAME in existing:
            print(f"Deleting Pinecone index: {PINECONE_INDEX_NAME}")
            pc.delete_index(PINECONE_INDEX_NAME)
            print("Pinecone index deleted successfully")
        else:
            print(f"Pinecone index '{PINECONE_INDEX_NAME}' does not exist → nothing to delete")
            
    except Exception as e:
        print(f"Failed to delete Pinecone index: {e}")
        print("Make sure pinecone-client is installed and API key is correct")

def clear_raw_folder():
    if DATA_RAW_FOLDER.exists():
        print(f"Clearing raw data folder: {DATA_RAW_FOLDER}")
        for item in DATA_RAW_FOLDER.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
        print("Raw folder cleared")
    else:
        print("No data/raw folder found → nothing to clear")

def main():
    print("=== Starting clean slate operation ===\n")
    
    clear_raw_folder()
    delete_local_faiss()
    delete_pinecone_index()
    
    print("\n=== Clean slate completed ===\n")
    print("Next time you run the app and process documents → it will start completely fresh.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ["--yes", "-y"]:
        main()
    else:
        print("This script will DELETE:")
        print("  • All files in data/raw/")
        print("  • Local FAISS index (vector_db/faiss_index/)")
        print("  • Pinecone index (if API key is set and index exists)")
        print()
        answer = input("Are you sure you want to continue? [y/N]: ").strip().lower()
        if answer in ["y", "yes"]:
            main()
        else:
            print("Aborted.")