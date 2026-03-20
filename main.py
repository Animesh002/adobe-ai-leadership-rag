from app.rag.ingest import ingest
from app.rag.retrieve import retrieve
from app.rag.generate import generate_answer

if __name__ == "__main__":
    print("🚀 Adobe Leadership Agent CLI Demo")
    ingest()   # Will ask you to upload first — as expected

    q = input("\nEnter leadership question: ")
    chunks = retrieve(q)
    answer = generate_answer(q, chunks)
    print("\n" + "="*80)
    print(answer)
    print("="*80)