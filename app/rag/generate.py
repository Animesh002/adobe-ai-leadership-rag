from openai import OpenAI
from config.settings import MODEL_NAME, OPENAI_API_KEY
from collections import defaultdict

client = OpenAI(api_key=OPENAI_API_KEY)

def generate_answer(question, retrieved_chunks):
    if not retrieved_chunks:
        return "**No documents uploaded yet.** Please upload company documents first."

    # Group by document
    chunks_by_doc = defaultdict(list)
    for chunk_text, meta in retrieved_chunks:
        doc_name = meta.get("doc_name", "Unknown")
        chunks_by_doc[doc_name].append((chunk_text, meta))

    selected_doc = max(chunks_by_doc.items(), key=lambda x: len(x[1]))[0]
    selected_chunks = chunks_by_doc[selected_doc]

    context = "\n\n".join([f"[{meta['doc_name']} - chunk {meta['chunk_id']}]\n{c.strip()[:500]}..." 
                          for c, meta in selected_chunks])

    system_prompt = """You are Adobe's **AI Leadership Insight & Decision Agent**.

You have two modes:

**Mode 1: Document-Grounded Mode** (Default for factual questions)
- Answer ONLY using the provided context from internal documents.
- Use only ONE dominant document unless the question clearly asks for comparison.
- Always start with: **Based on document: [name]**

**Mode 2: Autonomous Strategic Mode** (For open-ended / strategic / forward-looking questions)
- You may use your own knowledge and higher-order reasoning.
- Provide thoughtful analysis, recommendations, risks, and strategic insights.
- Combine document insights with broader business understanding.
- Act as an autonomous decision-making assistant.

Detect the intent of the question and choose the appropriate mode automatically.
Be professional, concise, and actionable."""

    user_prompt = f"""Available Context (from uploaded company documents):
{context}

User Question: {question}

Analyze the question:
- If it asks for specific facts, status, performance, risks, or numbers → use **Mode 1**.
- If it is strategic, open-ended, "what should we do", "future outlook", "decision recommendation" → use **Mode 2**.

Respond accordingly and clearly label the mode you used at the end."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        max_tokens=1000
    )

    answer = response.choices[0].message.content.strip()

    # Safety enforcement
    if not answer.startswith("**Based on document:") and "Mode 1" in answer:
        answer = f"**Based on document: {selected_doc}**\n\n" + answer

    answer += f"\n\n---\n*Mode used: {'Document-Grounded' if 'Mode 1' in answer else 'Autonomous Strategic'}*"

    return answer