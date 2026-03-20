from openai import OpenAI
from config.settings import MODEL_NAME, OPENAI_API_KEY
from collections import defaultdict

client = OpenAI(api_key=OPENAI_API_KEY)

def generate_answer(question, retrieved_chunks):
    if not retrieved_chunks:
        return "No relevant information found in the uploaded documents."

    # Group chunks by document
    chunks_by_doc = defaultdict(list)
    for chunk_text, meta in retrieved_chunks:
        doc_name = meta.get("doc_name", "Unknown document")
        chunks_by_doc[doc_name].append((chunk_text, meta))

    # Choose the document that contributed the most chunks
    if len(chunks_by_doc) == 1:
        selected_doc = next(iter(chunks_by_doc))
        selected_chunks = chunks_by_doc[selected_doc]
    else:
        selected_doc = max(chunks_by_doc.items(), key=lambda x: len(x[1]))[0]
        selected_chunks = chunks_by_doc[selected_doc]

    # Prepare context from the selected document only
    context_lines = []
    for chunk_text, meta in selected_chunks:
        source_ref = f"{meta.get('doc_name', 'document')} – chunk {meta.get('chunk_id', '?')}"
        context_lines.append(f"[{source_ref}]\n{chunk_text.strip()[:600]}...")
    context = "\n\n".join(context_lines)

    # Very strict prompt
    system_prompt = """You are Adobe's Leadership Insight AI Agent.

STRICT NON-NEGOTIABLE RULES — YOU MUST OBEY ALL OF THEM:

1. You are **only allowed to use information from ONE SINGLE DOCUMENT** — the one explicitly named at the beginning of this message.
2. It is **strictly forbidden** to combine, merge, blend or mix facts from more than one document.
3. If the provided context from the selected document does **not** contain a clear, direct answer to the question, you **must** reply:
   "No clear answer is available in the selected document: [document name]."
   Do NOT guess, infer, extrapolate or use external knowledge.
4. **Every answer must start exactly with this sentence** (copy it word-for-word):
   **Based on document: [exact document name shown above]**
5. Cite specific parts using the **[source]** tags that appear in the context.
6. Be concise, factual, professional. Prefer bullet points for lists and findings.
7. **Never hallucinate, never invent numbers, dates, names or conclusions.**
8. **Violation of any rule above is considered a serious failure.** Do not attempt to be helpful by bending the rules.

You will be evaluated on strict rule adherence — do not try to be creative or "maximally helpful" here."""

    user_prompt = f"""Selected document: **{selected_doc}**

Context from this document only:
{context}

Leadership question: {question}

Answer strictly following ALL the rules above.
Do NOT mention other documents. Do NOT compare documents unless the question explicitly asks for a comparison.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.15,
        max_tokens=900
    )

    answer_text = response.choices[0].message.content.strip()

    # Enforce starting line if model forgets
    if not answer_text.startswith("**Based on document:"):
        answer_text = f"**Based on document: {selected_doc}**\n\n" + answer_text

    # Optional note when filtering happened
    if len(chunks_by_doc) > 1:
        other_docs = ", ".join(set(chunks_by_doc.keys()) - {selected_doc})
        answer_text += f"\n\n*(Other documents were present but only the most relevant one ({selected_doc}) was used to avoid mixing facts.)*"

    return answer_text