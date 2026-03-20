import streamlit as st
import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from app.rag.ingest import ingest
from app.rag.retrieve import retrieve
from app.rag.generate import generate_answer
import pandas as pd

st.set_page_config(page_title="Adobe AI Leadership Agent • Round 1", layout="wide")
st.title("📊 Adobe AI Leadership Insight Agent")
st.caption("Strict single-document answers • Dominant document filtering • Clear sourcing")

os.makedirs("data/raw", exist_ok=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📁 1. Upload Company Documents")
    uploaded_files = st.file_uploader("PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    
    if st.button("💾 Save & Process Documents", type="primary"):
        if uploaded_files:
            for file in uploaded_files:
                safe_name = file.name.replace(" ", "_").replace("/", "_")
                with open(f"data/raw/{safe_name}", "wb") as f:
                    f.write(file.getbuffer())
            with st.spinner("Ingesting → Embedding → Indexing..."):
                try:
                    ingest()
                    st.success("Documents processed successfully.")
                except Exception as e:
                    st.error(f"Processing failed: {str(e)}")
        else:
            st.warning("Please upload at least one file.")

with col2:
    st.subheader("💬 2. Ask Leadership Question")
    question = st.text_input("Example: What is our current revenue trend?")
    
    if st.button("🔍 Get Insights", type="primary"):
        if question:
            with st.spinner("Retrieving → Selecting dominant document → Generating..."):
                chunks = retrieve(question)
                if not chunks:
                    st.warning("No relevant content found in any document.")
                else:
                    answer = generate_answer(question, chunks)
                    st.markdown("---")
                    st.markdown(answer)
                    
                    # Optional: show quick chart example when revenue-like question
                    if any(word in question.lower() for word in ["revenue", "growth", "sales", "trend"]):
                        df = pd.DataFrame({
                            "Quarter": ["Q1", "Q2", "Q3", "Q4"],
                            "Value ($M)": [1850, 2120, 2480, 2710]
                        })
                        st.caption("Example quarterly trend visualization (illustrative)")
                        st.line_chart(df.set_index("Quarter"))
        else:
            st.warning("Please enter a question")

st.caption("Made for Adobe Round 1 • Single-document discipline enforced • Dominant document selected automatically")