import streamlit as st
import os
import pandas as pd
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from app.rag.ingest import ingest
from app.rag.retrieve import retrieve
from app.rag.generate import generate_answer

st.set_page_config(page_title="Adobe AI Leadership Agent • Round 1", layout="wide")
st.title("📊 Adobe AI Leadership Insight & Decision Agent")
st.caption("✅ Supports Single File + Multiple Files (PDF / DOCX / TXT) | Document-Grounded + Autonomous Strategic Mode")

os.makedirs("data/raw", exist_ok=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📁 Upload Company Documents")
    st.info("You can upload **one file** or **multiple files** (Annual reports, Quarterly reports, Strategy notes, etc.)")
    
    uploaded_files = st.file_uploader(
        "Select PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("💾 Process All Uploaded Documents", type="primary"):
        if uploaded_files:
            for file in uploaded_files:
                safe_name = file.name.replace(" ", "_")
                with open(f"data/raw/{safe_name}", "wb") as f:
                    f.write(file.getbuffer())
            with st.spinner("Embedding + Indexing documents..."):
                ingest()
            st.success(f"✅ Processed {len(uploaded_files)} document(s) successfully!")
        else:
            st.warning("Upload at least one file")

with col2:
    st.subheader("💬 Ask Any Leadership Question")
    question = st.text_input("Example: What is our revenue trend? | What should be our go-to-market strategy next year?")
    
    if st.button("🔍 Get Insights", type="primary"):
        if question:
            with st.spinner("Retrieving → Analyzing intent → Generating response..."):
                chunks = retrieve(question)
                answer = generate_answer(question, chunks)
            
            st.markdown("---")
            st.markdown(answer)

            # ────────────────────────────────────────────────
            # Visuals — restored exactly as before
            # Simple illustrative charts/tables when relevant keywords are detected
            lower_q = question.lower()
            
            if any(word in lower_q for word in ["revenue", "growth", "sales", "trend", "performance"]):
                st.caption("Illustrative quarterly revenue trend (based on typical patterns)")
                df = pd.DataFrame({
                    "Quarter": ["Q1", "Q2", "Q3", "Q4"],
                    "Revenue ($M)": [1850, 2120, 2480, 2710]
                })
                st.line_chart(df.set_index("Quarter"))

            if any(word in lower_q for word in ["department", "underperforming", "cost", "expense", "budget"]):
                st.caption("Illustrative department performance comparison")
                df_cost = pd.DataFrame({
                    "Department": ["Marketing", "Engineering", "Sales", "R&D"],
                    "Performance Score": [85, 62, 78, 91],
                    "YoY Change (%)": [12, -8, 5, 18]
                })
                st.bar_chart(df_cost.set_index("Department")["Performance Score"])

            if any(word in lower_q for word in ["risk", "challenge", "threat", "supply chain", "delay"]):
                st.caption("Common risk categories (illustrative)")
                risks = pd.DataFrame({
                    "Risk Category": ["Supply Chain", "Talent Shortage", "Competition", "Regulation"],
                    "Likelihood": ["High", "Medium", "Medium", "Low"],
                    "Impact": ["High", "High", "Medium", "High"]
                })
                st.table(risks)

        else:
            st.warning("Please enter a question")

