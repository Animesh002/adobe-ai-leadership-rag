# 🚀 Adobe AI Leadership Insight & Decision Agent

A powerful **Retrieval-Augmented Generation (RAG)** application that enables leadership teams to extract insights, answer strategic questions, and make data-driven decisions using internal documents.

Built using **Streamlit + OpenAI + Pinecone/FAISS**, this system combines document intelligence with autonomous reasoning.

---

## 🔍 Overview

This application allows users to upload internal business documents and query them intelligently. It supports both:

- **Factual Q&A (Document-Grounded Mode)**
- **Strategic Decision Support (Autonomous Mode)**

The system automatically decides how to respond based on the query type.

---

## ✨ Key Features

- 📂 Upload multiple documents (PDF, DOCX, TXT)
- 🧠 Intelligent dual-mode responses:
  - **Document-Grounded Mode** → strictly based on uploaded data
  - **Autonomous Strategic Mode** → combines data + business reasoning
- ⚡ Incremental ingestion (process only new files)
- 🔄 Auto file organization (`data/processed/`)
- 📊 Auto-generated charts for:
  - Revenue trends
  - Department performance
  - Risk analysis
- ☁️ Vector database support:
  - **Pinecone (recommended)**
  - **FAISS (offline fallback)**

---

## 🛠 Tech Stack

- **Frontend**: Streamlit
- **LLM & Embeddings**: OpenAI
- **Vector DB**: Pinecone / FAISS
- **Backend Logic**: Python

## ⚙️ Prerequisites

- Python **3.10+**
- OpenAI API Key
- Pinecone API Key (optional but recommended)
- Git

---

## 🚀 Quick Start

### 1️⃣ Clone Repository

```bash
git clone https://github.com/yourusername/adobe-leadership-agent.git
cd adobe-leadership-agent
```

---

### 2️⃣ Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Configure Environment Variables

a sample .env is already provided in the codebase, configure it with your credentials for testing

```env
# OpenAI
OPENAI_API_KEY=your_openai_api_key

# Pinecone
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=adobe-leadership-agent

# Models
MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Vector DB Choice (if false then by deault FAISS will be used)
USE_PINECONE=true
```

⚠️ **Important:** Add `.env` to `.gitignore`

---

### 5️⃣ Run the Application

```bash
streamlit run ui/streamlit_app.py
```

Open in browser:
http://localhost:8501

---

## 🧪 How to Use

### 📤 Upload Documents

- Drag & drop files in the left panel
- Supported formats: **PDF, DOCX, TXT**

---

### ⚙️ Process Documents

Click:
💾 Process All Uploaded Documents

✔ System performs:

- Chunking
- Embedding generation
- Vector storage
- File organization

---

### 💬 Ask Questions

Try queries like:

- What is our revenue trend over the last few years?
- Summarize Q4 performance
- What risks are mentioned in recent reports?
- What should be our go-to-market strategy?
- How is the engineering team performing?

---

## 🧠 Response Modes

| Mode                     | Description                                     |
| ------------------------ | ----------------------------------------------- |
| **Document-Grounded**    | Answers strictly from uploaded content          |
| **Autonomous Strategic** | Combines documents + general business reasoning |

---

## 📌 Notes

- Pinecone is recommended for scalability
- FAISS is useful for offline/local testing
- Ensure API keys are valid before running

---

## 📄 License

This project is for educational and internal use.
