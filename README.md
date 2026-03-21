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
  - **Autonomous Strategic Mode (LLM-driven reasoning over retrieved context)**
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

## 🧠 Problem Understanding

The goal is to build an AI system that helps leadership extract insights and make decisions from unstructured data.

Key challenges:

- Converting unstructured documents into usable knowledge
- Ensuring factual accuracy while answering queries
- Supporting both direct Q&A and higher-level strategic reasoning

---

## ⚙️ Assumptions

- Documents are mostly clean and text-heavy
- Queries are business-focused and high-level
- Batch ingestion is sufficient (no real-time requirement)
- Embeddings effectively capture semantic similarity
- Users prefer concise, structured answers

---

## 🏗️ System Architecture

Documents → Chunking → Embeddings → Vector DB  
Query → Embedding → Retrieval → LLM → Response

### Components:

- Ingestion Layer (Parsing + Chunking)
- Embedding Layer
- Vector Store (Pinecone / FAISS)
- Retrieval Layer (Top-K search)
- Generation Layer (LLM)

---

## 🧠 Design Decisions

### RAG over Fine-Tuning

- Keeps knowledge dynamic
- Reduces cost
- Improves explainability

### Pinecone + FAISS

- Pinecone for scalability
- FAISS for offline fallback

### Chunking Strategy

- Fixed size with overlap
- Improves retrieval accuracy

### Dual Mode System

- Grounded → factual answers
- Autonomous → strategic insights

---

## ⚖️ Trade-offs

| Decision     | Trade-off                   |
| ------------ | --------------------------- |
| Small chunks | Better precision, more cost |
| Large chunks | More context, less accuracy |
| Pinecone     | Scalable, needs API         |
| FAISS        | Local, limited scaling      |

---

## ⚠️ Limitations

- Limited multi-document reasoning
- No advanced evaluation metrics
- Possible hallucinations in autonomous mode

---

## 🚀 Future Improvements

- Multi-hop reasoning
- Evaluation metrics (faithfulness, accuracy)
- Real-time ingestion
- Agent workflows
- Domain-specific fine-tuning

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
