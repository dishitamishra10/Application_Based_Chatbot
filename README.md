# 🤖 Application Chatbot (LangChain + FastAPI)

This project is a **RAG-based (Retrieval-Augmented Generation) Application Chatbot** built using LangChain, FastAPI, and FAISS.

The chatbot acts as a **customer support assistant**, answering user queries based on application documentation.

---

## 📂 Folder Structure

```bash
├── faiss/                 # Stored FAISS vector index
├── utils/                 # Core logic (chain + vector store)
│   ├── chain.py           # Builds LangChain RAG pipeline
│   ├── vector_store.py    # FAISS creation/loading
│
├── main.py                # FastAPI backend server
├── build_index.py         # Script to create vector DB from PDF
├── index.html             # Frontend chatbot UI
├── requirements.txt       # Dependencies
├── .env                   # API keys (not to be shared)
├── CHATBOT DOCUMENTATION.pdf   # Source knowledge base
```

---

## 🎯 Purpose

- Build a **real-world AI chatbot**
- Understand **RAG (Retrieval-Augmented Generation)**
- Integrate **LangChain + FastAPI + Frontend UI**
- Simulate a **customer support assistant**

---

## 🧠 Core Concepts Used

- LangChain Chains  
- FAISS Vector Database  
- Embeddings (HuggingFace)  
- Retrieval-based QA (RAG)  
- FastAPI Backend  
- Session-based Chat Memory  

---

## ⚙️ How It Works

### Step-by-step flow:

1. Load PDF documentation  
2. Convert text → embeddings  
3. Store embeddings in FAISS  
4. User asks a question  
5. Relevant chunks are retrieved  
6. LLM generates answer using context  

📌 Vector DB creation:
- Done using `build_index.py` :contentReference[oaicite:0]{index=0}

📌 Chat pipeline:
- Built using LangChain chain in `utils/chain.py` :contentReference[oaicite:1]{index=1}

📌 Backend API:
- Implemented using FastAPI in `main.py` :contentReference[oaicite:2]{index=2}

---

## ▶️ How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

### 2️⃣ Create Vector Store
```bash
python build_index.py
```

---

### 3️⃣ Start Backend Server
```bash
uvicorn main:app --reload
```

---

### 4️⃣ Run Frontend
Open `index.html` in browser  
(or use Live Server in VS Code)

---

## 💬 Features

- Chat with application knowledge  
- Session-based conversation memory  
- Smart exit detection (e.g., "thanks", "ok")  
- Context-aware answers  
- Clean UI chatbot interface  

---

## 🧩 Architecture

```
User → Frontend (HTML/JS)
     → FastAPI Backend
     → LangChain RAG Pipeline
     → FAISS Vector Store
     → HuggingFace LLM
     → Response
```

---

## ⚠️ Important Notes

- Do NOT upload `.env` file  
- FAISS index must be built before running  
- Requires internet for HuggingFace model API  
- Large PDFs may take time to process  

---

## 🚀 Future Improvements

- Add Streamlit / React UI  
- Deploy on cloud (Render / AWS)  
- Add multi-document support  
- Improve chat memory with database  
- Add authentication  

---

## 👤 Author

**Dishita Mishra**  
CSE Student | AI & ML Enthusiast 🚀  

---

## ⭐ Final Note

This project demonstrates a **complete end-to-end RAG chatbot system**, combining backend, frontend, and LLM pipelines.

It is ideal for understanding how real-world AI assistants are built.
