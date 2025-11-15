

# RAG based Q&A system

This project is a simple command-line Question & Answer system.
It uses a short speech by Dr. B. R. Ambedkar.
When you ask a question, the system finds the most relevant part of the speech and gives an answer.

The tool uses:

* **LangChain**
* **ChromaDB** (local vector database)
* **HuggingFace embeddings** (MiniLM model)
* **Ollama** with **Mistral 7B** (local LLM)

Everything runs **offline** and **free**.

---

## 🚀 Features (Simple)

* Reads the speech text
* Splits it into small chunks
* Converts chunks into embeddings
* Stores them in ChromaDB
* Answers questions using a RAG pipeline
* Works fully offline

---

## 📌 Requirements

* Python 3.8+
* Ollama installed
* Mistral model pulled (`mistral`)
* Packages from `requirements.txt`

---

## 🔧 Setup Instructions

### **1. Install Ollama**

```bash
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull mistral
```

### **2. Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### **3. Install dependencies**

```bash
pip install -r requirements.txt
```

### **4. Add the speech file**

Create a file named **speech.txt**
Paste the text inside it.

---

## ▶️ Run the Program

```bash
python main.py
```

Then type any question about the speech.
Type **exit** to quit the program.

---

## 📁 Project Structure

```
Q&A RAG/
│── main.py
│── requirements.txt
│── speech.txt
│── README.md
```

---

## ✔️ Notes

* No API keys needed
* Everything runs locally

---
