# 🎉 Festiva Planner AI

Festiva Planner AI is an intelligent event planning assistant powered by Machine Learning and Generative AI (Gemini). It takes your event requirements (type, city, budget, and preferences) and automatically generates a comprehensive event timeline, a task checklist, vendor category suggestions, and a predictive budget breakdown.

## ✨ Features

- **Predictive Budget Optimization (ML)**: Uses a trained Scikit-Learn `RandomForestRegressor` model to predict the ideal budget split (Venue, Catering, Decor, etc.) based on synthetic real-world data.
- **RAG Knowledge Base**: Utilizes HuggingFace Embeddings (`all-MiniLM-L6-v2`) and FAISS vector database to retrieve event-planning best practices.
- **LangChain AI Orchestration**: Employs Google's Gemini (`gemini-2.5-flash`) via LangChain to synthesize the ML budget, RAG guidelines, and user preferences into a tailored markdown plan.
- **Modern Glassmorphism UI**: A beautiful, dynamic HTML/CSS frontend served by a robust FastAPI backend.

## 🚀 Tech Stack

- **Backend**: FastAPI, Uvicorn, Python
- **Machine Learning**: Pandas, Scikit-Learn, NumPy
- **Generative AI & RAG**: LangChain, Google Generative AI (Gemini), HuggingFace, FAISS
- **Frontend**: HTML5, Vanilla CSS, Vanilla JavaScript

## 📦 Project Structure

```
.
├── agents/
│   └── orchestrator.py         # LangChain Agent logic integrating Gemini and RAG
├── app/
│   └── main.py                 # FastAPI backend entry point
├── data/
│   ├── generate_data.py        # Script to create synthetic event data
│   └── raw/                    # Contains generated events.csv
├── models/
│   ├── train_budget_model.py   # Script to train Scikit-Learn ML model
│   └── budget_model.pkl        # Saved Random Forest Regressor
├── rag/
│   ├── build_rag.py            # Script to build FAISS index from knowledge base
│   ├── knowledge.txt           # Raw event planning guidelines
│   └── faiss_index/            # Saved FAISS vector store
├── static/
│   ├── index.html              # Frontend UI
│   └── styles.css              # Glassmorphism styling
├── .env                        # Environment variables (API Keys)
└── requirements.txt            # Python dependencies
```

## 🛠️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/festiva-planner-ai.git
cd festiva-planner-ai
```

### 2. Install dependencies
Ensure you have Python 3.9+ installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Set up Environment Variables
Create a `.env` file in the root directory (if not present) and add your Google Gemini API Key:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 4. Run the Application
Start the FastAPI server via Uvicorn:
```bash
python -m uvicorn app.main:app
```
Then, open your browser and navigate to: **http://localhost:8080** (or whichever port it started on, usually 8000).

## 🧠 (Optional) Retrain Models
If you want to modify the data or knowledge base:
- Re-generate data: `python data/generate_data.py`
- Re-train ML model: `python models/train_budget_model.py`
- Re-build RAG index: `python rag/build_rag.py`
