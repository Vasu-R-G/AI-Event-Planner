from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import os
import joblib
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# We will import the orchestrator lazily or here
from agents.orchestrator import run_event_planner

app = FastAPI(title="Festiva Planner AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class EventRequest(BaseModel):
    event_type: str
    city: str
    budget: float
    preferences: str

# Load the budget model on startup
budget_model = None
try:
    budget_model = joblib.load('models/budget_model.pkl')
except Exception as e:
    print(f"Warning: Budget model not found. Run train_budget_model.py first. Error: {e}")

@app.post("/api/plan")
async def create_plan(request: EventRequest):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY environment variable is not set. Please add it to the .env file.")
        
    try:
        # 1. Get Budget Prediction
        if budget_model:
            input_df = pd.DataFrame([{
                'event_type': request.event_type,
                'city': request.city,
                'total_budget': request.budget
            }])
            predictions = budget_model.predict(input_df)[0]
            budget_breakdown = {
                "Venue": float(predictions[0]),
                "Catering": float(predictions[1]),
                "Decor": float(predictions[2]),
                "Photography": float(predictions[3]),
                "Miscellaneous": float(predictions[4])
            }
        else:
            budget_breakdown = {"Error": "Model not loaded"}

        # 2. Run the LangChain Orchestrator
        # The orchestrator will use the RAG system and generate the timeline and checklist
        plan_result = run_event_planner(
            event_type=request.event_type,
            city=request.city,
            budget=request.budget,
            preferences=request.preferences,
            budget_breakdown=budget_breakdown
        )
        
        return {
            "status": "success",
            "plan": plan_result,
            "budget_breakdown": budget_breakdown
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files and frontend
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
