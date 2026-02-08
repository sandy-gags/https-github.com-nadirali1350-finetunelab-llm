"""
FineTuneLab — FastAPI server
Run with: python app.py
"""

import json
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from fine_tuner import validate_dataset, simulate_training, save_run, get_runs
from evaluator import compare_models

app = FastAPI(title="FineTuneLab")
app.mount("/static", StaticFiles(directory="static"), name="static")

# load sample data
with open("sample_data.json", "r") as f:
    _dataset = json.load(f)


class TrainInput(BaseModel):
    epochs: int = 3
    learning_rate: float = 2e-4
    lora_rank: int = 8
    lora_alpha: int = 16
    batch_size: int = 4


class EvalInput(BaseModel):
    question: str


@app.get("/")
async def home():
    return FileResponse("static/index.html")


@app.get("/api/dataset")
async def dataset():
    validation = validate_dataset(_dataset)
    return validation


@app.post("/api/train")
async def train(body: TrainInput):
    if not _dataset:
        raise HTTPException(400, "No dataset loaded")
    run = simulate_training(_dataset, body.model_dump())
    save_run(run)
    return run


@app.post("/api/evaluate")
async def evaluate(body: EvalInput):
    if not body.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    result = compare_models(body.question.strip())
    if "error" in result:
        raise HTTPException(500, result["error"])
    return result


@app.get("/api/runs")
async def runs():
    return {"runs": get_runs()}


if __name__ == "__main__":
    print("\n🧪 Starting FineTuneLab...")
    print("   Open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
