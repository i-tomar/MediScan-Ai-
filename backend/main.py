print("MAIN FILE LOADED")

import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from backend.predict import predict_image
from backend.chatbot import generate_explanation

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MediScan AI API",
    description="Chest X-ray analysis using deep learning",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    label: str
    confidence: float

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def home():
    return {"message": "MediScan AI API is running", "version": "2.0.0"}


@app.post("/predict")
async def predict(file: UploadFile):
    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Upload a JPEG or PNG image.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open image. File may be corrupted.")

    try:
        result = predict_image(image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    # result always contains label + confidence; message only present for INVALID
    response = {"label": result["label"], "confidence": result["confidence"]}
    if "message" in result:
        response["message"] = result["message"]
    return response


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        explanation = generate_explanation(req.label, req.confidence)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explanation generation failed: {exc}")

    return {"explanation": explanation}