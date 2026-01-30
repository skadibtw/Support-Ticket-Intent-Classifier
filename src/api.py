from infer import TicketRouter
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


app = FastAPI(
    title="Ticket Intent Classifier",
    description="Automatic ticket routing",
    version="1.0.0"
)

# Initialize router
router = TicketRouter(artifacts_dir="artifacts")


class PredictRequest(BaseModel):
    text: str = Field(..., description="Ticket text to classify")
    top_k: Optional[int] = Field(
        3, ge=1, le=10, description="Number of top predictions")


class PredictResponse(BaseModel):
    category: str
    confidence: float
    needs_human_review: bool
    top_k: list
    threshold: float


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Predict ticket category.

    Returns category, confidence, and whether human review is needed.
    """
    try:
        result = router.predict(request.text, top_k=request.top_k)
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
