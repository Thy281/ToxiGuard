from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from toxiguard.inference.predict import load_model, predict_comments

class PredictionRequest(BaseModel):
    comentarios: list[str] = Field(min_length=1, max_length=100)

@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield

app = FastAPI(title="ToxiGuard", lifespan=lifespan)

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        probabilities = predict_comments(app.state.model, request.comentarios)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"resultados": probabilities}
