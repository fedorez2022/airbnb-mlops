import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pkl")
state = {}


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bedrooms: float | None = None
    beds: float | None = None
    neighbourhood_cleansed: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:  # модель загружается один раз при старте
        state["model"] = pickle.load(f)
    yield


app = FastAPI(title="Airbnb London price", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Listing):
    X = pd.DataFrame([item.model_dump()])
    price = float(state["model"].predict(X)[0])
    return {"price": round(price, 2)}
