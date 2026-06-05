from fastapi import FastAPI
from pydantic import BaseModel

import joblib

from utils import clean_text

app = FastAPI()

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")


class Tweet(BaseModel):
    text: str


@app.get("/")
def home():

    return {
        "message": "Sentiment API Running"
    }


@app.post("/predict")
def predict(tweet: Tweet):

    cleaned = clean_text(tweet.text)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    probability = max(
        model.predict_proba(vector)[0])
    return {
        "tweet": tweet.text,
        "sentiment": prediction,
        "confidence": round(
            float(probability),
            3
        )
    }