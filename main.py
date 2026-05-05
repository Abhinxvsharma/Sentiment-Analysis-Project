from fastapi import FastAPI
from pydantic import BaseModel

import numpy as np
import pickle
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # TensorFlow warnings band karo

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================================
# Configuration — same jo notebook mein tha
# ============================================================
VOCAB_SIZE = 10000
MAX_LEN    = 200

# ============================================================
# Model Load — best model (GRU)
# ============================================================
print("Loading GRU model...")
model = tf.keras.models.load_model("best_model_GRU.keras")
print("✅ Model loaded!")

# ============================================================
# IMDB Word Index Load — text ko numbers mein convert karne ke liye
# ============================================================
print("Loading IMDB word index...")
word_index = imdb.get_word_index()
# +3 kyunki special tokens hain: PAD=0, START=1, UNK=2, UNUSED=3
word_index = {word: (idx + 3) for word, idx in word_index.items()}
word_index["<PAD>"]    = 0
word_index["<START>"]  = 1
word_index["<UNK>"]    = 2
word_index["<UNUSED>"] = 3
print("✅ Word index loaded!")

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="Sentiment Analysis API 🎬",
    description="IMDB Movie Review — Positive ya Negative predict karta hai",
    version="1.0"
)


# ============================================================
# Request Schema — user se kya milega
# ============================================================
class ReviewRequest(BaseModel):
    review: str          # raw movie review text
    model_name: str = "GRU"   # future mein multiple models ke liye


# ============================================================
# Helper Function — text → numbers → padded array
# ============================================================
def preprocess_text(text: str) -> np.ndarray:
    """
    Raw text ko model ke liye ready karta hai:
    1. Words mein split karo
    2. Har word ko uska number (index) do
    3. Pad karo 200 length tak
    """
    words = text.lower().split()

    # Har word ka number nikalo, agar word nahi mila to UNK (2)
    sequence = [word_index.get(word, 2) for word in words]

    # Sirf top VOCAB_SIZE words rakhte hain
    sequence = [idx if idx < VOCAB_SIZE else 2 for idx in sequence]

    # Pad karo — 200 length banana zaroori hai model ke liye
    padded = pad_sequences([sequence], maxlen=MAX_LEN, padding='post', truncating='post')

    return padded


# ============================================================
# Endpoints
# ============================================================

@app.get("/")
def home():
    return {
        "message": "🎬 Sentiment Analysis API chal rahi hai!",
        "usage": "POST /predict mein review bhejo"
    }


@app.post("/predict")
def predict(data: ReviewRequest):
    # Step 1: Text preprocess karo
    processed = preprocess_text(data.review)

    # Step 2: Model se predict karo
    score = float(model.predict(processed, verbose=0)[0][0])

    # Step 3: Score ke basis pe decision
    if score >= 0.5:
        sentiment = "POSITIVE 😊"
        confidence = round(score * 100, 2)
    else:
        sentiment = "NEGATIVE 😠"
        confidence = round((1 - score) * 100, 2)

    return {
        "sentiment":   sentiment,
        "confidence":  f"{confidence}%",
        "raw_score":   round(score, 4),
        "model_used":  data.model_name,
        "review_words": len(data.review.split())
    }


@app.get("/models")
def available_models():
    """Kaun kaun se models available hain"""
    return {
        "models": ["ANN", "CNN", "RNN", "LSTM", "GRU"],
        "best_model": "GRU",
        "best_accuracy": "84.75%"
    }
