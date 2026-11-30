"""Web page: paste news text -> predicted WTI oil price one hour from now.

Uses the Keras model trained in oil_news_model.ipynb (Week 9 tutorial architecture).
The text is treated as breaking *right now*: we fetch the latest WTI price (CL=F) from Yahoo,
predict the % move over the next hour from the text, and apply it to the live price.

Run:  .venv\\Scripts\\python app.py   then open http://127.0.0.1:5000
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

MODEL_DIR = Path(__file__).parent / "model"
TICKER = "CL=F"

metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
model = load_model(MODEL_DIR / "oil_news_model.keras")
tokenizer = tokenizer_from_json((MODEL_DIR / "tokenizer.json").read_text())
ref = np.load(MODEL_DIR / "reference.npz")

app = Flask(__name__)
_price_cache = {"t": 0.0, "value": None}


def current_price():
    """Latest WTI price (1-minute bars), cached for 60 s. Returns (price, bar_time_utc)."""
    if _price_cache["value"] and time.time() - _price_cache["t"] < 60:
        return _price_cache["value"]
    for interval, period in [("1m", "1d"), ("1m", "5d"), ("1h", "1mo")]:  # weekends: fall back further
        d = yf.download(TICKER, interval=interval, period=period, progress=False, auto_adjust=False)
        if not d.empty:
            close = d["Close"].squeeze("columns").dropna()
            if len(close):
                ts = close.index[-1].tz_convert("UTC")
                _price_cache.update(t=time.time(), value=(float(close.iloc[-1]), ts))
                return _price_cache["value"]
    raise RuntimeError("Could not fetch WTI price from Yahoo Finance")


@app.get("/")
def index():
    return render_template("index.html", m=metrics)


@app.post("/predict")
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Enter some news text."), 400

    # same preprocessing as the notebook: tokenize -> pad/truncate to maxlen
    seq = pad_sequences(tokenizer.texts_to_sequences([text]), maxlen=metrics["maxlen"],
                        padding="post", truncating="post")
    pct = float(model.predict(seq, verbose=0).ravel()[0])

    try:
        price, price_time = current_price()
    except Exception as e:  # network / Yahoo issues
        return jsonify(error=str(e)), 502

    now = pd.Timestamp.now("UTC")
    market_stale = (now - price_time) > pd.Timedelta(minutes=30)
    sd = metrics["test"]["mae"] * 1.25  # MAE -> approx. std of errors, for a rough ±1σ band

    # most similar training articles (TF-IDF cosine over the same tokenizer)
    vec = tokenizer.texts_to_matrix([text], mode="tfidf")[0]
    vec /= np.linalg.norm(vec) + 1e-9
    sims = ref["vec"] @ vec
    top = np.argsort(-sims)[:5]
    similar = [dict(title=str(ref["title"][i]), date=str(ref["date"][i])[:16], url=str(ref["url"][i]),
                    pct=float(ref["pct"][i]), sim=float(sims[i])) for i in top]

    return jsonify(
        pct_change=pct,
        current_price=price,
        price_time=price_time.isoformat(),
        market_stale=bool(market_stale),
        predicted_price=price * (1 + pct / 100),
        low=price * (1 + (pct - sd) / 100),
        high=price * (1 + (pct + sd) / 100),
        as_of=now.isoformat(),
        horizon=(now + pd.Timedelta(hours=1)).isoformat(),
        similar=similar,
    )


if __name__ == "__main__":
    app.run(debug=False)
