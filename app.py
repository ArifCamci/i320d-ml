"""Web page: paste news text -> expected size of WTI crude's move over the next trading session.

Uses the Keras model trained in oil_news_model.ipynb. Inputs are the article text plus how volatile oil has
been recently (from live Yahoo prices, CL=F), the same two numbers the model was trained with. The output is
the expected size of the move, which is shown as a +/- range around the live price. The model does not predict
the direction: no model we tried could, from these articles.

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
SESSION_END = pd.Timedelta(hours=21)  # a daily close counts as known from 21:00 UTC (same rule as the training data)

metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
model = load_model(MODEL_DIR / "oil_news_model.keras")
tokenizer = tokenizer_from_json((MODEL_DIR / "tokenizer.json").read_text())
ref = np.load(MODEL_DIR / "reference.npz")
NUM_MEAN = np.array(metrics["num_mean"])
NUM_STD = np.array(metrics["num_std"])

app = Flask(__name__)
_cache = {}


@app.after_request
def allow_local_pages(resp):
    """Let the page call /predict even when it's opened outside Flask (as a file, or from a
    VS Code / Live Server preview on another port)."""
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    return resp


def cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (time.time(), value)
    return value


def _current_price():
    """Latest WTI price (1-minute bars). Returns (price, bar_time_utc)."""
    for interval, period in [("1m", "1d"), ("1m", "5d"), ("1h", "1mo")]:  # weekends: fall back further
        d = yf.download(TICKER, interval=interval, period=period, progress=False, auto_adjust=False)
        if not d.empty:
            close = d["Close"].squeeze("columns").dropna()
            if len(close):
                return float(close.iloc[-1]), close.index[-1].tz_convert("UTC")
    raise RuntimeError("Could not fetch WTI price from Yahoo Finance")


def _volatility():
    """vol20 = mean absolute daily % move over the last 20 completed sessions; last_move_abs = size of the last one."""
    d = yf.download(TICKER, interval="1d", period="3mo", progress=False, auto_adjust=False)
    close = d["Close"].squeeze("columns").dropna()
    close = close[close > 0]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).tz_localize("UTC") + SESSION_END
    close = close[close.index <= pd.Timestamp.now("UTC")]      # drop today's session if it hasn't closed yet
    ret = (close.pct_change() * 100).dropna()
    if len(ret) < 20:
        raise RuntimeError("Not enough daily price history from Yahoo Finance")
    return float(ret.abs().iloc[-20:].mean()), float(abs(ret.iloc[-1])), ret.index[-1]


@app.get("/")
def index():
    return render_template("index.html", m=metrics)


@app.post("/predict")
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Enter some news text."), 400

    try:
        price, price_time = cached("price", 60, _current_price)
        vol20, last_move, last_close_time = cached("vol", 600, _volatility)
    except Exception as e:  # network / Yahoo issues
        return jsonify(error=str(e)), 502

    # same preprocessing as the notebook: tokenize -> pad/truncate; log + standardize the volatility numbers
    seq = pad_sequences(tokenizer.texts_to_sequences([text]), maxlen=metrics["maxlen"],
                        padding="post", truncating="post")
    num = (np.array([[np.log(vol20), np.log1p(last_move)]]) - NUM_MEAN) / NUM_STD
    move = float(np.expm1(model.predict([seq, num], verbose=0).ravel()[0]))

    now = pd.Timestamp.now("UTC")
    market_stale = (now - price_time) > pd.Timedelta(minutes=30)

    # most similar articles from the dataset (TF-IDF cosine over the 1000 most common words)
    vec = tokenizer.texts_to_matrix([text], mode="tfidf")[0, :ref["vec"].shape[1]]
    vec /= np.linalg.norm(vec) + 1e-9
    sims = ref["vec"] @ vec
    top = np.argsort(-sims)[:5]
    similar = [dict(title=str(ref["title"][i]), date=str(ref["date"][i])[:16], url=str(ref["url"][i]),
                    pct=float(ref["pct"][i]), sim=float(sims[i])) for i in top]

    return jsonify(
        expected_move=move,
        typical_move=metrics["median_move"],
        vol20=vol20,
        last_move=last_move,
        current_price=price,
        price_time=price_time.isoformat(),
        market_stale=bool(market_stale),
        low=price * (1 - move / 100),
        high=price * (1 + move / 100),
        as_of=now.isoformat(),
        similar=similar,
    )


if __name__ == "__main__":
    app.run(debug=False)
