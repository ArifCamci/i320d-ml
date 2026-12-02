"""Entry point for Hugging Face Spaces (Gradio SDK).

Serves the existing Flask site (app.py) unchanged at "/", plus a simple Gradio version of the
same tool at "/gradio". Run locally with:  python space.py   then open http://127.0.0.1:7860
"""
import os

import gradio as gr
import uvicorn
from a2wsgi import WSGIMiddleware
from fastapi import FastAPI

from app import app as flask_app

server = FastAPI()
client = flask_app.test_client()


def predict(text):
    r = client.post("/predict", json={"text": text})
    data = r.get_json()
    if r.status_code != 200:
        return data.get("error", "Something went wrong."), None
    summary = (
        f"Expected move: +/- {data['expected_move']:.2f}% (typical: {data['typical_move']:.2f}%)\n"
        f"Current WTI price: ${data['current_price']:.2f}\n"
        f"Range: ${data['low']:.2f} to ${data['high']:.2f}"
    )
    similar = [[s["date"], s["title"], f"{s['pct']:+.2f}%"] for s in data["similar"]]
    return summary, similar


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=8, label="News text"),
    outputs=[gr.Textbox(label="Prediction"),
             gr.Dataframe(headers=["Date", "Similar article", "Next-session move"], label="Similar articles")],
    title="Oil News Move Predictor",
)

server = gr.mount_gradio_app(server, demo, path="/gradio")
server.mount("/", WSGIMiddleware(flask_app))  # must come last so it doesn't shadow /gradio

if __name__ == "__main__":
    uvicorn.run(server, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
