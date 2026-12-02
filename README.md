---
title: Oil News Move Predictor
sdk: docker
app_port: 7860
pinned: false
---

# Oil News Move Predictor

Paste news text and get the expected size of WTI crude's move over the next trading session.
The model is trained in `oil_news_model.ipynb` and served by `app.py` (Flask).

## Run locally

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000

## Deploy

The `Dockerfile` runs the site with gunicorn on port 7860. It works on Hugging Face Spaces (Docker SDK)
and on any host that builds a Dockerfile and sets `PORT`.
