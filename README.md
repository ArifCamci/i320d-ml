---
title: Oil News Move Predictor
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: space.py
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

For the notebooks, also install `requirements-notebooks.txt`.

## Hosting (Hugging Face Spaces)

`space.py` is the entry point on Spaces (set by `app_file` above). It serves the Flask site at `/` and a
simple Gradio version of the same tool at `/gradio`, on port 7860. Files the Space needs:
`README.md`, `requirements.txt`, `space.py`, `app.py`, `templates/`, `model/`.
