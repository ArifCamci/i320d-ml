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

GitHub Pages can only serve static files, so the site is split in two:

- `app.py` runs on a Hugging Face Space, built from the `Dockerfile` (gunicorn on port 7860).
- The page is published on GitHub Pages and sends predictions to the Space.

`.github/workflows/deploy.yml` updates both on every push to `main`. One-time setup:

1. Create a Hugging Face account and an access token with **write** permission (huggingface.co/settings/tokens).
2. In this repo, go to Settings → Secrets and variables → Actions:
   - Secret `HF_TOKEN`: the token
   - Variable `HF_SPACE`: the Space id, e.g. `ArifCamci/oil-news-predictor` (the workflow creates it if it doesn't exist)
3. Settings → Pages → Source: **GitHub Actions**.
4. Actions → Deploy → Run workflow.

The page is then at `https://<github-user>.github.io/i320d-ml/` and the server at `https://<hf-user>-<space>.hf.space`.
Free Spaces sleep after about 48 hours without visits; the first prediction after that takes a minute while it starts.

To build the Pages copy locally: `python build_pages.py https://<hf-user>-<space>.hf.space` (writes `_site/index.html`).
