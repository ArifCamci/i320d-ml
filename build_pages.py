"""Build the static GitHub Pages copy of the site into _site/index.html.

The page is the same template app.py serves, with the model metrics filled in. Predictions are sent to the
hosted app.py at API_BASE (the Hugging Face Space URL), since GitHub Pages can't run Python.

Usage:  python build_pages.py https://<user>-<space>.hf.space
"""
import json
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).parent

api_base = sys.argv[1] if len(sys.argv) > 1 else ""
if not api_base.startswith("http"):
    sys.exit("Pass the hosted server URL, e.g. python build_pages.py https://user-space.hf.space")

metrics = json.loads((ROOT / "model" / "metrics.json").read_text())
env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
html = env.get_template("index.html").render(m=metrics, api_base=api_base)

out = ROOT / "_site"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(html, encoding="utf-8")
(out / ".nojekyll").write_text("")
print(f"Wrote {out / 'index.html'} (API: {api_base})")
