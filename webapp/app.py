"""Flask web app: upload one photo, get the AI-generation probability, the
estimated edit strengths and the most likely Instagram filter.

    python webapp/app.py            ->  http://127.0.0.1:5050  (PORT=... to change it)
"""
from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.inference import Analyzer, standardize  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB uploads
print("Loading models ...", flush=True)
ANALYZER = Analyzer()
print("Models available:", ", ".join(ANALYZER.available) or "none (train them first)", flush=True)


@app.get("/")
def index():
    return render_template("index.html", available=ANALYZER.available)


@app.post("/analyze")
def analyze():
    f = request.files.get("image")
    if f is None or f.filename == "":
        return jsonify(error="No image uploaded."), 400
    try:
        img = Image.open(f.stream).convert("RGB")
    except UnidentifiedImageError:
        return jsonify(error="That file is not an image we can read."), 400
    t0 = time.time()
    result = ANALYZER.analyze(img)
    result["seconds"] = round(time.time() - t0, 3)
    buf = io.BytesIO()
    standardize(img).save(buf, "JPEG", quality=90)
    result["preview"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return jsonify(result)


if __name__ == "__main__":
    # 5050 rather than Flask's usual 5000, which the macOS AirPlay Receiver occupies
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5050)), debug=False)
