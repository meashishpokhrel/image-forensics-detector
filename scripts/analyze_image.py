"""Command-line version of the web app.

    python scripts/analyze_image.py path/to/photo.jpg [more.jpg ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.inference import Analyzer  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    analyzer = Analyzer()
    for p in sys.argv[1:]:
        res = analyzer.analyze(Image.open(p))
        print(p)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
