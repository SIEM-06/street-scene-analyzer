#!/usr/bin/env python3
"""Download the ONNX models and verify their SHA-256 checksums.

Sources, licences and checksums live in ``street_scene.models`` and docs/MODELS.md.
Usage: python scripts/download_models.py [--dir models]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from street_scene.models import MODELS, download_model, required_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=None, help="target directory")
    parser.add_argument("--all", action="store_true", help="also the small, fast detector")
    args = parser.parse_args()
    for key in MODELS if args.all else required_models():
        spec = MODELS[key]
        path = download_model(key, args.dir)
        print(f"{key:<12} {path}  {spec.size_bytes / 1e6:.1f} MB  {spec.licence}  sha256 verified")


if __name__ == "__main__":
    main()
