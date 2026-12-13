"""Fetch only pinned tokenizer, config and ONNX files. Never load Hub Python modules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fetch import pinned

NLI = json.loads(Path(__file__).with_name("nli_pins.json").read_text(encoding="utf8"))


def files(directory, name, download=False):
    return {p: pinned(directory / "relation", name, p, download=download, models=NLI)
            for p in NLI[name]["files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--models", choices=list(NLI), nargs="+", required=True)
    parser.add_argument("--download", action="store_true")
    options = parser.parse_args()
    for model in options.models:
        print(model, NLI[model]["repo"], NLI[model]["revision"], NLI[model]["license"], flush=True)
        names = files(options.encoders, model, options.download)
        print("verified", model, len(names), flush=True)
