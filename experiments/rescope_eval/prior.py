"""Load the intact R30 graph adapter from a verified, detached export."""
from pathlib import Path
from hashlib import sha256
import importlib.util
import json
import os

home=Path(os.environ["R32_PRIOR_HOME"]).resolve()
expected=json.loads((Path(__file__).with_name("registration.json")).read_bytes())["prior"]
for rel,digest in expected.items():
    path=home/rel
    if path.is_symlink() or sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=digest:
        raise ValueError("altered prior file: "+rel)
spec=importlib.util.spec_from_file_location("archive_r30",home/"experiments/standing_eval/candidate.py")
candidate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
factory=candidate.factory
