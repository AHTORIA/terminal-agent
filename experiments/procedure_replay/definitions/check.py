"""Verify the official blob *before* projecting the four whitelisted agent-facing fields."""
from pathlib import Path
import argparse
import hashlib
import json
import yaml


def project(path):
    blob=path.read_bytes()
    sha=hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()
    if sha!="f3fcd2d1d6e3083fb3520888f751d491819612a5":
        raise ValueError("Unexpected settings revision or line ending")
    attributes=yaml.safe_load(blob)["attributes"]
    data={a["id"]:dict(decision=a["decision"],instructions={s["name"]:s["pa_instruction"]
          for s in a["settings"]}) for a in attributes}
    existing=json.loads(Path(__file__).with_name("agent.json").read_bytes())
    if sha!=existing["source"]["blob"] or json.dumps(data)!=json.dumps(existing["attributes"]):
        raise ValueError("Modified agent fields")
    return sha,len(data),sum(len(d["instructions"]) for d in data.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    print(project(parser.parse_args().path))
