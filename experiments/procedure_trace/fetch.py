"""Public, anonymous transfer with exact pinned size, SHA-256, and LFS checks."""
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from hashlib import sha256
import json
import sys

BASE = Path(__file__).resolve().parent
PLAN_HASH = "16853463d176bcb4fd1b58a7efd1c7fd8e3888353952398577d8114c5af17233"
RELEASE = "8512718161b8d7119221ee537a66efcebc15fb7c"
DATA = "https://huggingface.co/datasets/mempabench/mempabench-traces/resolve/" + RELEASE + "/"
TREE = "https://huggingface.co/api/datasets/mempabench/mempabench-traces/tree/" + RELEASE + "/traces/user_c"
MODEL = "deepseek_deepseek-v4-flash"
SUFFIX = "__nanobot_file_memory.tar.gz"
PATH = "traces/user_c/"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(blob):
    return sha256(blob).hexdigest()


def request(url, cap, commit=False):
    with urlopen(Request(url, headers={"User-Agent": "R14-archive-validation/1.0"}), timeout=45) as response:
        check(response.status == 200, "HTTP status")
        if commit:
            check(response.headers.get("X-Repo-Commit") == RELEASE, "Release mismatch")
        size = response.headers.get("Content-Length")
        if size is not None:
            check(int(size) < cap, "Size cap exceeded")
        data = response.read(cap)
        check(0 < len(data) < cap, "Size cap exceeded")
        return data


def read_metadata(ref, refresh=False):
    raw = (BASE / "protocol.json").read_bytes()
    check(digest(raw) == PLAN_HASH, "Protocol mismatch")
    protocol = json.loads(raw)
    manifest = (BASE / "SHA256SUMS.remote").read_bytes()
    tree = (BASE / "user_c.tree.json").read_bytes()
    check(digest(manifest) == protocol["remote_sha256sums_sha256"], "Remote manifest mismatch")
    check(digest(tree) == protocol["remote_user_c_tree_sha256"], "Stored tree mismatch")
    check(manifest == (ref / "SHA256SUMS").read_bytes(), "Local manifest mismatch")
    if refresh:
        check(request(DATA + "SHA256SUMS", 1_000_000, commit=True) == manifest, "Manifest changed")
        check(json.loads(request(TREE, 1_000_000)) == json.loads(tree), "Tree changed")
    hashes = {}
    for line in manifest.decode().splitlines():
        d, name = line.split()
        check(name not in hashes, "Duplicate manifest entry")
        hashes[name] = d
    choices = {}
    for item in json.loads(tree):
        name = item["path"]
        check(name.startswith(PATH) and item["type"] == "file", "Unexpected tree structure")
        if not name.endswith(SUFFIX):
            continue
        model = name[len(PATH):-len(SUFFIX)]
        check(model not in choices, "Duplicate model")
        check(0 < item["size"] == item["lfs"]["size"] < 10_000_000, "Unexpected advertised size")
        check(hashes[name] == item["lfs"]["oid"], "LFS and SHA256SUMS differ")
        choices[model] = dict(path=name, url=DATA+name, sha256=hashes[name], size=item["size"])
    alternatives = sorted(set(choices) - {MODEL})
    check(alternatives == protocol["selected"] + [protocol["reserve"]], "Unexpected selection")
    return protocol, choices


def validate(data, info):
    check(info["size"] == len(data) and digest(data) == info["sha256"], "Bad archive digest or size")


def main():
    ref = Path(sys.argv[1])
    protocol, choices = read_metadata(ref, refresh=True)
    validate((ref / "user_c.tar.gz").read_bytes(), choices[MODEL])
    models = list(protocol["selected"])
    if sys.argv[2:] == ["--reserve"]:
        models.append(protocol["reserve"])
    else:
        check(not sys.argv[2:], "Unexpected argument")
    receipt = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": PLAN_HASH, "manifest": DATA+"SHA256SUMS",
        "repository_commit_header": RELEASE, "tree": TREE, "files": []
    }
    for model in models:
        info = choices[model]
        file = BASE / Path(info["path"]).name
        data = file.read_bytes() if file.exists() else request(info["url"], 10_000_000)
        validate(data, info)
        if not file.exists():
            with file.open("xb") as f:
                f.write(data)
        validate(file.read_bytes(), info)
        receipt["files"].append(info)
        print(model, len(data), "SHA-256 verified", info["sha256"], flush=True)
    (BASE / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
