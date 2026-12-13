"""Download only the public development archive. No tokens, user data or sealed users."""
import argparse
import hashlib
from pathlib import Path
import sys
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mempabench import CONDITION, HASHES, REVISION

BASE = "https://huggingface.co/datasets/mempabench/mempabench-traces/resolve/" + REVISION + "/"
MANIFEST = "191cd70b1d49b0004551c315ed70b2b021c9935c1baa07608200478e911ba393"
ARCHIVE = "traces/user_a/" + CONDITION.replace("/", "__") + ".tar.gz"


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        allowed = ("huggingface.co", "hf.co")
        if url.scheme != "https" or not any(url.hostname == d or (url.hostname or "").endswith("." + d)
                                           for d in allowed):
            raise ValueError("Refusing an unexpected redirect")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def acquire(root, local, remote, digest, cap):
    path = root / local
    if path.exists():
        data = path.read_bytes()
    else:
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicRedirect())
        with client.open(BASE + remote, timeout=45) as reply:
            data = reply.read(cap + 1)
    if len(data) > cap or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Archived data does not match the pinned public revision")
    if not path.exists():
        with path.open("xb") as output:
            output.write(data)
    if path.read_bytes() != data:
        raise ValueError("Local file failed verification")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    if root.is_relative_to(HERE.parents[1]):
        raise ValueError("Keep external transcripts outside the project")
    root.mkdir(parents=True, exist_ok=True)
    sums = acquire(root, "SHA256SUMS", "SHA256SUMS", MANIFEST, 250_000)
    if (HASHES["user_a"] + "  " + ARCHIVE) not in sums.decode().splitlines():
        raise ValueError("Missing development artifact in official manifest")
    data = acquire(root, "user_a.tar.gz", ARCHIVE, HASHES["user_a"], 5_000_000)
    print("Development archive verified", len(data), HASHES["user_a"])


if __name__ == "__main__":
    main()
