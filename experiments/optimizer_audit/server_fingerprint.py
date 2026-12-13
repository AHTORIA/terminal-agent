"""Hash the server as a file. Optionally verify the corresponding upstream text files."""
import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit

UPSTREAM = "1579b02545274244eb159d204218d8dfab37baf0"
BLOBS = {
    "common/chat.cpp": "c29948e2ae77f242eb8964c867a41bd856bc6959",
    "tools/server/server-common.cpp": "af3ecd6cdbcf5e8e5664ae02a0cb3f619214b3ec",
    "tools/server/server.cpp": "de5bea8b47bb42af0f3a8887c84b7c7e7d332ed7",
    "common/arg.cpp": "7b9db4263b73dc455332ac2ba998d6eeec630aab",
    "common/common.h": "e5f4fb2afde1761d6fcef9376e1cc9ddc7bbf988",
    "tools/server/server-context.cpp": "d6be6561b03df6099866945530db15653005f941",
    "tools/server/README.md": "f43490ee25c81d1106d3268898b644d1960f3a23",
}


def verify(binary, source):
    audit.offline()
    audit.check(audit.fingerprint(audit.STAGE) == audit.STAGE_SHA, "Wrong V1 pin")
    expected = audit.read(audit.STAGE)["run"]["server"]
    h = sha256()
    with binary.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    audit.check(h.hexdigest() == expected, "Binary not used by V1")
    verified = 0
    if source is not None:
        for key, wanted in BLOBS.items():
            data = (source / key).read_bytes().replace(b"\r\n", b"\n")
            found = sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            audit.check(found == wanted, "Source file differs from the pinned release")
            verified += 1
    return dict(binary_sha256=expected, upstream_ref=UPSTREAM, local_source_blobs_checked=verified)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, required=True)
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.binary, args.source), indent=2, sort_keys=True))
