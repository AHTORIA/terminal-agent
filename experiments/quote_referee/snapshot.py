"""Export only application code at the reviewed revision, never Git state or profiles."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from io import BytesIO
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
REV="d295802754c5928974f650c0d07e763b460831a7"
CORE="examples/emotional-companion/core"
APP=("app.py","profile_vault.py","web_profiles.py","web_music.py","web_transcript.py")


def identity(source):
    files=[source/p for p in APP]+sorted((source/CORE).glob("*.py"))
    mapping={f.relative_to(source).as_posix():hashlib.sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
             for f in files}
    return hashlib.sha256(json.dumps(mapping,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()


def export(folder,revision=REV):
    if len(revision)!=40 or set(revision)-set("0123456789abcdef"):
        raise ValueError("Use a full local revision")
    data=subprocess.check_output(["git","archive","--format=zip",revision,"--",*APP,CORE],cwd=ROOT,
                                  env={**os.environ,"GIT_ALLOW_PROTOCOL":"file","GIT_NO_LAZY_FETCH":"1",
                                       "GIT_OPTIONAL_LOCKS":"0"})
    folder.mkdir(exist_ok=False)
    with ZipFile(BytesIO(data)) as z:
        for path in z.namelist():
            item=Path(path)
            if item.is_absolute() or ".." in item.parts or item.suffix!=".py":
                continue
            if path in APP or item.parent.as_posix()==CORE:
                target=folder/item
                target.parent.mkdir(parents=True,exist_ok=True)
                raw=z.read(path)
                with target.open("xb") as stream:
                    stream.write(raw)
                if target.read_bytes()!=raw:
                    raise ValueError("Archive content changed")
    print(revision,identity(folder))


if __name__=="__main__":
    export(Path(sys.argv[1]).resolve(),*sys.argv[2:])
