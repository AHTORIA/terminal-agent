"""Run the independently frozen supplements through the unchanged AppTest path."""
from pathlib import Path
from hashlib import sha256
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit
from variants import UNSEEN


if __name__=="__main__":
    raw=(audit.HERE/"variants.py").read_bytes().replace(b"\r\n",b"\n")
    audit.require(sha256(raw).hexdigest()=="88cd43bc5a44b6c62a7ab4b2f279b46f11ea8f4f0becf7a3deaf9af2da825db8",
                  "blind supplement changed")
    audit.require(len(UNSEEN)==len({i.text for i in UNSEEN})==42,"duplicate variant")
    audit.require(not ({i.text for i in UNSEEN}&{i.text for i in audit.CASES}),"overlap with initial batch")
    audit.CASES=UNSEEN
    audit.main()
