"""Consume only R19X development users. Create or compare a frozen numerical receipt."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import stream
import comparator
import diagnostics

SOURCE = {"stream.py":"cdee825d639bb2441bbdac3c24561ebf88e888cd76d1a936a1a14287e08a569e",
          "comparator.py":"8987878eae58d56b1675505afe7584e7f88d9f81d1f0ce1a65f9b2da104011fe"}
GROUPS = ("D0","D1","D2","D3","D4")


def encode(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(b):
    return sha256(b).hexdigest()


def report():
    code = {k:digest((HERE/k).read_text(encoding="utf8").encode()) for k in
            ("stream.py","comparator.py","diagnostics.py","dev_check.py","test_order.py","PROTOCOL.md")}
    if any(code[k]!=v for k,v in SOURCE.items()):
        raise ValueError("Pre-score code changed")
    people = list(stream.users("dev"))
    if (len({k for k,_,_ in people})!=40 or any(len(days)!=48 for _,_,days in people) or
            Counter(s for _,s,_ in people)!={k:8 for k in GROUPS}):
        raise ValueError("Unexpected development allocation")
    records = [comparator.measure(tuple((m,c) for m,c,_ in days)) for _,_,days in people]
    by = {}
    for g in GROUPS+("all",):
        subset = [(days,value) for (_,s,days),value in zip(people,records,strict=True) if g in ("all",s)]
        by[g] = diagnostics.summarize(subset,null=False)
    public_numbers = [{k:[[round(x,8),round(y,8)] for x,y in seq] for k,seq in part.items()}
                      for triple in records for part in triple[1:]]
    return dict(version=stream.VERSION,source=code,scope="synthetic-dev-only",
                dev_digest=digest(encode(people)),predict_digest=digest(encode([r[0] for r in records])),
                rounded_signal_digest=digest(encode(public_numbers)),metrics=by)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--create"]):
        raise ValueError("Only the development preflight is available")
    path = HERE/"dev_receipt.json"
    proof = report()
    data = encode(proof)
    if sys.argv[1:] == ["--create"] and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if data!=path.read_text(encoding="utf8").encode():
        raise ValueError("Development receipt changed")
    print("Dev stream",proof["dev_digest"])
    print("Development predictions",proof["predict_digest"])
    print("Receipt",digest(data))
