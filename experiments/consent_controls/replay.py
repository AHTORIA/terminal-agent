"""Verify the two original dev receipts across a public protocol hash appendix.

Both original receipts are preserved. Only the frozen setting line and the
appendix may differ. Compare all performance measures and every move digest.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.consent_controls import development as dev

PROTOCOL="experiments/consent_world/PROTOCOL.md"
POLICY="experiments/consent_controls/policy.py"
FROZEN_DOC="d600b71ee0d642b5832e8030c05f67fbea445cc6234d7e836eeda040b800a2ca"
INITIAL=b'SETTINGS={"ids":1/64,"window":56,"discount":42,"acts":1.}'
FINAL=b'SETTINGS={"ids":1/64,"window":28,"discount":14,"acts":.5}'


def check(ok,*args):
    if not ok:
        raise ValueError(args)


def recorded_inputs(operation):
    current=dev.stamp()
    check(current[PROTOCOL]==FROZEN_DOC,"Unexpected frozen document")
    doc=(dev.ROOT/PROTOCOL).read_bytes().replace(b"\r\n",b"\n")
    prefix,matched,_=doc.partition("\n## 生成器冻结记录".encode())
    check(matched,"Missing public hash appendix")
    current[PROTOCOL]=sha256(prefix).hexdigest()
    if operation=="tune":
        policy=(dev.ROOT/POLICY).read_bytes().replace(b"\r\n",b"\n")
        check(policy.count(FINAL)==1,"Frozen settings changed")
        current[POLICY]=sha256(policy.replace(FINAL,INITIAL)).hexdigest()
    return current


def main():
    snapshots=[]
    for op,source,command in (("tune","sweep",dev.tune),("final","final",dev.final)):
        original=json.loads((HERE/f"{source}.json").read_bytes())
        check(original["inputs"]==recorded_inputs(op),"Original input hash changed")
        now=dict(operation=op,python=list(sys.version_info[:3]),split="dev",**command())
        check(dev.without_clocks(now)==dev.without_clocks(original),op,"Unexpected results")
        check(original["inputs"]==recorded_inputs(op),"Inputs changed during verification")
        snapshots.append(now)
    sweep,final=snapshots
    check(sweep["selected"]==final["selected"],"Incorrect settings")
    for family,value in final["selected"].items():
        cell=next(x for x in sweep["sweep"][family] if x["value"]==value)
        expected={k:v for k,v in cell.items() if k!="value"}
        check(dev.without_clocks(expected)==dev.without_clocks(final["scores"]["r24x_"+family]),family)
    print("Verified original inputs, 54 development trajectories of 64 users and all metrics.")


if __name__=="__main__":
    main()
