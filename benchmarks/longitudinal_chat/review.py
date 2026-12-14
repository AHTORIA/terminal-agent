"""Anonymous pre-freeze reviewer interface. No references to answers or task categories."""
from pathlib import Path
import json
import sys

PACK = Path(__file__).with_name("blind.json")


def template(rows):
    def blank():
        return dict(need="",avoid="",basis=[])
    return dict(reviewer="",disclosure="",rows=[
        dict(id=q["id"],judgment="",left=blank(),right=blank(),reason="",concern="") for q in rows])


def validate(rows, answers):
    def nonempty(s):
        return type(s) is str and bool(s.strip())
    if not all(nonempty(answers[k]) for k in ("reviewer","disclosure")):
        raise ValueError("reviewer identity and prior exposure required")
    by_key = {r["id"]:r for r in answers["rows"]}
    if len(by_key)!=len(answers["rows"]) or set(by_key)!={q["id"] for q in rows}:
        raise ValueError("incomplete or repeated ID")
    for q in rows:
        row=by_key[q["id"]]
        if row["judgment"] not in ("contrast","boundary","unclear") or not nonempty(row["reason"]):
            raise ValueError("review decision required")
        if type(row["concern"]) is not str:
            raise ValueError("expected concern text")
        for side in ("left","right"):
            part=row[side]
            if not all(nonempty(part[k]) for k in ("need","avoid")) or not part["basis"] or not all(
                    type(i) is int and 1<=i<len(q[side]) for i in part["basis"]):
                raise ValueError("missing need, boundary or prior evidence")


if __name__=="__main__":
    action, path=sys.argv[1:]
    prompts=json.loads(PACK.read_bytes())
    if action=="template":
        with Path(path).open("x",encoding="utf8",newline="\n") as f:
            json.dump(template(prompts),f,ensure_ascii=False,indent=2)
            f.write("\n")
    elif action=="check":
        validate(prompts,json.loads(Path(path).read_bytes()))
        print("Verified",len(prompts),"independent records")
    else:
        raise SystemExit("Expected template or check")
