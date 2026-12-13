"""Post-release crash isolation. Never grade a rerun as the missing official trial."""
from pathlib import Path
import argparse
from collections import Counter
import json
import sys
from traceback import extract_tb

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"experiments/standing_legacy"),str(ROOT/"benchmarks/standing")]
import archive_graph
from _judge import digest
from _sealed import build


def main(output):
    failures = []
    records = sorted(build(), key=lambda row: digest(["r30-order-v1",row["id"]]))
    for index, case in enumerate(records):
        profile = archive_graph.factory()
        try:
            for j, turn in enumerate(case["turns"]):
                # No reference output or score is needed to reproduce a process failure.
                profile.step(**{k:turn[k] for k in ["text","now","new_session"]})
        except Exception as e:
            fail = dict(order=index, story=case["id"],step=j,kind=type(e).__name__,
                        location=[(Path(p.filename).name,p.name,p.lineno) for p in extract_tb(e.__traceback__)[-4:]])
            failures.append(fail)
            print(fail, flush=True)
        finally:
            profile.close()
    doc = dict(status="post_release_diagnostic_only", cases=len(records), errors=failures,
               types=Counter(f["kind"] for f in failures))
    with output.open("x",encoding="utf-8",newline="\n") as file:
        print(json.dumps(doc,ensure_ascii=False,indent=2),file=file)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args().out)
