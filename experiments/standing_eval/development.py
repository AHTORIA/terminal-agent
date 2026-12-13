"""Run the public development set. No authoring or release tools required."""
from pathlib import Path
import argparse
import json
import sys
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from benchmarks.standing import api
from candidate import Profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    totals = Counter()

    class Run(Profile):
        def close(self):
            totals.update(invoked=self.invoked, delivered=self.delivered, management=self.management_routes)
            super().close()

    smoke = api.smoke(Profile)
    print("fixture", smoke["strict"], flush=True)
    if smoke["errors"]:
        print(smoke["errors"][:1])
    result = api.evaluate(Run, details=True)
    result.update(graph=dict(totals), public_fixture=smoke["strict"])
    print(result["strict"], result["joint"], result["turns"], result["graph"])
    with opts.out.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
