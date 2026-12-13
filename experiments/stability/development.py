"""Only the two declared development splits are accessible here."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import panel
from stability_world.stream import users


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--match",action="store_true",help="Apply the frozen dev rate controls")
    args=cli.parse_args()
    plan=panel.json.loads((panel.HERE/"thresholds.json").read_bytes()) if args.match else None
    for split in ("dev","dev-null"):
        print("start",split,flush=True)
        panel.run(users(split),args.out/split,plan=plan)


if __name__=="__main__":
    main()
