"""Check every aggregate from clean isolated processes. Never export source records."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "run", "snapshot"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()

    def execute(script, *options):
        command = [sys.executable, "-I", "-B", str(HERE / script)]
        for name in options:
            command.extend(["--"+name, str(getattr(args, name))])
        result = subprocess.run(command, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise RuntimeError(f"{script} failed. Run the individual local check for more detail.")
        return result.stdout

    execute("checks.py", "snapshot")
    print("Seven synthetic checks passed")
    for script, output in (("predict.py", "FREEZE.json"), ("score.py", "aggregate.json"),
                           ("supplement.py", "supplement.json")):
        expected = (HERE / output).read_text(encoding="utf-8").encode()
        observed = execute(script, "root", "run", "snapshot").replace(b"\r\n", b"\n")
        if observed != expected or json.loads(expected) != json.loads(observed):
            raise RuntimeError(f"Aggregate mismatch for {output}")
        print(output, sha256(expected).hexdigest())


if __name__ == "__main__":
    main()
