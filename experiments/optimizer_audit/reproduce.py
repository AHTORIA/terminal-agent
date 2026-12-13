"""Recompute both locked reports in the original isolated dependency environment."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit
import contract
import minimal


def main(args):
    audit.offline()
    receipts = audit.report(args)
    bindings = contract.run(args)
    audit.check(minimal.check() == bindings["pure_type_checks"], "Contract mismatch")
    for name, value in (("receipts.json", receipts), ("contract.json", bindings)):
        path = audit.HERE / name
        encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n"
        audit.check(encoded == path.read_text(encoding="utf-8"), "Aggregate differs")
        print(name, audit.fingerprint(path))


if __name__ == "__main__":
    main(audit.cli())
