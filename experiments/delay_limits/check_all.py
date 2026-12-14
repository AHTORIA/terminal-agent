"""Single-command, offline verification of all R35 identities and inequalities."""
from pathlib import Path
import runpy
import sys

if not __debug__:
    raise RuntimeError("Do not disable assertions.")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

if __name__ == "__main__":
    for name in ("upper", "verify", "designs", "waiting", "one_day", "joint"):
        print(f"--- {name}.py ---")
        runpy.run_path(str(BASE / f"{name}.py"), run_name="__main__")
    print("All R35 checks passed.")
