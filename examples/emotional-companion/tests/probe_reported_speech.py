"""Run the three speech-attribution cases through the real CLI and configured model."""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1]
DIRECT = "只回收到"
CASES = (
    DIRECT,
    "他当时对我说，只回收到，请分析他的语气",
    "请分析我同事昨天那句话的语气。他当时对我说，只回收到。",
)


def main() -> int:
    passed = True
    with tempfile.TemporaryDirectory() as directory:
        for index, question in enumerate(CASES):
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(EXAMPLE / "main.py"), "--user-id", "probe",
                 "--db", str(Path(directory) / f"{index}.sqlite3")],
                input=question + "\n/exit\n", capture_output=True, encoding="utf-8", timeout=240,
            )
            reviews, marker, final = proc.stdout.partition("最终回复：")
            final = final.strip()
            if question == DIRECT:
                matches = final == "收到"
            else:
                # Screen for a substantive interpretation; print the full text for semantic review.
                tone = any(word in final for word in
                           ("直接", "简短", "命令", "冷", "敷衍", "平淡", "中性", "正式", "克制", "指令"))
                ack_meaning = "确认" in final or re.search(r"(?:要求|让|希望|只需).{0,20}(?:回复|回应|答复)", final)
                matches = tone and bool(ack_meaning)
            ok = proc.returncode == 0 and bool(marker) and matches
            print(json.dumps({"question": question, "reviews": reviews.strip().splitlines(),
                              "final": final, "exit_code": proc.returncode, "passed": ok}, ensure_ascii=False),
                  flush=True)
            if proc.returncode:
                print(proc.stderr, file=sys.stderr)
            passed = passed and ok
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
