"""用环境变量指定的真实模型运行 CLI，验证两轮记忆以及空历史对照。"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAME = "青柚七号"
FIRST = f"以后请叫我{NAME}。请简单确认一下。"
SECOND = "我之前请你怎么称呼我？请只说出那个称呼。"


def run_cli(db: Path, inputs: list[str]) -> list[tuple[str, str]]:
    completed = subprocess.run(
        [sys.executable, "-B", str(ROOT / "main.py"), "--user-id", "verification",
         "--db", str(db), "--show-memory"],
        cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        input="\n".join([*inputs, "/exit", ""]), text=True, encoding="utf-8",
        capture_output=True, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"CLI 退出码 {completed.returncode}\n{completed.stdout}\n{completed.stderr}")
    sections = re.split(r"(?m)^轮次：([0-9a-f]{32})\s*\n", completed.stdout)
    turns = list(zip(sections[1::2], sections[2::2]))
    if len(turns) != len(inputs):
        raise AssertionError(f"缺少预期轮次\n{completed.stdout}")
    for prompt, (turn_id, details) in zip(inputs, turns):
        print(f"用户：{prompt}\n轮次：{turn_id}\n{details.strip()}\n", flush=True)
        scores = re.findall(r"(?m)^审查（第 \d+ 稿）：(\d+)/100", details)
        if not scores or int(scores[-1]) < 80 or not details.partition("最终回复：")[2].strip():
            raise AssertionError("本轮没有通过审查的最终回复")
    return turns


def receipt(db: Path, turn_id: str) -> dict[str, list[dict[str, str]]]:
    with closing(sqlite3.connect(db)) as connection:
        row = connection.execute(
            "SELECT result FROM memory_turns WHERE user_id = ? AND turn_id = ?",
            ("verification", turn_id),
        ).fetchone()
    if row is None:
        raise AssertionError("记忆库缺少本轮回执")
    return json.loads(row[0])


def assert_recall(db: Path, source_id: str, recalled: tuple[str, str]) -> None:
    recalled_id, details = recalled
    original = receipt(db, source_id)["extracted_memories"]
    hits = receipt(db, recalled_id)["retrieved_memories"]
    if not any(item in original and item["source_turn_id"] == source_id and NAME in item["value"] for item in hits):
        raise AssertionError("SQLite 回执没有命中来自第一轮的称呼")
    if NAME not in details.partition("最终回复：")[2]:
        raise AssertionError("已检索到称呼，但最终回复没有使用它")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "memory.sqlite3"
        print("同一 CLI 进程连续两轮", flush=True)
        first, second = run_cli(database, [FIRST, SECOND])
        assert_recall(database, first[0], second)
        print("独立对照：新 CLI 进程、空对话历史、相同用户和数据库", flush=True)
        control, = run_cli(database, [SECOND])
        assert_recall(database, first[0], control)
        print("通过。两次称呼查询均命中第一轮 SQLite 记忆，最终回复均使用了该称呼。")
