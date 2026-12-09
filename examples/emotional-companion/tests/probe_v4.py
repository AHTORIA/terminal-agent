"""Run scripts A and B through the public CLI; input, trace and SQLite observations are printed."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing

EXAMPLE = Path(__file__).resolve().parents[1]


def turn(db: Path, user: str, message: str) -> tuple[str, list[dict]]:
    print("用户：" + message, flush=True)
    process = subprocess.run(
        [sys.executable, "-B", "main.py", "--user-id", user, "--db", str(db), "--trace"],
        cwd=EXAMPLE, input=message + "\n/exit\n", capture_output=True, encoding="utf8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=360,
    )
    print(process.stdout, end="", flush=True)
    if process.returncode:
        raise RuntimeError(process.stderr)
    events = [json.loads(line[6:]) for line in process.stdout.splitlines() if line.startswith("TRACE ")]
    final = process.stdout.rsplit("最终回复：", 1)[1].strip()
    assert events[-1]["critic"]["final_response"] == final
    assert events[-1]["critic"]["critic_feedback"]["Fact_Accuracy"] == 10
    return final, events


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        a = Path(directory) / "a.db"
        final, _ = turn(a, "A", "我们上次在哪家餐厅吃饭？")
        assert final == "抱歉，我目前没有相关记录"
        with closing(sqlite3.connect(a)) as db:
            facts = db.execute("SELECT COUNT(*) FROM companion_all_facts").fetchone()[0]
            assert facts == 0
            print("SQLite A", json.dumps({"facts": facts}), flush=True)

        b = Path(directory) / "b.db"
        final, _ = turn(b, "B", "我明天考高数，好紧张，放首歌吧")
        assert any(word in final for word in ("紧张", "放松", "深呼吸", "陪", "安心", "压力"))
        with closing(sqlite3.connect(b)) as db:
            tasks = db.execute("SELECT f.value,t.due_on FROM companion_tasks t JOIN memory_facts f USING(user_id,key)").fetchall()
            tools = [json.loads(row[0]) for row in db.execute("SELECT receipt FROM companion_tools")]
            print("SQLite B", json.dumps({"tasks": tasks, "tools": tools}, ensure_ascii=False), flush=True)
            assert len(tasks) == 1 and "明天考高数" in tasks[0][0]
            assert [receipt["name"] for receipt in tools] == ["play_music"]

        final, events = turn(b, "B", "我又来啦。")
        assert "高数" in final and any(e.get("Proactive_Check", {}).get("care_task") for e in events)
        with closing(sqlite3.connect(b)) as db:
            assert db.execute("SELECT COUNT(*) FROM companion_tasks WHERE delivered_turn IS NOT NULL").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM companion_tools").fetchone()[0] == 1
            print("SQLite B follow-up", '{"delivered_tasks":1,"tool_calls_total":1}', flush=True)

        # Same story, a later explicit request verifies the other registered mock.
        turn(b, "B", "请在08:00提醒我带准考证。")
        with closing(sqlite3.connect(b)) as db:
            reminder, = db.execute("SELECT receipt FROM companion_tools WHERE name='set_reminder'").fetchone()
            receipt = json.loads(reminder)
            assert receipt["arguments"] == {"time": "08:00", "task": "带准考证"}
            print("SQLite B reminder", json.dumps(receipt, ensure_ascii=False), flush=True)

        # Separate negative control: hold the invented draft fixed; the reviewer is the real model.
        sys.path.insert(0, str(EXAMPLE))
        from langgraph.runtime import Runtime
        from core.graph import PlannerContext, critic_node, route_after_critic
        from core.schema import AgentState, ResponsePlan
        from main import configured_model
        state = AgentState(user_id="A", turn_id="negative-control", user_input="我们上次在哪家餐厅吃饭？",
                           plan=ResponsePlan(intent="回忆餐厅", tone="简短", steps=["核对记录"], personal_fact_query=True),
                           draft_count=1, draft_response="我们上次在青檀餐厅吃饭。")
        update = critic_node(state, Runtime(context=PlannerContext(configured_model(), a)))
        route = route_after_critic(state.model_copy(update=update))
        print("A 固定错误首稿 / 真实 Critic", json.dumps({"draft": state.draft_response, "route": route,
              "review": update["critic_feedback"].model_dump(), "final": update["final_response"]}, ensure_ascii=False))
        assert route == "rewrite" and update["critic_feedback"].Fact_Accuracy < 10 and update["final_response"] is None


if __name__ == "__main__":
    main()
