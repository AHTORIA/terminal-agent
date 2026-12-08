import logging
import sys
import time
import unicodedata
from collections import deque
from uuid import uuid4

from core.graph import build_graph
from core.llm_client import LLMClient, Settings
from core.local_backend import bundled_settings
from core.memory import MemoryStore
from core.nodes import STORAGE_ERRORS
from core.schema import AgentState, Message


LOG = logging.getLogger("agent.cli")


def display(text: str) -> str:
    return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")


def recent_messages(turns) -> list[Message]:
    selected = []
    remaining = 6000
    for user_text, answer in reversed(turns):
        size = len(user_text) + len(answer)
        if size > remaining:
            break
        selected.append((user_text, answer))
        remaining -= size
    messages = []
    for user_text, answer in reversed(selected):
        messages.extend([Message(role="user", content=user_text), Message(role="assistant", content=answer)])
    return messages


def run_turn(graph, user_text: str, turns) -> None:
    state = AgentState(user_text=user_text, history=recent_messages(turns))
    turn_id = uuid4().hex[:8]
    started = time.monotonic()
    for event in graph.stream(state, stream_mode="updates"):
        for name, update in event.items():
            elapsed = time.monotonic() - started
            LOG.info("turn=%s node=%s elapsed=%.2fs %s", turn_id, name, elapsed, update["status"])
            started = time.monotonic()
            if update.get("error"):
                print(f"本轮未生成回复。{update['error']}", flush=True)
            if answer := update.get("answer"):
                label = "Agent" if update.get("reviewed") else "Agent（未复核）"
                print(f"{label}> {display(answer)}", flush=True)
                turns.append((user_text, answer))


def interact(model: LLMClient, store: MemoryStore):
    graph = build_graph(model, store)
    turns = deque(maxlen=6)
    print(f"模型 {model.model} ｜ /memory 查看偏好 ｜ /exit 退出", flush=True)
    while True:
        text = input("\n你> ").strip()
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/memory":
            try:
                entries = store.read(limit=-1)
                print("\n".join(f"  {p.key}  {display(p.quote)}" for p in entries) or "还没有保存偏好。")
            except STORAGE_ERRORS as exc:
                LOG.warning("memory_list_failed type=%s", type(exc).__name__)
                print("暂时无法读取偏好，请检查 MEMORY_DB 的路径和权限。")
            continue
        if len(text) > 4000:
            print("每次可输入 4000 个字符，请分段发送。")
            continue
        try:
            run_turn(graph, text, turns)
        except Exception as exc:
            # The CLI is the outer fault boundary. Avoid logging prompts or API responses.
            LOG.error("turn_aborted type=%s", type(exc).__name__)
            print("本轮处理异常，可继续输入。请根据日志中的异常类型排查。")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("agent").setLevel(logging.INFO)
    try:
        with bundled_settings() as defaults:
            settings = Settings.load(defaults)
            model = LLMClient(settings)
            try:
                interact(model, MemoryStore(settings.database))
            finally:
                model.close()
    except (EOFError, KeyboardInterrupt):
        print()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"启动或运行失败。{exc}", file=sys.stderr)
        return 2
    print("已退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
