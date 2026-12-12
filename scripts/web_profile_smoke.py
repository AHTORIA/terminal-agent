"""Optional local Qwen / Streamlit integration probe using a disposable synthetic profile."""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in list(os.environ):
    if key.upper().startswith(("OPENAI_", "LANGSMITH_", "LANGCHAIN_", "ECHO_", "STREAMLIT_")):
        del os.environ[key]
os.environ.update(NO_PROXY="127.0.0.1,localhost", OPENAI_MODEL="echo-qwen",
                  OPENAI_BASE_URL="http://127.0.0.1:18776/v1", ECHO_PROFILES="1", ECHO_DEEP_AUDIT="0")

from streamlit.testing.v1 import AppTest
import app


def page():
    instance = AppTest.from_file(app.__file__, default_timeout=160).run()
    assert not instance.exception
    return instance


def ask(instance, text):
    instance.chat_input[0].set_value(text).run()
    assert not instance.exception and not instance.session_state["failure"]
    return instance.session_state["history"][-1].content


def trial():
    first = page()
    first.checkbox(key="consent_0").check().run()
    first.button(key="profile_create").click().run()
    code = first.code[0].value
    first.button(key="profile_ack").click().run()
    profile = first.session_state["profile"]
    response = ask(first, "我的昵称是秋栗，以后请叫我秋栗。")
    stored = app.management.list_memories(profile.database, profile.user_id)
    first.button(key="profile_lock").click().run()
    second = page()
    second.text_input[0].input(code)
    next(b for b in second.button if b.label == "恢复档案").click().run()
    assert second.session_state["profile"] == profile
    assert not second.session_state["history"]
    remembered = ask(second, "你还记得我之前告诉你的昵称是什么吗？")
    trace = [(node, message) for _, node, message in second.session_state["events"]]
    second.toggle(key="inspect_1").set_value(True).run()
    second.checkbox(key="confirm_clear_1").check().run()
    second.button(key="clear_memory").click().run()
    assert not app.management.list_memories(profile.database, profile.user_id)
    after = ask(second, "我之前的昵称是什么？")
    result = dict(initial=response, stored=stored, recall=remembered, recall_events=trace, after_deletion=after,
                  recalled="秋栗" in remembered, absent="秋栗" not in after)
    print(json.dumps(result, ensure_ascii=False))
    assert result["recalled"] and result["absent"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch, patch.object(app.st, "secrets", {}):
        os.environ["ECHO_PROFILE_DIR"] = scratch
        trial()
