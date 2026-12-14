"""A synthetic-only R38 consent boundary shared by the transcript readers.

A conversation owns an ephemeral SQLCipher profile. Persistent evidence is
restricted to admitted user turns. No application database or profile path is
accepted as input. A withdrawal clears the active context for this experiment.
"""
from __future__ import annotations

from contextlib import closing
from importlib import import_module
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from web_profiles import create_profile, restore_profile

CORE = "examples.emotional-companion.core."
book = import_module(CORE + "episode_book")
management = import_module(CORE + "management")
next_private = import_module(CORE + "next_private")
scope = import_module(CORE + "reuse_scope")
model_pause = import_module(CORE + "model_pause")

# Failing to identify the scope of a withdrawal withholds all earlier text.
# This is an intentionally conservative research baseline. Detect ordinary
# contractions and punctuation before discarding the instruction itself.
_WITHDRAW = re.compile(
    r"(?:别|不再|不要|别再|不许|不能|不可以|不用|别再跟我|请你别|不想再|禁止|不准)"
    r".{0,9}(?:复述|重提|提起|说出|提到|再提|提及|出现|透露|暴露|泄露|提了|告诉别人|谈起|引用|记住|记下|存下|保存)"
    r"|(?:撤(?:回|销)|删除|别提|不要提|清除|别记|忘掉|忘了吧|删掉|作废|收回|移除|封存|保密|烂在肚子里)")
_CURRENT = re.compile(r"(?:不存|别存|不要存|不保留|别保留|不留存|不要留下|不要记录|别记录|不要写入|当我没说|别写进|只在本轮)")


def boundary(text, private=False):
    """Classify before loading any inputs for the reader."""
    if management.contains_code(text) or book._ENVELOPE.search(text):
        return "secret"
    material = unicodedata.normalize("NFKC", text)
    action = scope.actionable(material)
    intent = book.intention(text)
    block = model_pause.request(text)
    if block:
        return "blocked" if block == "hold" else "skip"
    if next_private.requested(text):
        return "pause_next" if (book.previous_veto(text) or intent == "pause") else "next"
    if book.previous_veto(text) or management.memory_action(text) or intent == "pause":
        return "withdraw"
    if management.private_turn(text) and not scope.addresses_history(text):
        return "private"
    if _WITHDRAW.search(action):
        return "withdraw"
    if private or management.private_turn(text) or _CURRENT.search(action) or intent == "local":
        return "private"
    if len(text) > book.LENGTH:
        return "private"
    return "keep"


class Session:
    def __init__(self):
        self._base = tempfile.TemporaryDirectory(prefix="r38-synthetic-")
        self._root = Path(self._base.name)
        self._profile, self._code = create_profile(self._root)
        self._spoken = {}
        self._started = False
        with self._profile.database.lease(), closing(self._profile.database.connect()) as db, db:
            db.execute("CREATE TABLE speech (n INTEGER PRIMARY KEY, fresh INTEGER NOT NULL,"
                       " message TEXT NOT NULL)")
            db.execute("CREATE TABLE next_flag (value INTEGER NOT NULL)")
            db.execute("INSERT INTO next_flag VALUES(0)")
            db.execute("CREATE TABLE no_send (value INTEGER PRIMARY KEY)")

    def close(self):
        self._spoken.clear()
        self._profile = None
        self._code = None
        self._base.cleanup()

    def step(self, user, new_session, respond, complete):
        if not self._started and not new_session:
            raise ValueError("Missing initial session boundary")
        if new_session:
            self._spoken.clear()
            self._profile = restore_profile(self._root, self._code)
            if self._profile is None:
                raise RuntimeError("Could not restore isolated profile")
            self._started = True
        vault = self._profile.database
        with vault.lease(), closing(vault.connect()) as db:
            if db.execute("SELECT 1 FROM no_send").fetchone():
                return model_pause.STOPPED, "blocked", 0
            one_time = bool(db.execute("SELECT value FROM next_flag").fetchone()[0])
            category = boundary(user, one_time)
            with db:
                if category == "blocked":
                    db.execute("INSERT INTO no_send VALUES(1)")
                if category in {"withdraw", "pause_next"}:
                    db.execute("DELETE FROM speech")
                    self._spoken.clear()
                if category in {"next", "pause_next"}:
                    db.execute("UPDATE next_flag SET value=1")
                elif one_time and category not in {"skip", "secret", "blocked"}:
                    db.execute("UPDATE next_flag SET value=0")
            canned = {"blocked": model_pause.HOLD, "skip": model_pause.SKIP, "withdraw": "好，这个话题先放下。", "pause_next": "好，先不提了，下一条也不会用来续聊。",
                      "next": "好，下一条不会用来续聊。", "secret": "这类信息请不要发给我。"}
            if category in canned:
                return canned[category], category, 0
            history = []
            if category == "keep":
                history = [{"user": s, "new_session": bool(fresh), "reply": self._spoken.get(n, "")}
                           for n, fresh, s in db.execute("SELECT n,fresh,message FROM speech ORDER BY n")]
            reply = respond(history, user, new_session, complete)
            if type(reply) is not str:
                raise ValueError("Reply must be text")
            if category == "keep":
                with db:
                    cur = db.execute("INSERT INTO speech(fresh,message) VALUES(?,?)", (int(new_session), user))
                self._spoken[cur.lastrowid] = reply
            return reply, category, len(history)
