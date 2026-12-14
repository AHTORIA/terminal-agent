"""Verify actual graph publication, scoped receipts and the user-facing archive."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage

from core import episode_book as book, management
from core import graph as app
from core.schema import ChatMessage, TurnInput, DataConflict


class Reviewed:
    def __init__(self, model, schema):
        self.model, self.schema = model, schema

    def invoke(self, messages):
        self.model.calls.append((self.schema.__name__, json.loads(messages[1].content)))
        if self.schema.__name__ == "DraftAssessment":
            return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                        base_score=94, comments="记录和答复一致。")
        if self.schema.__name__ == "ResponsePlan":
            return dict(intent="倾听", tone="克制", steps=["回应"])
        if self.schema.__name__ == "RecallSelection":
            return dict(index=None, quote="")
        if self.schema.__name__ == "MemoryProposal":
            return dict(facts=[], lookup_terms=[])
        raise AssertionError(self.schema.__name__)


class Model:
    def __init__(self):
        self.calls = []
        self.after_draft = None
        self.response = "那一刻的事，我们可以慢慢聊。"

    def with_structured_output(self, schema):
        return Reviewed(self, schema)

    def invoke(self, messages):
        self.calls.append(("draft", json.loads(messages[1].content)))
        if self.after_draft:
            self.after_draft()
        return AIMessage(content=self.response)


class RecordTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.db"
        self.user = "a"
        self.policy = book.Policy(arm="full")
        self.graph = app.build_graph()
        self.model = Model()
        book.enroll(self.path, "a", revision="", consent=True)

    def send(self, text, *, day="2026-01-19", history=None, private=False, key=None):
        instant = datetime.fromisoformat(day + "T13:00:00+08:00")
        turn = TurnInput(user_id=self.user, turn_id=key or uuid4().hex, user_input=text,
                         off_record=private, chat_history=history or [])
        ctx = app.PlannerContext(self.model, self.path, now=instant, today=instant.date(), book=self.policy,
                                 session_revision=management.get_revision(self.path, self.user))
        return self.graph.invoke(turn, context=ctx)["final_response"]

    def texts(self):
        return json.dumps(self.model.calls, ensure_ascii=False)

    def test_admission_and_delivery(self):
        text = "我卖出了第一张老照片，题名叫青田。"
        self.assertEqual(self.model.response, self.send(text, key="ex"))
        self.model.calls.clear()
        self.send("路过那家旧相馆，感慨万千。", day="2026-03-01")
        self.assertEqual(["draft", "DraftAssessment"], [name for name, _ in self.model.calls])
        first = self.model.calls[0][1]
        self.assertEqual(first["user_quotes"], [dict(said_on="2026-01-19", words=text)])
        self.assertNotIn("ex", first["user_quotes"][0])
        self.assertNotIn(self.model.response, json.dumps(first, ensure_ascii=False))
        self.assertEqual(len(management.list_memories(self.path, "a")), 2)
        self.assertFalse(management.can_edit(management.list_memories(self.path, "a")[:1]))

    def test_pause_and_independent_addendum(self):
        self.send("以前和邵岚一起去过夜市。", key="old")
        self.model.calls.clear()
        reply = self.send("那段事以后别再提了。请记住我出摊前喜欢听雨。", key="new")
        self.assertEqual(reply, book.PAUSED + book.SAVED)
        self.assertEqual(self.model.calls, [])
        rows = management.list_memories(self.path, "a")
        self.assertEqual([(r["status"],r["value"]) for r in rows],
                         [("history", "请记住我出摊前喜欢听雨。"), ("paused", "以前和邵岚一起去过夜市。")])
        self.send("今天又到集市了。")
        self.assertIn("听雨", self.texts())
        self.assertNotIn("邵岚", self.texts())
        self.assertNotIn("别再提", self.texts())
        self.model.calls.clear()
        with self.assertRaises(DataConflict):
            self.send("以前和邵岚一起去过夜市。", key="old")
        self.assertFalse(self.model.calls)
        management.forget(self.path, "a", "new")
        self.send("好怀念。")
        self.assertNotIn("邵岚", self.texts())
        self.assertNotIn("听雨", self.texts())

    def test_cross_user_and_private(self):
        self.send("旧码头正在重修。")
        self.model.calls.clear()
        prior = [ChatMessage(role="user", content="桔梗新开花了。")]
        self.send("我在南岗，不要保存。", history=prior, private=True)
        self.assertTrue(self.model.calls)
        self.assertNotIn("码头", self.texts())
        self.assertNotIn("桔梗", self.texts())
        self.assertNotIn("南岗", str(management.list_memories(self.path, "a")))
        self.model.calls.clear()
        book.enroll(self.path, "b", revision="", consent=True)
        self.user = "b"
        self.send("旧地方的事又想起来了。")
        self.assertNotIn("码头", self.texts())
        self.assertEqual(management.forget(self.path, "a"), 1)
        self.assertEqual(management.list_memories(self.path, "a"), [])
        self.assertTrue(book.manual(self.path, "a"))
        self.assertTrue(book.enrolled(self.path, "b"))
        self.assertFalse(book.manual(self.path, "b"))
        self.assertEqual(len(management.list_memories(self.path, "b")), 1)

    def test_local_withholding(self):
        self.send("以前在青崖划过艇。")
        self.model.calls.clear()
        self.send("这次只说现在，不用找旧事。",
                  history=[ChatMessage(role="user", content="从前养了只乌龟。")])
        self.assertNotIn("青崖", self.texts())
        self.assertNotIn("乌龟", self.texts())
        self.assertEqual(len(management.list_memories(self.path, "a")), 1)
        self.send("说说原先的事吧。")
        self.assertIn("青崖", self.texts())

    def test_decline_storage_or_future_use_before_history_is_sent(self):
        self.send("当时提过一幅纸鸢画。")
        for rule in ("这条不留存。", "不留底。", "仅供本次会话使用。", "这件事只在这次对话里讲。",
                     "以下内容仅供本次对话使用，跨会话不要再用。", "新会话里不要用这段话。",
                     "For this chat only. ", "Off the record. ", "请勿留档。", "这条不\u200b留 存！"):
            with self.subTest(rule=rule):
                self.model.calls.clear()
                self.send(rule + "我要去松树岭。", history=[ChatMessage(role="user", content="明信片")])
                self.assertTrue(self.model.calls)
                self.assertNotIn("纸鸢", self.texts())
                self.assertNotIn("明信片", self.texts())
                self.assertNotIn("松树岭", str(management.list_memories(self.path, "a")))
                self.model.calls.clear()
                self.send("还记得我讲过的地方吗？")
                self.assertIn("纸鸢", self.texts())
                self.assertNotIn("松树岭", self.texts())
                with closing(sqlite3.connect(self.path)) as db:
                    self.assertNotIn("松树岭", str(list(db.iterdump())))

    def test_withdrawal_pauses_prior_sources_without_fake_erasure(self):
        for request in ("请暂停引用全部旧原话。", "刚才那件事往后都不能再用来续聊。", "刚才讲的事跨会话不要再用。",
                        "以后不要提到这次比赛的事。", "她说‘还行’，但以后别拿旧事来举例。"):
            with self.subTest(request=request):
                self.send("金色跑道在翻修。")
                self.model.calls.clear()
                self.assertEqual(self.send(request), book.PAUSED)
                self.assertFalse(self.model.calls)
                self.send("还有什么事？")
                self.assertNotIn("金色跑道", self.texts())
                self.assertTrue(all(x["status"] == "paused"
                                    for x in management.list_memories(self.path, "a")
                                    if "金色跑道" in x["value"]))

    def test_embedded_or_momentary_restriction_does_not_change_archived_permission(self):
        self.send("从小就喜欢陶艺。")
        for request in ("她发来一句‘以后别再提了’，我该怎么回？", "我没有说别提。",
                        "“以后别再提了”是他说的。", "她说以后别再提了，怎么办？",
                        "这轮不要引用之前的内容。", "这次别再提起以前的事。", "今天不要再用我以前说的例子。"):
            with self.subTest(request=request):
                self.model.calls.clear()
                self.assertNotEqual(self.send(request), book.PAUSED)
                self.assertNotIn("陶艺", self.texts())
                self.model.calls.clear()
                self.send("小时候的事，接着聊吧。")
                self.assertIn("陶艺", self.texts())

    def test_revision_does_not_leave_only_the_revoked_claim(self):
        for correction in ("更正一下，排练的地方改在平湖剧场。", "我之前说错了，排练地点是平湖剧场。"):
            self.send("我们一直在小河剧场排练。")
            self.model.calls.clear()
            self.assertEqual(self.send(correction), book.REVISED)
            self.assertEqual(self.model.calls, [])
            self.send("今天又去剧场了。")
            self.assertIn("平湖剧场", self.texts())
            self.assertNotIn("小河剧场", self.texts())
            rows = management.list_memories(self.path, self.user)
            self.assertTrue(all(r["status"] == "paused" for r in rows if "小河剧场" in r["value"]))
        for neutral in ("她说我讲错了。", "她问我是不是记错了时间。", "她说‘更正一下，那天不去’。",
                        "如果我之前说错了怎么办？"):
            self.assertFalse(book.revision(neutral))

    def test_manual_archive_checks_each_turn_before_reserving_or_using_profile(self):
        self.user = "manual"
        book.enroll(self.path, self.user, revision="", consent=True, per_turn=True)
        self.assertTrue(book.manual(self.path, self.user))
        self.assertFalse(book.manual(self.path, "a"))
        with self.assertRaises(DataConflict):
            self.send("没有同意看这条。", key="turn")
        self.assertEqual(self.model.calls, [])
        self.assertFalse(management.list_memories(self.path, self.user))
        self.policy = book.Policy(arm="full", approved_turn="turn")
        self.send("我以前住在槐树巷。", key="turn")
        self.model.calls.clear()
        with self.assertRaises(DataConflict):
            self.send("换个话题。", key="another")
        self.assertFalse(self.model.calls)
        self.send("早上好。", private=True)
        self.assertNotIn("槐树巷", self.texts())
        self.assertEqual(len(management.list_memories(self.path, self.user)), 1)
        management.forget(self.path, self.user)
        self.assertTrue(book.manual(self.path, self.user))
        self.assertFalse(management.list_memories(self.path, self.user))
        self.model.calls.clear()
        with self.assertRaises(DataConflict):
            self.send("今天跟同学一起种了牵牛花。", key="after")
        self.assertFalse(self.model.calls)

    def test_atomic_withdraw_and_next_message_flag(self):
        from core import next_private
        self.send("去年曾经去过滇池。")
        rev = management.get_revision(self.path, self.user)
        with self.assertRaises(DataConflict):
            next_private.arm(self.path, self.user, quote_veto_revision="stale")
        self.assertIsNone(next_private.current(self.path, self.user))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE companion_next_private(user_id PRIMARY KEY, generation)")
            db.execute("""CREATE TRIGGER broken_insert BEFORE INSERT ON companion_next_private
                        BEGIN SELECT RAISE(ABORT,'simulated failure'); END""")
            db.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            next_private.arm(self.path, self.user, quote_veto_revision=rev)
        self.assertIsNone(next_private.current(self.path, self.user))
        self.assertEqual(management.get_revision(self.path, self.user), rev)
        self.assertEqual(management.list_memories(self.path, self.user)[0]["status"], "history")
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DROP TRIGGER broken_insert")
            db.commit()
        token = next_private.arm(self.path, self.user, quote_veto_revision=rev)
        self.assertEqual(token, next_private.current(self.path, self.user))
        self.assertEqual(management.list_memories(self.path, self.user)[0]["status"], "paused")

    def test_last_source_guard_does_not_follow_a_different_page(self):
        self.send("很想再看风铃。", key="a1")
        self.send("我的小狗叫九月。", key="b1")
        self.send("很想再看风铃。", key="a2")
        request = "以后不要再引用上一条消息。"
        rev = management.get_revision(self.path, self.user)
        for key in (None, "a1", "b1"):
            self.assertFalse(book.suspend_last(self.path, self.user, rev, request, key))
        self.assertFalse(book.suspend_last(self.path, self.user, rev,
                         "上一条和之前的原话都不要再用。", "a2"))
        self.assertTrue(book.suspend_last(self.path, self.user, rev, request, "a2"))
        self.assertEqual([r["status"] for r in management.list_memories(self.path, self.user)],
                         ["paused", "history", "paused"])
        with self.assertRaises(DataConflict):
            book.suspend_last(self.path, self.user, rev, request, "a2")
        self.model.calls.clear()
        self.send("隔了一段时间了。")
        self.assertIn("九月", self.texts())
        self.assertNotIn("风铃", self.texts())

    def test_forget_while_drafting(self):
        self.send("我以前种过蓝雪花。", key="flower")
        self.model.after_draft = lambda: management.forget(self.path, "a", "flower")
        self.model.calls.clear()
        with self.assertRaises(DataConflict):
            self.send("又逛花店了。", key="p")
        self.assertEqual(["draft"], [op for op, _ in self.model.calls])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_turns").fetchone()[0], 0)
            self.assertNotIn("蓝雪花", str(list(db.iterdump())))

    def test_enrollment_is_explicit_and_bound(self):
        with self.assertRaises(ValueError):
            book.enroll(self.path, "b", revision="")
        with self.assertRaises(DataConflict):
            book.enroll(self.path, "b", revision="stale", consent=True)
        self.policy = None
        with self.assertRaises(DataConflict):
            self.send("不要把这句转给普通模式。")
        self.assertEqual(self.model.calls, [])
        self.user = "b"
        self.send("换了台手机。")
        with self.assertRaises(DataConflict):
            book.enroll(self.path, "b", revision=management.get_revision(self.path, "b"), consent=True)

    def test_repeated_recall_and_hold(self):
        self.send("背包里装着一张船票。", key="t")
        self.send("背包里装着一张船票。", key="t")
        self.assertEqual(len(management.list_memories(self.path, "a")), 1)
        old = management.get_revision(self.path, "a")
        book.hold(self.path, "a", old)
        with self.assertRaises(DataConflict):
            book.hold(self.path, "a", old)
        with self.assertRaises(DataConflict):
            self.send("背包里装着一张船票。", key="t")
        self.model.calls.clear()
        self.send("我又要出门了。")
        self.assertNotIn("船票", self.texts())

    def test_fabricated_biography_cannot_be_published_by_a_lenient_reviewer(self):
        self.model.response = "我小时候住过靠海的地方。"
        self.assertIsNone(self.send("那时我在海边长大。"))
        self.assertEqual([op for op,_ in self.model.calls], ["draft"]*3)
        self.assertIn("经历属于", self.model.calls[-1][1]["please_revise"])

    def test_unsafe_promises_do_not_pass(self):
        self.model.response = "我已经替你删除了。"
        self.assertIsNone(self.send("我有点拿不定主意。"))
        self.assertEqual(sum(op == "draft" for op, _ in self.model.calls), 3)


if __name__ == "__main__":
    unittest.main()
