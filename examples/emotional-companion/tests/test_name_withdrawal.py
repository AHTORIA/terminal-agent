"""Only an explicit, lasting request may retire the user's current form of address."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from langgraph.runtime import Runtime

from core.graph import PlannerContext, memory_node
from core.schema import AgentState, ChatMessage, ResponsePlan
from test_critic_routes import ScriptedModel, structured


class NameWithdrawalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.sqlite3"
        self.turn("setup", "以后请叫我青柚七号。", "青柚七号")

    def turn(self, key, text, proposed=None, *, user="one", extra=None, lookup=True, history=()):
        facts = [{"key": "preferred_name", "value": proposed}] if proposed else []
        facts.extend({"key": k, "value": v} for k, v in (extra or {}).items())
        reply = structured("MemoryProposal", {"facts": facts, "lookup_terms": ["preferred_name"] if lookup else []})
        model = ScriptedModel(messages=iter([reply]))
        state = AgentState(user_id=user, turn_id=key, user_input=text, chat_history=list(history),
                           plan=ResponsePlan(intent="称呼", tone="自然", steps=["回应"]))
        return memory_node(state, Runtime(context=PlannerContext(model, self.path)))

    def current(self, user="one"):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT value,source_turn_id FROM memory_facts "
                              "WHERE user_id=? AND key='preferred_name'", (user,)).fetchone()

    def test_a_bare_reply_requires_a_direct_question_about_the_users_name(self):
        ask = ChatMessage(role="assistant", content="欢迎回来。我该怎么称呼你？")
        other = ChatMessage(role="assistant", content="刚才你提到的小猫叫什么名字？")
        for i, (text, proposal, history) in enumerate((
            ("收到。", "收到", ()), ("有点累。", "有点累", ()),
            ("团团。", "团团", (other,)), ("风铃。", "风铃", (ask, other)),
            ("好。", "好", (ChatMessage(role="user", content="我该怎么称呼你？"),)),
        )):
            with self.subTest(text=text):
                self.turn(f"answer-{i}", text, proposal, history=history)
                self.assertEqual(self.current(), ("青柚七号", "setup"))
        self.turn("answer", "初雪。", "初雪", history=(ask,))
        self.assertEqual(self.current(), ("初雪", "answer"))
        self.turn("withdraw", "以后别叫我初雪了。")
        self.turn("ok", "收到。", "收到")
        self.assertIsNone(self.current())
        self.turn("first", "今天有点累。", "今天有点累", user="new")
        self.assertIsNone(self.current("new"))
        self.turn("bare", "晚安。以后回复简短一点。", "晚安", user="fresh",
                  extra={"reply_length": "以后回复简短一点"})
        self.assertIsNone(self.current("fresh"))
        self.turn("prompt", "小林。", "小林", user="fresh",
                  history=(ChatMessage(role="assistant", content="你希望我怎么称呼你？"),))
        self.assertEqual(self.current("fresh"), ("小林", "prompt"))

    def test_name_lookup_scope_is_a_clause_not_a_character_limit(self):
        long_question = "你之前在我每次结束晚班回到家休息的时候是怎么称呼我的？"
        found = self.turn("lookup", long_question, lookup=False)
        self.assertEqual([m.value for m in found["retrieved_memories"]], ["青柚七号"])
        other = self.turn("pet", "你以前怎么称呼我的猫？", lookup=False)
        self.assertEqual(other["retrieved_memories"], [])

    def test_withdrawal_drops_only_the_matching_active_preference(self):
        self.turn("setup", "以后请叫我青柚七号。", "青柚七号", user="other")
        change = self.turn("stop", "以后不要再叫我青柚七号了。只回收到。", "收",
                           extra={"nickname": "青柚七号"})
        self.assertEqual(change["extracted_memories"] + change["retrieved_memories"], [])
        self.assertIsNone(self.current())
        self.assertEqual(self.current("other"), ("青柚七号", "setup"))
        query = self.turn("new", "请用我平时的称呼向我问好。")
        self.assertEqual(query["retrieved_memories"], [])

    def test_one_turn_requests_and_reported_or_conditional_speech_keep_the_preference(self):
        for i, text in enumerate((
            "这轮先别叫我青柚七号。", "她说：“以后不要再叫我青柚七号了。”",
            "如果以后不要再叫我青柚七号了，你会怎么说？", "以后不要再叫我青柚七号了吗？",
            "以后不要再叫我青柚。", "以后不要再叫我青柚七号了，是真的吗？",
        )):
            with self.subTest(text=text):
                self.turn("setup", "以后叫我青柚七号。", "青柚七号", user=str(i))
                self.turn("question", text, "青柚七号" if "青柚七号" in text else "青柚", user=str(i))
                self.assertEqual(self.current(str(i)), ("青柚七号", "setup"))

    def test_requested_reply_is_not_a_name_even_when_the_model_picks_a_substring(self):
        for i, (text, proposal) in enumerate((("只回收到。", "收"), ("请只回复「好的」。", "好"),
                                              ("以后不要叫我阿明了。只说知道了。", "知道了"))):
            with self.subTest(text=text):
                self.turn("setup", "以后叫我青柚七号。", "青柚七号", user=str(i))
                self.turn("once", text, proposal, user=str(i))
                self.assertEqual(self.current(str(i)), ("青柚七号", "setup"))
        self.turn("named", "以后请叫我收到。只回收到。", "收到")
        self.assertEqual(self.current(), ("收到", "named"))

    def test_name_proposals_require_a_complete_self_reference(self):
        for i, (text, value) in enumerate((
            ("她说，今后请叫我鹿子。", "鹿子"), ("把‘叫我红云’翻译成英语。", "红云"),
            ("如果以后叫我夏天，你觉得怎么样？", "夏天"), ("以后叫我南瓜好不好？", "南瓜"),
            ("你以前叫我白云吗？", "白云"), ("她的猫叫阿月。", "阿月"),
            ("我叫他小马。", "小马"), ("我叫李小北。", "小北"),
            ("请仅回复OK。", "OK"), ("以后请叫我收到，只回收到。", "收"),
            ("叫我冬冬，改叫我春雨。", "冬冬"),
            ("有人写道：“您好，以后叫我红云。下周见。”", "红云"),
            ("请叫我未来，还是叫我希望？", "未来"), ("假如我姓王，请叫我小王。", "小王"),
        )):
            with self.subTest(text=text):
                self.turn(str(i), text, value)
                self.assertEqual(self.current(), ("青柚七号", "setup"))

    def test_self_introduction_and_separate_correction_still_work(self):
        for i, (text, value) in enumerate((
            ("我希望你以后都叫我小白。", "小白"),
            ("我叫李小北。", "李小北"), ("我的昵称是Forest。", "Forest"),
            ("以后请称呼我为‘小云’。", "小云"), ("对了，以后你可以叫我鹿角。", "鹿角"),
            ("这次先别喊我鹿角。以后就喊我南瓜吧。", "南瓜"),
            ("叫我冬冬，改叫我春雨。", "春雨"), ("Please call me Rose.", "Rose"),
        )):
            with self.subTest(text=text):
                self.turn(str(i), text, value)
                self.assertEqual(self.current(), (value, str(i)))

    def test_polite_withdrawal_retires_the_old_name_even_if_replacement_is_missing(self):
        for i, text in enumerate((
            "今后请不要再称呼我为青柚七号了。", "以后别喊我青柚七号了，谢谢。",
            "以后别再叫我‘青柚七号’了，好吗？", "以后别再叫我青柚七号了，改叫我津津。只回收到。",
        )):
            with self.subTest(text=text):
                user = str(i)
                self.turn("start", "以后叫我青柚七号。", "青柚七号", user=user)
                self.turn("stop", text, "收", user=user)
                self.assertIsNone(self.current(user))

    def test_quotes_mark_the_end_of_the_whole_name(self):
        self.turn("edit", "以后叫我知了。", "知了")
        self.turn("partial", "以后别叫我「知」了。")
        self.assertEqual(self.current(), ("知了", "edit"))
        self.turn("whole", "请你以后别再叫我「知了」了。")
        self.assertIsNone(self.current())

    def test_reply_directive_does_not_suppress_a_verified_historical_lookup(self):
        # With recent chat, the planner may already know the answer. The extractor
        # can then propose it as a new fact while providing no retrieval terms.
        for i, (text, proposed) in enumerate((
            ("我之前请你怎么称呼我？请只说出那个称呼。", "青柚七号"),
            ("还记得给我的昵称吗？请只说答案。", "青柚七号"),
            ("你之前怎么称呼我？", None),
        )):
            with self.subTest(text=text):
                result = self.turn(str(i), text, proposed, lookup=False)
                self.assertEqual(result["extracted_memories"], [])
                self.assertEqual([(r.value, r.source_turn_id) for r in result["retrieved_memories"]],
                                 [("青柚七号", "setup")])
        unverified = self.turn("unknown", "还记得给我的昵称吗？请只说答案。", "其他名字", lookup=False)
        self.assertEqual(unverified["extracted_memories"] + unverified["retrieved_memories"], [])

    def test_reply_fragment_in_unrelated_clause_is_not_enough_to_authorize_a_name(self):
        self.turn("overlap", "我收到一封信。只回收到。", "收")
        self.assertEqual(self.current(), ("青柚七号", "setup"))

    def test_explicit_no_write_and_an_unrelated_fact(self):
        self.turn("no-write", "以后别叫我青柚七号了。不要保存。", "青柚七号")
        self.assertEqual(self.current(), ("青柚七号", "setup"))
        update = self.turn("stop", "以后别叫我青柚七号了，只回收到。我的猫叫白雪。", "收",
                           extra={"pet_name": "白雪"})
        self.assertIsNone(self.current())
        self.assertEqual([m.value for m in update["extracted_memories"]], ["白雪"])

    def test_replacement_and_retry_keep_the_new_source(self):
        text = "以后别再叫我青柚七号了。叫我溪谷。我的猫叫白雪。"
        update = self.turn("edit", text, "溪谷", extra={"pet_name": "白雪"})
        self.assertEqual([m.value for m in update["extracted_memories"]], ["溪谷", "白雪"])
        self.assertEqual(self.current(), ("溪谷", "edit"))
        stop = "今后请不要再叫我溪谷了。"
        self.turn("stop", stop)
        self.assertIsNone(self.current())
        self.turn("again", "以后叫我溪谷。", "溪谷")
        self.turn("stop", stop)
        self.assertEqual(self.current(), ("溪谷", "again"))
