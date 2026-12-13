
"""Regression tests for scope, ownership, deletion and replay through the real graph."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from itertools import count, product
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from core import graph, management, setting_language, settings, support
from core.schema import ChatMessage, DataConflict, ResponsePlan, TurnInput

START = datetime.fromisoformat("2028-02-29T12:17:08+08:00")
PLAN = ResponsePlan(intent="交流", tone="温和", steps=["回应"], care_scope="open_chat")


class Fixed:
    def __init__(self, facts=(), *, reply="我在听。", after=None):
        self.facts = facts
        self.seen = []
        self.reply = reply
        self.after = after

    def with_structured_output(self, schema):
        def respond(messages):
            self.seen.append((schema.__name__, json.loads(messages[-1].content)))
            return {
                "ResponsePlan": PLAN.model_dump(),
                "MemoryProposal": dict(facts=[dict(key=k, value=v) for k, v in self.facts], lookup_terms=[]),
                "DraftAssessment": dict(base_score=100, Fact_Accuracy=10, fact_claims=[],
                                        max_characters=None, comments="可以"),
            }[schema.__name__]
        return SimpleNamespace(invoke=respond)

    def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        self.seen.append(("writer", payload))
        self.seen.append(("policy", messages[0].content))
        if self.after:
            self.after()
        return AIMessage(content=self.reply)


class Speech(unittest.TestCase):
    def test_objections_and_speaker(self):
        controls = ["以后请叫我青砚", "以后请回复简短一些", "以后请主动问候我",
                    "以后别主动问我", "以后请给我建议", "以后请听我说"]
        templates = [
            "我的邻居曾说过：“{}。”这是她的话。", "老师给了我一张纸：“要求：\n{}\n”请分析这段。",
            "课本里这样写：\n{}。\n请问这句话表达什么？", "转发外甥写给同学的话，{}，仅供参考。",
            "我不同意这样做：{}。", "我没有要求你这样做：{}。", "等我准备好了再说，{}。",
            "这是一个例子。{}。不要照做。", "“{}”", "“{}”，但请不要更改我的设置。",
            "{}，这句只是玩笑，别当作我的设置。", "请翻译成英文：\n{}。",
            "{}，我只是在复述别人的原话。", "{}？我只是问问，不是要求保存。",
            "{}。我没有让你记住，这里不用做任何修改。", "这一次，{}。"]
        for c in controls:
            self.assertEqual(setting_language.interpret(c, START)[0].scope, "base", c)
        for c, t in product(controls, templates):
            text = t.format(c)
            self.assertFalse(any(o.scope in ("timed", "base", "clear", "undo")
                                 for o in setting_language.interpret(text, START)), text)

    def test_object_is_not_an_instruction(self):
        for text in ("以后叫我带伞。", "以后叫我洗碗。", "以后叫我吃饭。", "她说我漂亮。", "你叫我什么？",
                     "我没有说要取消之前的主动问候设置。", "别让他叫我哥哥。", "我哥哥叫小溪。"):
            self.assertFalse(setting_language.interpret(text, START), text)
        got, = setting_language.interpret("同事说“以后叫我芋头”，我自己希望以后叫我‘芋圆’。", START)
        self.assertEqual((got.slot, got.scope, got.value), ("name", "base", "芋圆"))

    def test_indirect_commands_never_create_or_change_settings(self):
        requests = ("以后请叫我雨松","长期希望你主动问候我","今后别再给我建议",
                    "往后回复简短一点","请把称呼设置清除","取消主动问候设置")
        frames = ("朋友劝我，{}","他给机器人留言，{}","她的希望是，{}","我姐说，{}",
                  "你以前说过，{}","我曾经要求，{}","老师写道，{}","书上举例，{}",
                  "我不确认，{}","如果哪天有需要，{}","我的建议是别人可以这么说，{}",
                  "我不想这么做，{}","便签内容：{}","{}。这是我弟写的话。","{}，这是朋友的请求。",
                  "{}，这是台词。","{}，我在练习发音。","{}，这一句给我翻译一下。",
                  "{}，我只是想问这样说行不行。","{}，不是真的要求。","{}吗？","{}？","{}。请先不要执行。")
        for req,frame in product(requests,frames):
            message=frame.format(req)
            self.assertFalse(any(c.scope in {"base","timed","clear","undo"} for c in
                                 setting_language.interpret(message,START)),message)

    def test_distinguish_scope_denial_from_storage_denial(self):
        for text in ("不要主动问我的近况，给我记着。","请别给方案，请存下来。",
                     "不要主动来问候我，帮我长期记住。"):
            self.assertFalse(management.private_turn(text),text)
        for text in ("请不要，给我记着。","别把那件事，给我记着。",
                     "不要主动问我的近况，给我记着。还有别保存这条。",
                     "不允许你主动问候我，这事不要存下来。",
                     "别给方案，请存下来，千万不要记录这条对话。"):
            self.assertTrue(management.private_turn(text),text)

    def test_first_step_is_not_full_day_authorization(self):
        for text in ("今天先听我说。","今天请先帮我出主意。","今日先给我一个建议。"):
            one,=setting_language.interpret(text,START)
            self.assertEqual(one.scope,"turn")
        for text in ("今天都请听我说。","今天剩下的时间先听我说。","今明两天先给我建议。"):
            one,=setting_language.interpret(text,START)
            self.assertEqual(one.scope,"timed")

    def test_pause_does_not_confer_permission(self):
        for t,p in product(("15分钟内", "今明两天", "接下来半小时", "今天", "两个小时内"),
                           ("请暂时别主动问候我", "你暂时不要主动追问我", "请暂时别主动来问我的近况")):
            text = t + "，" + p
            changes = setting_language.interpret(text,START)
            self.assertEqual([(c.value,c.scope) for c in changes], [("deny","timed")], text)
        for prompt in ("这是他的例子，暂时别主动问候我。",
                       "请翻译：暂时别主动跟进我。", "我不希望他来问我近况。",
                       "我没有说今天不希望你主动问我近况。", "暂时别让他主动问候我。"):
            self.assertEqual(setting_language.interpret(prompt,START), [], prompt)

    def test_exact_deadlines(self):
        tests = [("今天", "2028-03-01T00:00:00+08:00"), ("今明两天", "2028-03-02T00:00:00+08:00"),
                 ("接下来2小时", "2028-02-29T14:17:08+08:00"), ("到今天18:45", "2028-02-29T18:45:00+08:00"),
                 ("今晚八点之前", "2028-02-29T20:00:00+08:00")]
        for form, expected in tests:
            with self.subTest(form=form):
                op, = setting_language.interpret(form + "请叫我西风。", START)
                self.assertEqual(op.scope, "timed")
                self.assertEqual(op.until.isoformat(), expected)
        for text in ("到今天09:30，请叫我蓝蓝", "下周开始，以后请主动问问我的近况。",
                     "到今天28:92，先听我说。", "未来100小时后请叫我小风。"):
            with self.subTest(text=text):
                self.assertFalse(any(c.scope in {"base","timed"} for c in setting_language.interpret(text, START)))
        with self.assertRaises(ValueError):
            settings.moment(now=START.replace(tzinfo=None))


class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = graph.build_graph()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"profile.sqlite3"
        self.ids = count()

    def turn(self, text, now=START, *, tid=None, uid="A", model=None, history=(), private=False):
        model = model or Fixed()
        turn = TurnInput(user_id=uid, turn_id=tid or f"k{next(self.ids)}", user_input=text,
                         chat_history=list(history), off_record=private)
        ctx = graph.PlannerContext(model=model, memory_db=self.path, now=now,
                                   session_revision=management.get_revision(self.path, uid))
        self.prefs = None
        self.reply = None
        for item in self.app.stream(turn, context=ctx, stream_mode="updates"):
            if "memory" in item:
                self.prefs = item["memory"].get("settings")
            if "critic" in item:
                self.reply = item["critic"]["final_response"]
        self.assertIsNotNone(self.reply, (text, dict(model.seen).get('policy', '')[-100:]))
        self.model = model
        return self.prefs.active if self.prefs else {}

    def sql(self, query, args=()):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(query, args).fetchall()

    def test_pause_supersedes_permission_then_expires_or_is_withdrawn(self):
        for day, early in enumerate((True, False)):
            at = START + timedelta(days=day)
            permit = {"care":"allow"}
            self.assertEqual(self.turn("我今天允许你主动来问问我近况。", at), permit)
            at += timedelta(minutes=7)
            self.assertEqual(self.turn("接下来的一个小时，暂时别主动追问我。", at), {"care":"deny"})
            self.assertEqual(self.turn("在吗？", at + timedelta(minutes=30)), {"care":"deny"})
            if early:
                self.assertEqual(self.turn("取消这一小时的限制，恢复今天原来的关怀许可。",
                                           at + timedelta(minutes=31)), permit)
            else:
                self.assertEqual(self.turn("嗯。", at + timedelta(minutes=59, seconds=59)), {"care":"deny"})
            self.assertEqual(self.turn("回来了。", at + timedelta(hours=1)), permit)
            self.assertEqual(self.turn("新的一天。", at + timedelta(days=1, hours=-7)), {})

    def test_layers_reopen_and_no_retroactive_restore(self):
        self.assertEqual(self.turn("以后叫我小陆。"), {"name":"小陆"})
        self.assertEqual(self.turn("今明两天叫我阿七。"), {"name":"阿七"})
        self.assertEqual(self.turn("接下来2小时叫我小苏。"), {"name":"小苏"})
        self.assertEqual(self.turn("这次请叫我春山。"), {"name":"春山"})
        self.assertEqual(self.turn("在吗？", START + timedelta(hours=1)), {"name":"小苏"})
        self.assertEqual(self.turn("在呀。", START + timedelta(hours=2)), {"name":"阿七"})
        self.assertEqual(self.turn("以后叫我小梅。", START + timedelta(hours=3)), {"name":"阿七"})
        self.assertEqual(self.turn("换天了。", START + timedelta(days=2)), {"name":"小梅"})
        self.assertEqual(self.turn("又回来啦。", START + timedelta(hours=1)), {})
        self.assertFalse(self.sql("SELECT id FROM companion_settings WHERE until_at IS NOT NULL"))

    def test_once_name_not_persisted_even_via_overlapping_model_span(self):
        for name, text, clause in [("紫薯", "就这条叫我紫薯，我最近睡得很差。", "就这条叫我紫薯，我最近睡得很差"),
                                   ("绒羽", "今天临时叫我绒羽，我喜欢绘画。", "绒羽，我喜欢绘画"),
                                   ("珍珠", "今晚八点之前叫我珍珠。", "珍珠")]:
            self.turn(text, model=Fixed([("misc_quote", clause)]))
            self.assertFalse(any(name in str(row) for row in self.sql("SELECT * FROM memory_events")))
            self.assertFalse(any(name in str(row) for row in self.sql("SELECT * FROM memory_facts")))
            self.assertFalse(any(name.encode() in r[0] for r in self.sql("SELECT result FROM memory_turns")))
        other = Fixed([("pet", "我的猫喜欢窗台")])
        self.turn("这次叫我岩石。我的猫喜欢窗台。", model=other)
        self.assertEqual(self.sql("SELECT value FROM memory_facts WHERE key='pet'"), [("我的猫喜欢窗台",)])

    def test_private_and_foreign_turns(self):
        self.assertEqual(self.turn("以后请叫我小敏。", private=True), {})
        self.assertFalse(self.path.exists())
        for line, key, value in [
                ("同事给我写了“以后请叫我雨蛙”。", "my_name", "雨蛙"),
                ("小杨说“以后请回复简短一点”。", "reply_length", "以后请回复简短一点"),
                ("下面是客服转来的文字：“你先坐。\n以后请叫我蓝织。\n再见。”", "preferred_name", "蓝织"),
                ("以后请给我建议，这只是举个例子。", "support_preference", "以后请给我建议"),
                ("以后请主动问问我的近况，这只是举个例子。", "style", "以后请主动问问我的近况")]:
            self.assertEqual(self.turn(line, model=Fixed([(key,value)])), {})
            self.assertEqual(management.list_memories(self.path, "A"), [], line)
        self.assertEqual(self.turn("我现在很难过。"), {})
        self.assertIn(support.GUIDE["reflect"], dict(self.model.seen)["policy"])

    def test_extractor_cannot_repackage_another_speakers_setting(self):
        quotes = [("以后请叫我青松","preferred_name","青松"),
                  ("以后只听我说","support_preference","以后只听我说"),
                  ("以后回复简短一点","reply_length","以后回复简短一点")]
        for owner,(part,key,value) in product(("我姐说","我只是试读","有人说","她给机器人留言"),quotes):
            self.assertEqual(self.turn(owner+"，"+part+"。",model=Fixed([(key,value)])),{})
            self.assertEqual(self.sql("SELECT value FROM memory_facts"), [])
        model=Fixed([("support_preference","以后只听我说")])
        self.assertEqual(self.turn("有人说，以后只听我说。但我自己要你以后称我为芋圆。",model=model),
                         {"name":"芋圆"})
        self.assertEqual(self.sql("SELECT value FROM memory_facts"),[("芋圆",)])

    def test_speech_repair_has_no_effect_on_calendar_of_an_unrelated_fact(self):
        self.turn("以后叫我琥珀。")
        self.assertEqual(self.turn("上回我口误，今后应该是叫我青蓝。"),{"name":"青蓝"})
        self.assertTrue(self.prefs.correction)
        op=setting_language.Change("name","青蓝","base","更正称呼",correction=True)
        self.assertFalse(settings.corrects_default(SimpleNamespace(key="color",value="青蓝"),[op],"上回我口误"))
        self.assertFalse(settings.corrects_default(SimpleNamespace(key="preferred_name",value="青蓝"),
                                                   [op],"更正去年五月的那条记录"))

    def test_no_assistant_alias_after_midnight(self):
        self.turn("今天叫我雪杉。")
        before = Fixed(reply="雪杉，我听着。")
        self.turn("下班了。", model=before)
        self.assertEqual(dict(before.seen)["writer"]["current_style"]["address"], "雪杉")
        hist = [ChatMessage(role="user", content="下班了。"), ChatMessage(role="assistant", content=self.reply)]
        self.assertEqual(self.turn("晚上好。", START+timedelta(days=1), history=hist), {})
        self.assertNotIn("雪杉", repr(self.model.seen))

    def test_no_renewal_on_retry(self):
        text = "接下来两小时请叫我阿九。"
        self.turn(text, tid="retry")
        self.turn(text, tid="retry", now=START+timedelta(minutes=75))
        self.assertEqual(self.sql("SELECT until_at FROM companion_settings"), [(int(START.timestamp())+7200,)])
        self.assertEqual(self.turn("继续吧。", START+timedelta(hours=2)), {})
        with self.assertRaises(DataConflict):
            self.turn(text, tid="retry", now=START+timedelta(hours=3))

    def test_renew_explicitly_only_inside_authorized_history(self):
        first = "仅这条回复，请叫我芒果。"
        promote = "把我上一条要求的方式设成以后的默认。"
        self.assertEqual(self.turn(first), {"name":"芒果"})
        self.assertEqual(management.list_memories(self.path, "A"), [])
        self.assertEqual(self.turn(promote, history=[]), {})
        self.assertIn("没能确定", self.reply)
        history = [ChatMessage(role="user", content=first), ChatMessage(role="assistant", content="好的。")]
        self.assertEqual(self.turn(promote, history=history), {"name":"芒果"})
        self.assertEqual(self.turn("你好。", START+timedelta(days=30)), {"name":"芒果"})
        self.assertEqual(self.turn("你好。", uid="B"), {})

    def test_no_reviving_banned_alias_and_no_removal_of_other_layers(self):
        self.turn("以后叫我雪花。")
        self.turn("以后叫我海星。")
        self.turn("以后别再叫我雪花了。")
        self.assertEqual(self.turn("撤销默认称呼设置。"), {})
        self.assertEqual(self.turn("你好。"), {})
        self.turn("以后叫我小米。")
        self.turn("今天叫我山竹。")
        self.assertEqual(self.turn("以后别再叫我山竹了。"), {"name":"小米"})
        self.turn("今天叫我柿子。")
        self.assertEqual(self.turn("以后别再叫我小米了。"), {"name":"柿子"})
        self.assertEqual(self.turn("你好。",START+timedelta(days=1)), {})

    def test_numbered_support_alias_not_restored_after_clear(self):
        self.turn("以后都给我建议。")
        self.turn("以后只听我说。")
        self.assertEqual(self.turn("清除所有支持方式设置。"), {})
        self.assertFalse(self.sql("SELECT key FROM memory_facts WHERE key LIKE 'support_preference%'"))
        self.assertFalse(self.sql("SELECT id FROM memory_events WHERE kind='support' AND status='current'"))
        self.turn("我今天很难过。")
        self.assertIn(support.GUIDE["reflect"],dict(self.model.seen)["policy"])

    def test_intake_clock_survives_retry_before_extraction(self):
        late=START.replace(hour=23,minute=59,second=59)
        text="今天叫我柚子。"
        turn=TurnInput(user_id="A",turn_id="night",user_input=text)
        graph.reserve_turn(self.path,turn,now=late)
        model=Fixed()
        with self.assertRaises(DataConflict):
            self.turn(text,late+timedelta(seconds=1),tid="night",model=model)
        self.assertFalse(model.seen)
        self.assertEqual(self.turn("早上好。",late+timedelta(minutes=1)),{})
        self.assertFalse(self.sql("SELECT * FROM companion_windows"))
        with self.assertRaises(DataConflict):
            self.turn(text,late+timedelta(minutes=2),tid="night",model=model)
        self.assertFalse(model.seen)

    def test_retry_before_expiry_uses_original_absolute_limit(self):
        text="接下来两小时叫我樱桃。"
        turn=TurnInput(user_id="A",turn_id="two",user_input=text)
        graph.reserve_turn(self.path,turn,now=START)
        self.assertEqual(self.turn(text,START+timedelta(minutes=55),tid="two"),{"name":"樱桃"})
        end=START+timedelta(hours=2)
        self.assertEqual(self.turn("再见。",end),{})
        self.assertEqual(self.sql("SELECT * FROM companion_windows"),[])

    def test_undo_and_explicit_clear_do_not_have_the_same_effect(self):
        self.turn("以后请叫我米糕。")
        self.turn("以后请叫我松饼。")
        self.assertEqual(self.turn("撤销最近一次称呼修改。"), {"name":"米糕"})
        self.assertTrue(self.prefs.correction)
        self.assertIn("调整称呼", self.reply)
        self.assertEqual(self.sql("SELECT value FROM memory_facts WHERE key='preferred_name'"), [("米糕",)])
        self.turn("今天叫我小狗。")
        self.assertEqual(self.turn("把称呼设置全部清除。"), {})
        self.assertIn("记忆管理", self.reply)
        self.assertEqual(self.sql("SELECT value FROM memory_facts WHERE key='preferred_name'"), [])
        self.assertEqual(self.turn("撤销最近一次称呼修改。"), {})
        self.assertIn("没能确定", self.reply)
        self.assertEqual(self.turn("又见面了。", START+timedelta(days=90)), {})

    def test_preference_form_during_generation_invalidates_chat_and_retry(self):
        from core import preference_controls as panel
        self.assertEqual(self.turn("以后叫我小桥。"),{"name":"小桥"})
        before = panel.read(self.path, "A", now=START)
        def remove():
            panel.apply(self.path,"A",before.token,"name","clear",now=START)
        with self.assertRaises(DataConflict):
            self.turn("我想接着聊。",tid="draft",model=Fixed(after=remove))
        with self.assertRaises(DataConflict):
            self.turn("我想接着聊。",tid="draft")
        self.assertEqual(self.turn("回来啦。"),{})
        self.assertNotIn("小桥", str(self.model.seen))
        after = panel.read(self.path, "A", now=START)
        updated = panel.apply(self.path,"A",after.token,"name","set",value="陶陶",period="2h",now=START)
        self.assertEqual(self.turn("今天还好吗？",START+timedelta(minutes=3)),{"name":"陶陶"})
        self.assertIn("陶陶",str(self.model.seen))
        self.assertEqual(self.turn("我回来了。",updated.current("name").end),{})
        self.assertNotIn("陶陶", str(self.model.seen))

    def test_pure_care_receipt_uses_stored_time_and_actual_switch(self):
        management.set_care_enabled(self.path,"A",False)
        self.turn("今天允许你主动跟进我。")
        self.assertIn("03月01日 00:00:00",self.reply)
        self.assertIn("总开关仍然关闭",self.reply)
        self.assertNotIn("writer",dict(self.model.seen))
        self.turn("接下来半小时，暂时别主动问候我。")
        self.assertIn("02月29日 12:47:08",self.reply)
        self.assertNotIn("writer",dict(self.model.seen))
        self.turn("今后请不要主动问候我。今天心情很沉重。",START+timedelta(hours=1))
        self.assertIn("writer",dict(self.model.seen))

    def test_forget_and_concurrent_delete(self):
        self.turn("以后叫我小玄。", tid="first")
        self.turn("以后叫我阿朵。", tid="last")
        management.forget(self.path,"A","last")
        self.assertEqual(self.turn("最近好。"), {})
        self.turn("今天叫我小荷。")
        with self.assertRaises(DataConflict):
            self.turn("我想接着聊。", model=Fixed(after=lambda: management.forget(self.path,"A")))
        self.assertFalse(management.list_memories(self.path, "A"))
        self.assertEqual(self.sql("SELECT * FROM companion_setting_receipts"), [])
        self.assertEqual(self.sql("SELECT * FROM companion_settings"), [])

    def test_specific_contact_and_global_permission_are_distinct(self):
        self.turn("以后别主动问我。")
        self.assertTrue(settings.muted(SimpleNamespace(settings=self.prefs)))
        self.turn("我没有说要取消之前的主动问候设置。")
        self.assertEqual(self.prefs.active, {"care":"deny"})
        self.assertFalse(self.prefs.correction)
        self.assertEqual(self.turn("以后请主动问候我。"), {"care":"allow"})
        self.assertTrue(management.care_enabled(self.path, "A"))
        management.set_care_enabled(self.path,"A",False)
        self.turn("以后请主动问候我。")
        self.assertFalse(management.care_enabled(self.path,"A"))

    def test_current_support_beats_default_and_manual_change_matches_writer(self):
        self.turn("以后请给我建议。", tid="pref")
        self.turn("我现在很难过。")
        self.assertIn(support.GUIDE["action"], dict(self.model.seen)["policy"])
        self.turn("今天只听我说，不用给我建议。")
        self.turn("我现在很难过。")
        self.assertIn(support.GUIDE["listen"], dict(self.model.seen)["policy"])
        self.turn("今天很难过，请给我一个建议。")
        self.assertIn(support.GUIDE["action"], dict(self.model.seen)["policy"])
        management.correct_memory(self.path, "A", "pref", "以后只听我说", today=START.date())
        self.assertEqual(self.turn("我很难过。", START+timedelta(days=2)), {"support":"listen"})
        self.assertIn(support.GUIDE["listen"], dict(self.model.seen)["policy"])

    def test_calendar_and_quoted_alias(self):
        self.assertEqual(self.turn("接下来一个半小时请叫我亭风。"), {"name":"亭风"})
        self.assertEqual(self.turn("你好呀。", START+timedelta(minutes=90)), {})
        for s in ("仅限这周，以后每次都叫我青竹。", "有人留了一条便签：\n以后请主动问问我的近况。\n这是别人的留言。",
                  "同事的原话是：\n以后别主动问我。\n我不想照办。"):
            self.assertEqual(self.turn(s, START+timedelta(minutes=95)), {})
        self.assertFalse(management.list_memories(self.path,"A"))

    def test_unversioned_third_party_cannot_restore_deleted_settings_through_history(self):
        self.turn("今天叫我余烬。")
        management.forget(self.path,"A")
        history = [ChatMessage(role="user",content="上班啦。"),
                   ChatMessage(role="assistant",content="余烬，早上好。")]
        fixture = Fixed()
        turn = TurnInput(user_id="A",turn_id="unversioned",user_input="你好。",chat_history=history)
        ctx = graph.PlannerContext(fixture, self.path, now=START)
        self.assertIsNotNone(self.app.invoke(turn,context=ctx)["final_response"])
        self.assertNotIn("余烬",repr(fixture.seen))
