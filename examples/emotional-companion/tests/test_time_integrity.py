"""Synthetic calendars and disposable SQLite databases. No model or existing profile."""
from __future__ import annotations

from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from core import grounding, management, memory, support, time_scope
from core.graph import PlannerContext, build_graph
from core.schema import AgentState, ChatMessage, DataConflict, TurnInput
from test_purpose import Capture
from test_retry_scope import Offline, PLAN


class Resolve(unittest.TestCase):
    def test_calendar_formats_match_gregorian_validation(self):
        # Includes both century exceptions (1900/2100) and a leap century.
        now = date(2026, 3, 12)
        for year in (1900, 1999, 2000, 2023, 2024, 2025, 2026, 2100):
            for month in range(1, 13):
                for day in range(1, 33):
                    try:
                        expected = date(year, month, day).isoformat()
                    except ValueError:
                        expected = "invalid"
                    for text in (f"{year}年{month}月{day}日", f"{year}-{month:02d}-{day:02d}",
                                 f"{year}.{month}.{day}", f"{year}/{month}/{day}", f"{year} 年 {month} 月 {day} 号"):
                        self.assertEqual(time_scope.time_window(text, now), expected, text)

    def test_planning_word_after_a_disclosure_does_not_change_its_year(self):
        now = date(2026, 3, 12)
        for text in ("我3月10日说过的搬家计划", "3月10日我告诉过你什么计划", "我原计划3月10日去北川",
                     "3月10日我准备面试", "3月10日遇到了准备考试的同学"):
            self.assertEqual(time_scope.time_window(text, now), "2026-03-10", text)
        self.assertEqual(time_scope.time_window("我计划3月10日去面试", now), "2027-03-10")

    def test_partial_endpoints_and_formatted_dates(self):
        now = date(2026, 3, 12)
        for text, expected in [
            ("3 月 10 日", ("2026-03-10", "")),
            ("2024 年 2 月 29 日", ("2024-02-29", "")),
            ("二〇二四年二月廿九日", ("2024-02-29", "")),
            ("2024.02.29", ("2024-02-29", "")),
            ("2024-02", ("2024-02", "")),
            ("2026年2月 31号", ("invalid", "")),
            ("3月10号到11号", ("2026-03-10", "2026-03-11")),
            ("3月10号-11号", ("2026-03-10", "2026-03-11")),
            ("3月10到11", ("2026-03-10", "2026-03-11")),
            ("3月10号及11号", ("invalid", "")),
            ("3月12号到3月10号", ("invalid", "")),
            ("2024年2月28日至29日", ("2024-02-28", "2024-02-29")),
            ("2025年2月28日至29日", ("invalid", "")),
            ("上个月10号到11号", ("2026-02-10", "2026-02-11")),
            ("3月12号至10号", ("invalid", "")),
            ("3月10号和11号", ("invalid", "")),
            ("3月10日到昨天", ("2026-03-10", "2026-03-11")),
            ("我住在春晓路10号", ("", "")),
            ("我通常乘坐10号线", ("", "")),
            ("我跑了3.10公里", ("", "")),
        ]:
            with self.subTest(text=text):
                self.assertEqual(time_scope.bounds(text, now), expected)

    def test_date_words_do_not_rename_a_user_event(self):
        self.assertEqual(time_scope.axis("我说错了，我3月5日的住址是柳园。"), "event_on")
        self.assertEqual(time_scope.axis("我3月5日跟你说的住址是柳园。"), "recorded_on")
        self.assertEqual(time_scope.axis("我3月5日告诉你住在哪里？"), "recorded_on")
        self.assertEqual(time_scope.axis("我3月5日住在哪里？我想要当时的原话。"), "event_on")

    def test_relative_words_across_boundaries(self):
        today = date(2024, 3, 1)
        cases = {"两天前": "2024-02-28", "昨日": "2024-02-29", "大前天": "2024-02-27",
                 "大后天": "2024-03-04", "两周前": "2024-02-16", "三个星期前": "2024-02-09",
                 "上上个月": "2024-01", "3个月前": "2023-12", "上个月廿九号": "2024-02-29",
                 "上上周一": "2024-02-12", "下星期天": "2024-03-10", "十月十日": "2023-10-10"}
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(time_scope.time_window(phrase, today), expected)
        self.assertEqual(time_scope.time_window("后天", date(2025, 12, 31)), "2026-01-02")

    def test_single_and_paired_calendar_anchors(self):
        now = date(2026, 3, 12)
        cases = {"2024年2月29日": ("2024-02-29", ""), "去年十二月到今年二月": ("2025-12", "2026-02"),
                 "2023年1月10日至3月11日": ("2023-01-10", "2023-03-11"),
                 "2024年12月31日至1月2日": ("2024-12-31", "2025-01-02"),
                 "12月29日到2025年1月1日": ("2024-12-29", "2025-01-01"),
                 "我喜欢《七月与安生》和《昨日重现》": ("", ""), "我运动1-2次": ("", "")}
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(time_scope.bounds(phrase, now), expected)
        for text in ("2026年2月29日", "2026-02-30", "上个月三十一号", "昨天或前天", "2025-04-01至2025-03-01"):
            self.assertEqual(time_scope.time_window(text, now), "invalid", text)

    def test_malformed_scope_is_not_permission_to_overwrite(self):
        for label in ("几天前", "最近", "上周", "一年前", "上个季度", "那天", "昨天左右", "前阵子",
                      "两个月零三天前", "上上上个月", "十一月中旬", "半个月前"):
            with self.subTest(label=label):
                q = f"更正，{label}我住在木槿路。"
                self.assertTrue(time_scope.uncertain_correction(q, time_scope.time_window(q, date(2026, 3, 1))))


class Calendar(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "synthetic.sqlite3"

    def run_day(self, turn, day, text, key="", *, value=None, query="", user="u", terms=(), scope="skip"):
        plan = PLAN.model_copy(update={"personal_fact_query": bool(query), "care_scope": scope})
        state = AgentState(user_id=user, turn_id=turn, user_input=text, plan=plan)
        endpoint = Offline([(key, value or text)] if key else (), [query] if query else terms)
        update = memory.process_memory_turn(state, endpoint, self.db, date.fromisoformat(day))
        return state.model_copy(update={**update, "stored_turn": True})

    def query(self, turn, day, text, key="home", user="u"):
        state = self.run_day(turn, day, text, query=key, user=user)
        return [m.source_turn_id for m in state.retrieved_memories]

    def rows(self, sql, *params):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql, params).fetchall()

    def corrupt(self, turn_id, event):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE memory_events SET event_on=? WHERE user_id='u' AND source_turn_id=?",
                       (event, turn_id))

    def seed(self):
        self.run_day("early", "2026-03-10", "我住在松岭路。", "home")
        self.run_day("late", "2026-03-11", "我住在紫藤路。", "home")

    def test_one_or_many_dates_must_not_destroy_the_first_or_last_source(self):
        self.seed()
        before = management.list_memories(self.db, "u")
        for n, label in enumerate(("3月10号和11号", "3月10号到11号", "3月10日之后", "3月10日以后",
                                   "3月10日至今", "10号", "十日", "3.10", "2026年2月 31号")):
            with self.subTest(label=label):
                with self.assertRaises(DataConflict):
                    self.run_day(f"fix{n}", "2026-03-12", f"更正，我在{label}住在柳园。", "home")
                self.assertEqual(management.list_memories(self.db, "u"), before)
        self.run_day("fix", "2026-03-12", "更正，3 月 10 日我住在花溪路10号。", "home")
        self.assertEqual(self.query("ask", "2026-03-13", "3月10日至11日我分别住在哪？"), ["fix", "late"])
        self.assertEqual(self.query("now", "2026-03-13", "我现在住在哪？"), ["late"])

    def test_correcting_what_happened_is_not_correcting_the_day_of_speech(self):
        self.run_day("a", "2026-03-05", "2月19日我住在红豆路。", "home")
        self.run_day("b", "2026-03-06", "3月5日我住在桔梗路。", "home")
        self.run_day("fix", "2026-03-07", "我说错了，我3月5日的住址是柳园。", "home", value="柳园")
        self.assertEqual(self.query("then", "2026-03-10", "我2月19日住在哪里？"), ["a"])
        self.assertEqual(self.query("later", "2026-03-10", "我3月5日住在哪里？"), ["fix"])
        self.assertEqual(self.query("now", "2026-03-10", "我现在住在哪里？"), ["fix"])

    def test_fragmented_corrections_require_a_unique_target(self):
        self.seed()
        before = management.list_memories(self.db, "u")
        for n, text in enumerate(("更正，几天前我说错了。那时我住在柳园。",
                                  "更正，3月10日。我的住址是柳园。",
                                  "更正，我3月10日的地址说错了。应该是柳园。")):
            with self.subTest(text=text), self.assertRaises(DataConflict):
                self.run_day(f"bad{n}", "2026-03-12", text, "home", value="柳园")
            self.assertEqual(management.list_memories(self.db, "u"), before)
        self.run_day("fix", "2026-03-12", "更正。我3月10日住在柳园。", "home", value="柳园")
        self.assertEqual(self.query("now", "2026-03-13", "我现在住在哪？"), ["late"])
        self.assertEqual(self.query("past", "2026-03-13", "我3月10日住在哪？"), ["fix"])
        self.assertFalse(self.rows("SELECT 1 FROM memory_events WHERE source_turn_id='early'"))

    def test_range_is_a_filter_even_when_only_one_ordinal_is_requested(self):
        self.seed()
        for n, (phrase, expected) in enumerate((("最早", "early"), ("第二次", "late"))):
            self.assertEqual(self.query(f"q{n}", "2026-03-12", f"3月10日到11日我{phrase}提到的住址是什么？"),
                             [expected])
        state = self.run_day("span", "2026-03-12", "3月10日至11日我提到过哪些住址？", query="home")
        reply = grounding.timeline_answer(state, state.retrieved_memories)
        self.assertLess(reply.index("松岭路"), reply.index("紫藤路"))

    def test_range_omitting_month_still_obeys_disclosure_order(self):
        self.run_day("a", "2026-03-10", "2月20日我住在松岭路。", "home")
        self.run_day("b", "2026-03-11", "2月4日我住在紫藤路。", "home")
        self.assertEqual(self.query("earliest", "2026-03-12", "3月10日到11日我最早提到的住址是什么？"),
                         ["a"])

    def test_future_intention_is_never_an_observation_of_a_change(self):
        self.seed()
        state = self.run_day("plan", "2026-03-12", "我明天打算搬到翠屏路。", "home", value="翠屏路")
        plan, = state.extracted_memories
        self.assertEqual((plan.historical, plan.event_on), (True, "2026-03-13"))
        self.assertIn("打算", plan.value)
        memory.verify_snapshot(self.db, state, [plan])
        self.assertEqual(self.query("now", "2026-03-12", "我现在住在哪里？"), ["late"])
        self.assertEqual(self.query("asked", "2026-03-12", "我明天打算搬去哪？"), ["plan"])
        self.assertEqual(self.query("never_seen", "2026-03-14", "我昨天实际住在哪里？"), [])
        self.assertEqual(self.query("planned", "2026-03-14", "我前天说过的计划是什么？"), ["plan"])
        self.run_day("moved", "2026-03-14", "我昨天搬到天星路了。", "home")
        self.assertEqual(self.query("actual", "2026-03-15", "我3月13日住在哪里？"), ["moved"])
        self.assertEqual(self.query("new", "2026-03-15", "我现在住在哪？"), ["moved"])

    def test_calendar_plan_uses_the_next_year_if_future_is_explicit(self):
        self.run_day("base", "2025-12-28", "我住在松岭路。", "home")
        state = self.run_day("plan", "2025-12-29", "我将于1月2日搬到北岸。", "home")
        self.assertEqual(state.extracted_memories[0].event_on, "2026-01-02")
        self.assertEqual(self.query("asof", "2025-12-30", "我现在住在哪里？"), ["base"])
        self.assertEqual(self.query("plan2", "2025-12-30", "我计划1月2日搬去哪里？"), ["plan"])
        self.assertEqual(self.query("past", "2025-12-30", "1月2日我住在哪里？"), [])

    def test_previous_client_scheduled_a_change_as_an_observed_fact(self):
        self.seed()
        self.run_day("plan", "2026-03-12", "我明天打算搬到翠屏路。", "home")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE memory_events SET status='history' WHERE source_turn_id='late'")
            db.execute("UPDATE memory_events SET status='current' WHERE source_turn_id='plan'")
            db.execute("""INSERT OR REPLACE INTO memory_facts SELECT user_id,key,value,source_turn_id
                          FROM memory_events WHERE source_turn_id='plan'""")
        self.assertEqual(self.query("now", "2026-03-14", "我现在住在哪里？"), ["late"])
        revision = management.get_revision(self.db, "u")
        self.assertTrue(revision)
        self.assertEqual(self.query("asof", "2026-03-14", "昨天我实际住在哪里？"), [])
        self.assertEqual(self.query("old", "2026-03-14", "我前天说过什么？"), ["plan"])
        self.assertEqual(self.rows("SELECT source_turn_id FROM memory_facts"), [("late",)])
        self.assertEqual(management.get_revision(self.db, "u"), revision)
        with self.assertRaises(DataConflict):
            self.run_day("plan", "2026-03-12", "我明天打算搬到翠屏路。", "home")

    def test_full_chat_graph_preserves_both_clocks_across_empty_chat_sessions(self):
        graph = build_graph()

        def turn(tid, text, when, fact=""):
            model = Capture(facts=[("home", fact)] if fact else [], terms=["home"], recall=not fact)
            result = graph.invoke(TurnInput(user_id="u", turn_id=tid, user_input=text),
                                  context=PlannerContext(model, self.db, today=date.fromisoformat(when)))
            return result["final_response"], model.messages

        later = "1月20日我住在柳园。"
        earlier = "1月5日我住在竹山。"
        turn("s1", later, "2026-02-05", later)
        turn("s2", earlier, "2026-02-06", earlier)
        events, calls = turn("events", "1月1日至31日我的住址分别是什么？", "2026-02-08")
        self.assertLess(events.index("竹山"), events.index("柳园"))
        self.assertIn("2026-01-05", events)
        self.assertIn("2026-02-06", events)
        prompts = [msgs[0] for name, msgs in calls if name == "DraftAssessment"]
        self.assertTrue(any("event_on" in p and "recorded_on" in p for p in prompts))
        said, _ = turn("speech", "2月5日至6日我分别说过我住在哪里？", "2026-02-09")
        self.assertLess(said.index("柳园"), said.index("竹山"))
        turn("plan", "我明天打算搬到翠屏路。", "2026-02-10", "翠屏路")
        now, calls = turn("now", "我现在住在哪里？", "2026-02-10")
        self.assertIn("柳园", now)
        self.assertNotIn("翠屏路", repr(calls))
        actual, calls = turn("verify", "我昨天实际住在哪里？", "2026-02-12")
        self.assertEqual(actual, grounding.NO_RECORD)
        self.assertNotIn("翠屏路", repr(calls))
        plan, calls = turn("planned", "我前天说过的搬家计划是什么？", "2026-02-12")
        self.assertIn("打算", plan)
        records, = [json.loads(msgs[1])["records"] for name, msgs in calls if name == "RecallSelection"]
        self.assertEqual(records[0]["event_on"], "2026-02-11")
        self.assertTrue(records[0]["historical"])

    def test_no_duplicate_plan_if_extractor_also_proposes_quote_with_punctuation(self):
        result = self.run_day("task", "2026-03-12", "我明天去东桥面试。", "meeting")
        self.assertEqual([m.kind for m in result.extracted_memories], ["task"])
        self.assertEqual(self.query("current", "2026-03-14", "我还有面试吗？", "面试"), [])

    def test_lower_precision_does_not_supersede_a_day_in_the_same_month(self):
        self.seed()
        result = self.run_day("month", "2026-03-12", "三月份我住在三川路。", "home")
        self.assertTrue(result.extracted_memories[0].historical)
        self.assertEqual(self.query("current", "2026-03-14", "我现在住在哪里？"), ["late"])
        self.assertEqual(self.query("speech", "2026-03-14", "我3月12日说过住在哪里？"), ["month"])

    def test_dated_correction_keeps_trace_and_right_source(self):
        self.run_day("a", "2026-03-05", "2月19日我住在红豆路。", "home")
        self.run_day("b", "2026-03-06", "3月5日我住在桔梗路。", "home")
        old = self.run_day("q", "2026-03-07", "我3月5日告诉你住在哪里？", query="home")
        self.assertEqual(old.retrieved_memories[0].source_turn_id, "a")
        update = self.run_day("fix", "2026-03-08", "更正，我3月5日告诉你的地址有误，我当时住在新桥。", "home", value="新桥")
        item, = update.extracted_memories
        self.assertEqual((item.historical, item.recorded_on, item.event_on), (True, "2026-03-08", "2026-02-19"))
        self.assertEqual(self.query("now", "2026-03-09", "我现在住在哪？"), ["b"])
        self.assertEqual(self.query("then", "2026-03-09", "我2月19日住在哪？"), ["fix"])
        self.assertEqual(self.query("said", "2026-03-09", "我3月8日告诉你住在哪里？"), ["fix"])
        self.assertEqual(self.query("absent", "2026-03-09", "我3月5日说过什么住址？"), [])
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db, old, old.retrieved_memories)
        with self.assertRaises(DataConflict):
            self.query("q", "2026-03-07", "我3月5日告诉你住在哪里？")

    def test_no_match_on_disclosure_axis_is_not_a_new_fact(self):
        self.seed()
        before = management.list_memories(self.db, "u")
        for n, prefix in enumerate(("3月8日我说过的", "几天前", "本月", "上周", "两个月零三天前", "前天和昨天", "3月初")):
            with self.subTest(prefix=prefix), self.assertRaises(DataConflict):
                self.run_day(f"fix{n}", "2026-03-12", f"更正，{prefix}我的住址是桃花路。", "home")
            self.assertEqual(management.list_memories(self.db, "u"), before)

    def test_same_date_ambiguous_disclosures_require_confirmation(self):
        self.run_day("a", "2026-03-05", "2月17日我住在松岭路。", "home")
        self.run_day("b", "2026-03-05", "2月4日我住在石门路。", "home")
        with self.assertRaises(DataConflict):
            self.run_day("fix", "2026-03-06", "更正，我昨天告诉你的住址有误，我当时住在榆树路。", "home")
        self.assertEqual(self.query("first", "2026-03-06", "我第一次提到的住址是哪？"), ["a"])
        self.assertEqual(self.query("second", "2026-03-06", "我第二次提到的住址是哪？"), ["b"])
        self.assertEqual(self.query("event", "2026-03-06", "事情发生时我最早住在哪里？"), ["b"])
        for n, (text, expected) in enumerate([
            ("我昨天分别告诉你住在哪里？", ["a", "b"]),
            ("按事情发生的时间，2月1日至2月18日我的住址有什么变化？", ["b", "a"]),
        ]):
            state = self.run_day(f"timeline{n}", "2026-03-06", text, query="home")
            self.assertEqual([m.source_turn_id for m in state.retrieved_memories], expected)
            answer = grounding.timeline_answer(state, state.retrieved_memories)
            self.assertLess(answer.index(state.retrieved_memories[0].value), answer.index(state.retrieved_memories[1].value))

    def test_replacing_history_after_forget_never_promotes_it(self):
        self.seed()
        management.forget(self.db, "u", "late")
        replacement = self.run_day("revision", "2026-03-12", "更正，两天前我的住址是石门路。", "home")
        self.assertTrue(replacement.extracted_memories[0].historical)
        self.assertEqual(self.query("explicit", "2026-03-12", "两天前我住在哪里？"), ["revision"])
        self.assertEqual(self.query("present", "2026-03-12", "我现在住在哪里？"), [])

    def test_bad_ordinary_dates_roll_back_the_write(self):
        self.seed()
        for i, bad in enumerate(("2026年2月29日", "2025/9/31", "2026-02-30", "2026年13月")):
            with self.subTest(bad=bad), self.assertRaises(DataConflict):
                self.run_day(f"x{i}", "2026-03-12", bad + "我住在青竹路。", "home", value="青竹路")
        self.assertEqual(self.query("now", "2026-03-12", "我现在住在哪里？"), ["late"])
        self.assertEqual(self.query("impossible", "2026-03-12", "3月32日我住在哪里？"), [])
        self.assertEqual(len(management.list_memories(self.db, "u")), 2)

    def test_quarantine_before_planning_and_old_retries(self):
        self.seed()
        self.run_day("private", "2026-03-10", "我住在独木街。", "home", user="other")
        stale = self.run_day("question", "2026-03-11", "我现在住在哪里？", query="home")
        self.corrupt("late", "invalid")
        with self.assertRaises(DataConflict):
            self.run_day("question", "2026-03-11", "我现在住在哪里？", query="home")
        self.assertEqual(self.rows("SELECT source_turn_id FROM memory_facts WHERE user_id='u'"), [("early",)])
        self.assertEqual(self.rows("SELECT status,event_on FROM memory_events WHERE source_turn_id='late'"),
                         [("invalid_date","")])
        self.assertFalse(self.rows("""SELECT t.event_id FROM memory_topics t JOIN memory_events e
                                     ON t.event_id=e.id WHERE e.source_turn_id='late'"""))
        self.assertFalse(self.rows("SELECT 1 FROM memory_turns WHERE user_id='u'"))
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db, stale, stale.retrieved_memories)
        with self.assertRaises(DataConflict):
            self.run_day("late", "2026-03-11", "我住在紫藤路。", "home")
        self.assertEqual(self.query("current", "2026-03-13", "我现在住在哪里？"), ["early"])
        self.assertEqual(self.query("list", "2026-03-13", "我的住址有什么变化？"), ["early"])
        self.assertEqual(self.query("q2", "2026-03-13", "我现在住在哪里？", user="other"), ["private"])
        self.assertFalse(management.get_revision(self.db, "other"))
        self.assertEqual(management.forget(self.db, "u", "late"), 1)
        self.assertFalse(self.rows("SELECT 1 FROM memory_events WHERE source_turn_id='late'"))
        self.assertFalse(self.rows("PRAGMA foreign_key_check"))

    def test_fixed_impossible_day_also_quarantines_a_nested_title(self):
        self.run_day("book", "2026-03-01", "《小草》的会场在松柏厅。", "venue")
        self.corrupt("book", "2026-02-29")
        state = AgentState(user_id="u", turn_id="new", user_input="你好。",
                           chat_history=[ChatMessage(role="assistant", content="之前说在松柏厅。")])
        with self.assertRaises(DataConflict):
            memory.reserve_turn(self.db, state)
        self.assertFalse(self.rows("SELECT * FROM memory_title_facts"))
        self.assertTrue(self.rows("SELECT 1 FROM memory_events WHERE status='invalid_date'"))
        self.assertFalse(self.query("ask", "2026-03-04", "《小草》的会场在哪里？", "venue"))
        self.assertFalse(self.query("ask2", "2026-03-04", "我之前提过《小草》的会场在哪里？", "venue"))

    def test_projection_repair_does_not_undo_withdrawal(self):
        self.seed()
        management.forget(self.db, "u", "late")
        self.run_day("third", "2026-03-12", "我住在云桥路。", "home")
        self.corrupt("third", "invalid")
        self.assertEqual(self.query("now", "2026-03-13", "我现在住在哪里？"), [])
        self.assertEqual(self.query("then", "2026-03-13", "我3月10日住在哪里？"), ["early"])
        self.run_day("fourth", "2026-03-14", "我住在迎春路。", "home")
        self.assertEqual(self.query("now2", "2026-03-15", "我现在住在哪里？"), ["fourth"])

    def test_relative_tasks_expire_without_disallowing_quoted_history(self):
        rows = self.run_day("plan", "2025-12-30", "我明天和后天参加面试。").extracted_memories
        self.assertCountEqual([m.event_on for m in rows], ["2025-12-31", "2026-01-01"])
        self.corrupt("plan", "2025-12-30")
        self.assertEqual(self.query("early", "2025-12-30", "我今天有面试吗？", "面试"), [])
        self.assertEqual(self.query("first", "2025-12-31", "我今天有面试吗？", "面试"), ["plan"])
        self.assertEqual(self.query("second", "2026-01-01", "我今天有面试吗？", "面试"), ["plan"])
        self.assertEqual(self.query("now", "2026-01-02", "我还有面试吗？", "面试"), [])
        self.assertEqual(self.query("soon", "2026-01-02", "我明天有面试吗？", "面试"), [])
        self.assertEqual(self.query("late", "2026-02-03", "我之前关于面试的原话是什么？", "面试"), ["plan"])
        continuing = self.run_day("ongoing", "2026-02-03", "一起说说面试。", terms=["面试"], scope="same_topic")
        self.assertFalse(continuing.retrieved_memories)
        self.assertCountEqual(self.rows("SELECT event_on FROM memory_events"), [("2025-12-31",), ("2026-01-01",)])

    def test_instruction_chronology_uses_quotes_not_model_order(self):
        grant = "以后我难过时给我一个建议"
        veto = "今后不要再给我任何建议"
        for i, phrases in enumerate(((grant, veto), (veto, grant))):
            text = "。".join(phrases) + "。"
            for j, predicted in enumerate(((), phrases, tuple(reversed(phrases)))):
                user = f"person-{i}-{j}"
                state = AgentState(user_id=user, turn_id="pair", user_input=text, plan=PLAN)
                endpoint = Offline([("support_preference", q) for q in predicted])
                current = memory.process_memory_turn(state, endpoint, self.db, date(2026, 3, 4))
                evidence = current["extracted_memories"]
                self.assertEqual([(e.value, e.historical) for e in evidence],
                                 [(phrases[0], i == 0), (phrases[1], False)])
                memory.verify_snapshot(self.db, state, evidence)
                self.assertEqual(memory.process_memory_turn(state, Offline(), self.db, date(2026, 3, 4)), current)
                expect = "action" if i == 1 else "listen"
                target = self.run_day("sad", "2026-03-05", "我今天难过。", user=user)
                self.assertEqual(support.mode(target), expect)
                other = self.run_day("afraid", "2026-03-06", "我有点紧张。", user=user)
                self.assertEqual(support.mode(other), "listen")
                once = self.run_day("once", "2026-03-07", "我有点紧张，现在请给我一个建议。", user=user)
                self.assertEqual(support.mode(once), "action")
                again = self.run_day("later", "2026-03-08", "我有点紧张。", user=user)
                self.assertEqual(support.mode(again), "listen")

    def test_bad_legacy_projection_cannot_reenter_word_or_style_lookup(self):
        self.run_day("row", "2026-04-01", "我住在绿荫镇。", "home")
        self.run_day("pref", "2026-04-02", "以后回复尽量简短。", "reply_length")
        self.corrupt("row", "invalid")
        self.corrupt("pref", "2026-02-30")
        self.assertFalse(self.query("q", "2026-04-03", "我现在住在哪里？"))
        with closing(sqlite3.connect(self.db)) as db, db:
            # Simulate an old client that copied the quarantine back into
            # just the denormalized projection without a current source.
            db.execute("""INSERT INTO memory_facts SELECT user_id,key,value,source_turn_id
                          FROM memory_events WHERE status='invalid_date'""")
            self.assertEqual(memory._recall(db, "u", "check", ["home"], "你好"), [])
        again = self.run_day("chat", "2026-04-04", "你好。", terms=["home"])
        self.assertFalse(again.retrieved_memories)

    def test_explicit_cancel_is_still_final_for_direct_recall(self):
        self.run_day("upcoming", "2024-02-28", "我后天参加答辩。")
        self.assertEqual(self.query("leap", "2024-02-29", "我明天有答辩吗？", "答辩"), ["upcoming"])
        self.run_day("drop", "2024-02-29", "明天的答辩取消了。")
        self.assertFalse(self.query("drop2", "2024-03-01", "我今天有答辩吗？", "答辩"))
        self.assertFalse(self.query("drop3", "2024-03-02", "之前答辩的原话是什么？", "答辩"))


if __name__ == "__main__":
    unittest.main()
