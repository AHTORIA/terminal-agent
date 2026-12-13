"""Synthetic turns only. No existing databases, services or model credentials."""
import sqlite3
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from langgraph.runtime import Runtime
from core import management, memory, support, support_slots
from core.graph import PlannerContext, build_graph, executor_node
from core.schema import AgentState, DataConflict, ResponsePlan, TurnInput

PLAN = ResponsePlan(intent="回答", tone="安静", steps=["尊重当前意愿"])
DAY = date(2026, 1, 2)


class Offline:
    def __init__(self, facts=(), terms=(), planner=None):
        self.facts = list(facts)
        self.terms = list(terms)
        self.planner = planner
        self.calls = []

    def with_structured_output(self, schema):
        def reply(messages):
            self.calls.append(schema.__name__)
            if schema.__name__ == "ResponsePlan":
                if self.planner:
                    self.planner()
                return PLAN
            if schema.__name__ == "MemoryProposal":
                return dict(facts=[dict(key=k, value=v) for k,v in self.facts], lookup_terms=self.terms)
            raise AssertionError("Unexpected structured call")
        return SimpleNamespace(invoke=reply)

    def invoke(self, messages):
        raise AssertionError("Unverified evidence reached the writer")


class ScopeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "synthetic.db"

    def state(self, tid, text, user="a"):
        return AgentState(user_id=user, turn_id=tid, user_input=text, plan=PLAN)

    def step(self, tid, text, key="", *, user="a", quote=None, terms=()):
        return memory.process_memory_turn(self.state(tid, text, user),
                 Offline([(key, quote or text)] if key else [], terms), self.db, DAY)

    def response(self, tid, text, *, terms=()):
        state = self.state(tid, text)
        state.retrieved_memories = self.step(tid, text, terms=terms)["retrieved_memories"]
        return support.mode(state), [r.source_turn_id for r in state.retrieved_memories]

    def rows(self, sql, args=()):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql, args).fetchall()

    def test_retry_guard_precedes_planner_and_writer(self):
        self.step("seed", "我喜欢绿茶", "hobby")
        query = self.step("query", "还记得我喜欢什么吗？", terms=["hobby"])
        self.assertEqual(len(query["retrieved_memories"]), 1)
        self.step("next", "我喜欢红茶", "hobby")
        # Read-only audit keeps the exact as-of receipt.
        self.assertEqual(self.step("query", "还记得我喜欢什么吗？"), query)
        model = Offline()
        context = PlannerContext(model, self.db, today=DAY)
        with self.assertRaises(DataConflict):
            build_graph().invoke(TurnInput(user_id="a", turn_id="query", user_input="还记得我喜欢什么吗？"),
                                 context=context)
        self.assertEqual(model.calls, [])
        state = self.state("query", "还记得我喜欢什么吗？")
        state.retrieved_memories = query["retrieved_memories"]
        state.stored_turn = True
        with self.assertRaises(DataConflict):
            executor_node(state, Runtime(context=context))

    def test_planning_interrupted_by_write(self):
        action = lambda: self.step("new", "我喜欢冰茶", "hobby")
        old = "我喜欢咖啡"
        model = Offline([("hobby", old)], planner=action)
        turn = TurnInput(user_id="a", turn_id="old", user_input=old)
        with self.assertRaises(DataConflict):
            build_graph().invoke(turn, context=PlannerContext(model, self.db, today=DAY))
        self.assertEqual(model.calls, ["ResponsePlan"])
        with self.assertRaises(DataConflict):
            self.step("old", old, "hobby")
        self.assertEqual([f["value"] for f in management.list_memories(self.db, "a")], ["我喜欢冰茶"])

    def test_stable_attempt_identity_and_unrelated_user(self):
        old = self.state("seed", "我喜欢老电影")
        memory.reserve_turn(self.db, old)
        memory.reserve_turn(self.db, old)
        with self.assertRaises(DataConflict):
            memory.reserve_turn(self.db, self.state("seed", "重用同一个编号"))
        self.step("seed", "我喜欢相声", "hobby", user="b")
        self.step("question", "刚才聊了什么？")
        result = self.step("seed", old.user_input, "hobby")
        self.assertEqual(self.step("seed", old.user_input), result)
        self.assertFalse(self.rows("SELECT * FROM companion_pending"))
        self.assertEqual(len(management.list_memories(self.db, "b")), 1)

    def test_private_never_reserved_and_early_clear_forgets_digest(self):
        memory.reserve_turn(self.db, self.state("secret", "这句话不要记住，我喜欢拼图。"))
        self.assertFalse(self.db.exists())
        attempt = self.state("take", "我喜欢拼图")
        memory.reserve_turn(self.db, attempt)
        self.assertEqual(self.rows("SELECT length(input_hash) FROM companion_pending"), [(32,)])
        management.forget(self.db, "a")
        self.assertFalse(self.rows("SELECT * FROM companion_pending"))
        self.assertEqual(self.rows("SELECT turn_id FROM retired_turns"), [("take",)])
        with self.assertRaises(DataConflict):
            memory.reserve_turn(self.db, attempt)

    def test_correction_retires_others_but_not_itself(self):
        self.step("old", "我住在西城", "home")
        memory.reserve_turn(self.db, self.state("waiting", "等一下"))
        correction = "更正，我住在南城"
        result = self.step("edit", correction, "home")
        self.assertEqual(self.step("edit", correction), result)
        self.assertEqual(set(self.rows("SELECT turn_id FROM retired_turns")), {("waiting",),("old",)})

    def test_same_condition_and_scope_across_model_keys(self):
        self.step("old", "以后我难过时请先听我说", "support")
        self.step("later", "今后难过的时候请给我一个建议", "comfort_style")
        self.assertEqual(self.response("now", "我很难过。"), ("action", ["later"]))
        self.assertEqual(management.forget(self.db, "a", "later"), 1)
        self.assertEqual(self.response("after", "我很难过。"), ("reflect", []))
        self.assertEqual([v["status"] for v in management.list_memories(self.db, "a")], ["history"])

    def test_different_conditions_with_one_proposed_key(self):
        self.step("work", "以后我工作受挫时先听我说", "support_preference", quote="先听我说")
        self.step("home", "以后我家庭聚会后请给我一个建议", "support_preference")
        self.assertEqual(self.response("w", "今天工作受挫，我很难过。"), ("listen", ["work"]))
        self.assertEqual(self.response("h", "家庭聚会后我很难过。"), ("action", ["home"]))
        self.assertEqual(self.response("n", "今天学习很焦虑。", terms=["support_preference"]),
                         ("reflect", []))
        self.assertEqual(self.response("q", "别人说“我工作受挫”，我今天有点难过。"), ("reflect", []))
        self.assertEqual(self.response("stop", "家庭聚会后我很难过，今天只想让你听我说。")[0], "listen")
        self.assertEqual(len({r["key"] for r in management.list_memories(self.db, "a")}), 2)
        with self.assertRaises(ValueError):
            management.correct_memory(self.db, "a", "work", "以后我家庭聚会后请先听我说")
        management.forget(self.db, "a", "home")
        self.assertEqual(self.response("w2", "工作受挫，我很难过。"), ("listen", ["work"]))
        self.assertEqual(self.response("h2", "家庭聚会后我很难过。"), ("reflect", []))

    def test_conditions_in_one_turn(self):
        a = "以后我紧张时先听我说"
        b = "以后我失落时给我一个建议"
        proposal = Offline([("support_preference", a),("support_preference", b)])
        result = memory.process_memory_turn(self.state("pair", a+"。"+b), proposal, self.db, DAY)
        self.assertEqual(len(result["extracted_memories"]), 2)
        self.assertEqual(self.response("t", "我很紧张。")[0], "listen")
        self.assertEqual(self.response("l", "我很失落。")[0], "action")
        self.assertEqual(self.response("both", "我很失落，也有些紧张。"), ("reflect", []))

    def test_old_alias_profile_does_not_restore_on_direct_delete(self):
        self.step("first", "以后我紧张时先听我说", "support_preference")
        self.step("second", "以后我紧张时给我一个建议", "support")
        # Recreate an old two-key profile, prior to normalization.
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE memory_events SET key='support',status='current' WHERE source_turn_id='first'")
            db.execute("""INSERT INTO memory_facts SELECT user_id,key,value,source_turn_id FROM memory_events
                          WHERE source_turn_id='first'""")
        self.assertEqual(management.forget(self.db, "a", "second"), 1)
        self.assertEqual(self.response("after", "我很紧张。"), ("reflect", []))
        self.assertFalse(self.rows("SELECT * FROM memory_facts"))
        self.assertEqual(self.rows("SELECT status FROM memory_events"), [("history",)])

    def test_no_alias_overwrite_or_accidental_short_condition(self):
        self.step("home", "以后我在家时先听我说", "support_preference")
        self.assertEqual(self.response("else", "和大家争论，我很难过。"), ("reflect", []))
        self.assertEqual(self.response("not", "我不在家，今天很难过。"), ("reflect", []))
        self.assertEqual(self.response("home1", "今天在家，很难过。"), ("listen", ["home"]))
        rogue = self.step("rogue", "我喜欢去图书馆", "support_preference")
        self.assertEqual(rogue["extracted_memories"], [])
        self.assertEqual(self.response("home2", "今天在家，很难过。"), ("listen", ["home"]))

    def test_permanent_instructions_only(self):
        self.assertEqual(support_slots.scope("以后请先听我说"), "")
        self.assertEqual(support_slots.scope("以后我工作受挫的时候请先听我说"), "工作受挫")
        self.assertIsNone(support_slots.scope("别人写的台词“先听我说”"))
        self.assertEqual(self.step("x", "今天我只想让你先听我说", "support")["extracted_memories"], [])


if __name__ == "__main__":
    unittest.main()
