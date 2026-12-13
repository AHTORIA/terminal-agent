"""Cross-turn privacy and authorization tests over disposable simulated profiles only."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from core import explicit_scope, management, memory, music_record, support
from core.local_tools import execute_mock
from core.schema import AgentState, DataConflict
from test_retry_scope import DAY, PLAN, Offline


class Boundaries(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db=Path(tmp.name)/"s.db"

    def state(self,tid,text,*,query=False,user="a"):
        return AgentState(user_id=user,turn_id=tid,user_input=text,
                          plan=PLAN.model_copy(update={"personal_fact_query":query}))

    def step(self,tid,text,fields=(),terms=(),**kwargs):
        state=self.state(tid,text,**kwargs)
        update=memory.process_memory_turn(state,Offline(fields,terms),self.db,DAY)
        return state.model_copy(update={**update,"stored_turn":True})

    def test_direct_request_after_preface_and_denial(self):
        for q in ["谢谢，删除我的住址。","我改主意了，把我的名字删掉。","我说错了，请清掉我的聊天历史",
                  "Thanks, delete my address.", "哎！帮我修改记忆。"]:
            self.assertTrue(management.memory_action(q),q)
        for q in ["不要忘记我的名字","昨天她说“把我的名字删掉”。","帮我删掉这个文件。"]:
            self.assertFalse(management.memory_action(q),q)
        for q in ["别把我下一句话归档。","我不允许你记录。我喜欢雨松。","今天别留档。","I don't want this. Do not archive."]:
            self.assertTrue(management.private_turn(q),q)
        self.step("p","这个秘密请不要存档。",[("statement","这个秘密")])
        self.assertFalse(self.db.exists())

    def test_name_withdrawal_and_historical_inquiry(self):
        self.step("name","以后请叫我槐花。",[("preferred_name","槐花")])
        before=management.get_revision(self.db,"a")
        self.step("brief","今天先别叫我槐花。")
        self.assertEqual(before,management.get_revision(self.db,"a"))
        self.assertTrue(self.step("check","平时怎么称呼我？",terms=["preferred_name"],query=True).retrieved_memories)
        self.step("withdraw","以后别再叫我槐花了。")
        rev,mine=management.revision_for(self.db,"a","withdraw")
        self.assertTrue(mine)
        self.assertNotEqual(before,rev)
        self.assertFalse(self.step("current","我叫什么？",terms=["preferred_name"],query=True).retrieved_memories)
        shown=management.list_memories(self.db,"a")
        self.assertEqual([(r["status"],r["value"]) for r in shown],[("history","槐花")])
        management.forget(self.db,"a","name")
        self.assertFalse(management.revision_for(self.db,"a","withdraw")[1])
        self.assertFalse(management.list_memories(self.db,"a"))

    def test_temporary_name_and_standing_name(self):
        for sentence in ["今天叫我辰星，下次用原名。","我哥哥叫辰星。","别人叫我辰星。","以后也别叫我辰星。",
                         "以后叫我辰星是真的吗？","假装我的名字是辰星。","同事说“叫我辰星”。"]:
            self.assertFalse(explicit_scope.allows_name(sentence,"辰星"),sentence)
        self.assertTrue(explicit_scope.allows_name("平常叫我辰星吧。以后给我建议。","辰星"))
        self.assertFalse(explicit_scope.forbidden("以后别叫我辰星了","辰",durable=True))
        self.assertTrue(explicit_scope.forbidden("以后别叫我辰星了","辰星",durable=True))

    def test_support_clause_ownership(self):
        for i,statement in enumerate(["以后我常去游泳。今天先听我说。","今后我想锻炼，先听我说。",
                                      "她说“以后先听我说”，我还没想好。","以后我会加班，今天先听我说。"]):
            for j,fields in enumerate(([],[("support","先听我说")])):
                self.assertFalse(self.step(f"bad{i}-{j}",statement,fields).extracted_memories,statement)
        rows=self.step("c","我打算游泳。以后我低落时，请先听我说。今天想先散散步。").extracted_memories
        self.assertEqual([r.value for r in rows],["以后我低落时，请先听我说"])

    def test_ask_and_refuse(self):
        state=self.state("s","我现在很难过，你先问问我希望怎么聊。")
        for unsafe in ["那就把经过写下来？","可以先做个计划吗？","你为什么这么做？","你只能和我聊。"]:
            self.assertTrue(support.revision(state,unsafe),unsafe)
        for good in ["你希望我怎么陪你？","你想让我先听，还是一起想个办法？"]:
            self.assertIsNone(support.revision(state,good),good)

    def test_snapshot_requires_matching_input_even_without_facts(self):
        t=self.step("s","你好。")
        memory.verify_snapshot(self.db,t,[])
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db,t.model_copy(update={"user_input":"偷换了内容"}),[])
        management.forget(self.db,"a")
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db,t,[])
        with self.assertRaises(DataConflict):
            memory.reserve_turn(self.db,self.state("n","另一轮。"),expected_revision="")
        memory.reserve_turn(self.db,self.state("n","另一轮。"),expected_revision=management.get_revision(self.db,"a"))

    def test_legacy_music_invalidation_and_tenant_isolation(self):
        self.step("s","我的公司是青松",[("company","青松")])
        old=json.dumps(dict(name="play_music",arguments=dict(mood="青松"),result="青松"),ensure_ascii=False)
        with closing(sqlite3.connect(self.db)) as db,db:
            for uid in "ab":
                db.execute("INSERT INTO companion_tools VALUES(?,?,?,?)",(uid,"later","play_music",old))
        self.assertNotIn("青松",repr([r for r in management.list_memories(self.db,"a")
                                       if r["key"]=="play_music"]))
        self.assertEqual(management.forget(self.db,"a","s"),1)
        with closing(sqlite3.connect(self.db)) as db:
            rows=dict(db.execute("SELECT user_id,receipt FROM companion_tools"))
        self.assertNotIn("青松",rows["a"])
        self.assertEqual(rows["b"],old)
        state=self.step("m","我喜欢轻快的音乐，放首歌吧。")
        receipt=execute_mock(self.db,state,"play_music",{"mood":"以前的秘密"})
        self.assertEqual(receipt.arguments,{"mood":"开心"})
        self.assertEqual(json.loads(music_record.safe(receipt.model_dump_json())),receipt.model_dump())

    def test_cancelled_is_not_muted(self):
        self.step("event","我明天参加面试。")
        self.step("silence","以后不要主动关心我的面试。")
        for tid,q in [("q","我明天还有面试吗？"),("quote","我之前关于面试的原话是什么？")]:
            response=self.step(tid,q,terms=["面试"],query=True)
            self.assertEqual([r.source_turn_id for r in response.retrieved_memories],["event"])
            memory.verify_snapshot(self.db,response,response.retrieved_memories)
        self.step("cancel","明天的面试取消了。")
        self.assertFalse(self.step("q2","我明天还有面试吗？",terms=["面试"],query=True).retrieved_memories)

    def test_mute_all_hides_unrequested_old_tasks_but_preserves_explicit_lookup(self):
        self.step("event","我明天参加面试。")
        management.set_care_enabled(self.db,"a",False)
        for i,text in enumerate(("我住哪里？","我上次喜欢什么？","你好。","今天累不累？")):
            self.assertFalse(self.step("p"+str(i),text,terms=["面试"],query=True).retrieved_memories)
        s=self.step("direct","明天我的面试是什么安排？",terms=["面试"],query=True)
        self.assertEqual([i.source_turn_id for i in s.retrieved_memories],["event"])
        memory.verify_snapshot(self.db,s,s.retrieved_memories)
        again=self.step("direct","明天我的面试是什么安排？",terms=["面试"],query=True)
        self.assertEqual(again.retrieved_memories,s.retrieved_memories)
        management.set_care_enabled(self.db,"a",True)
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db,s,s.retrieved_memories)

    def test_muted_record_and_cancelled_record_describe_different_states(self):
        self.step("event","我明天参加面试。")
        self.step("quiet","以后不要主动关心我的面试。")
        def status():
            return [r["status"] for r in management.list_memories(self.db,"a")
                    if r["source_turn_id"]=="event"]
        self.assertEqual(status(),["muted"])
        self.step("change","明天的面试取消了。")
        self.assertEqual(status(),["cancelled"])

    def test_correction_closes_old_cache_but_retries_own_id(self):
        self.step("old","我喜欢音游",[("hobby","音游")])
        updated=self.step("c","更正，我喜欢飞盘。",[("hobby","飞盘")])
        self.assertTrue(management.revision_for(self.db,"a","c")[1])
        memory.verify_snapshot(self.db,updated,updated.extracted_memories)
        again=self.step("c","更正，我喜欢飞盘。")
        self.assertEqual(updated.extracted_memories,again.extracted_memories)
        with self.assertRaises(DataConflict):
            self.step("old","我喜欢音游")
        management.set_care_enabled(self.db,"a",False)
        self.assertFalse(management.revision_for(self.db,"a","c")[1])


if __name__=="__main__":
    unittest.main()
