"""A single address-only clause grants one kind of permission regardless of key names."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from core.memory import process_memory_turn
from core.schema import AgentState, ChatMessage, ResponsePlan
from test_critic_routes import ScriptedModel, structured


class NameSource(unittest.TestCase):
    plan = ResponsePlan(intent="回应", tone="平和", steps=["确认"])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "names.sqlite3"

    def turn(self, turn, text, *pairs, user="one", after_question=False, keys=()):
        history = [ChatMessage(role="assistant",content="你希望我怎么称呼你？")] if after_question else []
        state = AgentState(user_id=user, turn_id=turn, user_input=text, plan=self.plan, chat_history=history)
        model = ScriptedModel(messages=iter([structured("MemoryProposal",dict(
            facts=[dict(key=k,value=v) for k,v in pairs],lookup_terms=list(keys)))]))
        return process_memory_turn(state,model,self.db)

    def all_rows(self, user="one"):
        with closing(sqlite3.connect(self.db)) as db:
            return dict(db.execute("SELECT key,value FROM companion_all_facts WHERE user_id=?",(user,)))

    def test_withdrawal_cannot_be_bypassed_by_a_second_key_on_the_same_words(self):
        self.turn("first", "以后请叫我夏禾。", ("preferred_name","夏禾"),
                  ("second_tag","夏禾"), ("profile_note","以后请叫我夏禾"))
        self.turn("stop","以后不要再叫我夏禾了。")
        observed = self.turn("recall","我还说过什么？", keys=["profile_note","second_tag"])
        self.assertEqual(observed["retrieved_memories"], [])
        self.assertEqual(self.all_rows(), {})


    def test_unverified_field_does_not_turn_into_permission_to_create_an_alias(self):
        self.turn("one","请叫我树影。", ("x7","树影"))
        self.assertEqual(self.all_rows(), {})

    def test_explicit_change_after_a_direct_answer_cannot_leave_an_extra_copy(self):
        self.turn("first","山岚。", ("preferred_name","山岚"), ("extra","山岚"), after_question=True)
        self.assertEqual(self.all_rows().get("preferred_name"),"山岚")
        self.turn("next","以后请叫我林月。",("preferred_name","林月"))
        self.assertEqual(self.all_rows(),{"preferred_name":"林月"})

    def test_only_the_address_clause_is_exclusive_and_another_topic_is_preserved(self):
        self.turn("first","请叫我棕榈。以后回复不超过10字。", ("preferred_name","棕榈"),
                  ("second_label","棕榈"), ("reply_length","以后回复不超过10字"))
        self.turn("second","更正，以后请叫我星河。", ("preferred_name","星河"), ("x","星河"))
        self.assertEqual(self.all_rows(),{"preferred_name":"星河","reply_length":"以后回复不超过10字"})

    def test_other_explicit_statements_with_identical_text_are_not_erased(self):
        self.turn("peer","我的猫叫稻穗。",("pet","稻穗"),user="other")
        self.turn("earlier","我的玩偶名叫稻穗。",("doll","稻穗"))
        self.turn("same","请叫我稻穗。我的猫也叫稻穗。", ("preferred_name","稻穗"),("pet","稻穗"))
        self.turn("stop","以后别再叫我稻穗了。")
        self.assertEqual(self.all_rows(),{"pet":"稻穗","doll":"稻穗"})
        self.assertEqual(self.all_rows("other"),{"pet":"稻穗"})

    def test_a_new_topic_instead_of_an_answer_is_not_lost(self):
        self.turn("next","我喜欢画画。", ("hobby","画画"),after_question=True)
        self.assertEqual(self.all_rows(),{"hobby":"画画"})
