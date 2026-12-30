"""The terminal and Streamlit share one graph. Edits must not disable subsequent history."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main
from core import name_control
from test_critic_routes import ScriptedModel, structured


class RevisionHistoryTests(unittest.TestCase):
    def test_new_messages_remain_visible_after_a_prior_profile_edit(self):
        messages = []
        for _ in range(2):
            messages.extend([
                structured("ResponsePlan", dict(intent="陪伴", tone="自然", steps=["回应"])),
                structured("MemoryProposal", dict(facts=[], lookup_terms=[])),
                "我在这里。",
                structured("DraftAssessment", dict(base_score=98, comments="通过", max_characters=None)),
            ])
        model = ScriptedModel(messages=iter(messages))
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "previous.sqlite3"
            original = name_control.change(db, "a", name_control.Name("a"), "青藤")
            name_control.change(db, "a", original, "雨点")
            with patch.object(main, "configured_model", return_value=model), redirect_stdout(io.StringIO()), \
                    patch("builtins.input", side_effect=["我想聊一聊排练。", "好啊。", "/exit"]):
                self.assertEqual(main.main(["--db", str(db), "--user-id", "a"]), 0)
        self.assertEqual([m["content"] for m in model.requests[4]["chat_history"]], ["我想聊一聊排练。", "我在这里。"])
        self.assertNotIn("青藤", str(model.requests))
