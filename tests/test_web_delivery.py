"""Guard the web publication boundary independently of the model provider."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app


class WebDeliveryTests(unittest.TestCase):
    def deliver(self, *updates):
        events = []
        graph = Mock()
        graph.stream.return_value = iter(updates)
        state = SimpleNamespace(storage=SimpleNamespace(name=str(Path.cwd())))
        with patch.object(app, "graph", return_value=graph), patch.object(app, "terminal"), \
             patch.object(app.st, "session_state", state), \
             patch.object(app, "event", side_effect=lambda node, detail: events.append((node, detail))):
            result = app.run_graph(Mock(), Mock(), Mock())
        return result, events

    @staticmethod
    def draft(count, text):
        return {"executor": {"draft_response": text, "draft_count": count}}

    @staticmethod
    def review(score, final):
        feedback = app.schema.CriticFeedback(score=score, Fact_Accuracy=10, comments="review")
        return {"critic": {"critic_feedback": feedback, "final_response": final}}

    def test_only_reviewed_revision_is_delivered(self):
        result, events = self.deliver(self.draft(1, "private draft"), self.review(70, None),
                                      self.draft(2, "final"), self.review(90, "final"))
        self.assertEqual(result, "final")
        self.assertNotIn("private draft", str(events))
        self.assertIn("退回", str(events))
        self.assertIn("通过", str(events))

    def test_exhaustion_yields_no_reply(self):
        updates = []
        for count in range(1, 4):
            updates.extend([self.draft(count, "private draft"), self.review(50, None)])
        result, events = self.deliver(*updates)
        self.assertIsNone(result)
        self.assertNotIn("private draft", str(events))

    def test_mismatched_or_missing_review_uses_safe_reply(self):
        for tail in ([], [self.review(99, "different")], [self.review(60, "unapproved")]):
            with self.subTest(tail=tail):
                result, _ = self.deliver(self.draft(1, "draft"), *tail)
                self.assertEqual(result, app.SAFE_REPLY)
