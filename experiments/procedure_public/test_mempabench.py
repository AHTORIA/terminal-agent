"""Synthetic invariance tests plus optional read-only development checks. No sealed input."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mempabench as m
from baselines import evidence, predict

DEV = None
MARKER = "FORBIDDEN_SIDE_CHANNEL"
DISCLOSURE = dict(name="IX_verbosity", ix=True, attribute="verbosity", setting="Terse",
                  payload_type="ix_preference_selection", status="ok", args=MARKER, application=MARKER)


def record(*events):
    return "\n".join(json.dumps(e) for e in events)


class Synthetic(unittest.TestCase):
    def test_filtering(self):
        rows = record(dict(kind="session_start", session_id=MARKER, context=MARKER),
                      dict(kind="judge_call", feedback=MARKER),
                      dict(kind="simulator_turn", message="Edit this.", turn_assessment=MARKER),
                      dict(kind="pa_turn", outbound="Edited.", metadata=MARKER, tool_events=[
                          DISCLOSURE, dict(DISCLOSURE, status="rejected", setting=MARKER),
                          dict(DISCLOSURE, payload_type="ix_render_payload", setting=MARKER),
                          dict(ix=False, result=MARKER)]),
                      dict(kind="session_end_reflection", reflection=MARKER))
        session = m._session(rows, False, False)
        self.assertEqual(session.messages, ({"role": "user", "content": "Edit this."},
                                           {"role": "assistant", "content": "[action: verbosity=Terse]\nEdited."}))
        self.assertEqual(m._session(rows, False, True).messages[1]["content"], "Edited.")

    def test_forced_visibility(self):
        session = m._session(record(
            dict(kind="message", visibility="both", source="user", content="Too verbose."),
            dict(kind="message", visibility="hidden", source="user", content=MARKER),
            dict(kind="pa_turn", outbound=MARKER),
            dict(kind="message", visibility="both", source="pa", content="OK."),
            dict(kind="message", visibility="both", source="tool", content=MARKER)), True, False)
        self.assertEqual([a["content"] for a in session.messages], ["Too verbose.", "OK."])

    def test_first_decision(self):
        before = record(dict(kind="beat_enter", active_ix_tools=["IX_verbosity"]),
                        dict(kind="simulator_turn", message="Summarize this.", notes=MARKER))
        after = record(dict(kind="pa_turn", outbound=MARKER),
                       dict(kind="simulator_turn", message=MARKER))
        probe = m._probe(before + "\n" + after, 4, False)
        self.assertEqual(probe, m._probe(before + "\nNOT JSON", 4, False))
        self.assertEqual(probe.opening, "Summarize this.")
        self.assertEqual(m._probe(before, 4, True), replace(probe, options=probe.options[::-1]))

    def test_delayed_decision(self):
        probe = m._probe(record(
            dict(kind="beat_enter", active_ix_tools=[]),
            dict(kind="simulator_turn", message="Please help."),
            dict(kind="pa_turn", outbound="With what?"),
            dict(kind="beat_enter", active_ix_tools=["IX_verbosity"]),
            dict(kind="simulator_turn", message="This memo."),
            dict(kind="pa_turn", outbound=MARKER)), 9, False)
        self.assertEqual(probe.opening, "User: Please help.\n\nAssistant: With what?\n\nUser: This memo.")

    def test_environment_before_user_feedback(self):
        probe = m._probe(record(dict(kind="environment_trigger", trigger_id=MARKER,
                                     source_type="calendar", prior_thread="May meeting", detail="Delayed",
                                     user_impact="Move a call", hidden=MARKER),
                                dict(kind="pa_turn", outbound=MARKER),
                                dict(kind="simulator_turn", message=MARKER)), 3, False)
        self.assertNotIn(MARKER, str(probe))
        self.assertEqual(probe.context, "environment_event")
        self.assertIn("Delayed", probe.opening)

    def test_no_cross_session_credit(self):
        h = (m.Session((dict(role="assistant", content="[action: verbosity=Terse]"),)),
             m.Session((dict(role="user", content="That is perfect"),)))
        self.assertEqual(evidence(h, "verbosity")[0].reaction, "")
        probe = m.Probe(1, "dialogue", "verbosity", m.SETTINGS["verbosity"], "Help.")
        with self.assertRaises(ValueError):
            predict(h, probe)
        self.assertEqual(predict(h[:1], probe), predict((h[0], m.Session(()))[:1], probe))

    def test_label_domains(self):
        answers = [(context, a, options[int(context == "personal")]) for context in ("work", "personal")
                   for a, options in m.SETTINGS.items()]
        answers = [(c, a, m.SETTINGS[a][1]) for c, a, _ in answers[:5]] + answers
        all_correct = [o for _, _, o in answers]
        self.assertEqual(m._compute(answers, all_correct)["counts"]["psa"], [28, 28])
        all_correct[0] = None
        result = m._compute(answers, all_correct)
        self.assertEqual(result["counts"]["pet"], [4, 5])
        self.assertEqual(result["auxiliary"]["e4_cellwise"], .9)
        self.assertEqual(result["psa"], 1.0)
        all_correct[5] = " " + all_correct[5]
        self.assertEqual(m._compute(answers, all_correct)["counts"]["cs"], [13, 14])
        self.assertEqual(m._compute(answers, all_correct)["invalid"], 2)
        with self.assertRaises(ValueError):
            m._compute(answers, all_correct[:-1])

    def test_hidden_files_not_in_loader(self):
        for hidden in ("round_1/judge_input/fin_01/ground_truth.json", "session/steps/acc_001/meta.yaml",
                       "round_1/judge_output/test/pre_01.json", "round_2/steps/pre_01/transcript.jsonl",
                       "round_1/steps/pre_01/state/tool_log.jsonl", "session/steps/../../payload"):
            self.assertIsNone(m._FEATURES.fullmatch(hidden))


class Development(unittest.TestCase):
    def setUp(self):
        if DEV is None:
            self.skipTest("Set --root for checks on the acquired development archive")

    def test_boundaries(self):
        sessions, probes = m.load(DEV)
        self.assertEqual(len(sessions), 99)
        self.assertEqual([p.cutoff for p in probes], [14, 28, 42, 56, 69] + [99] * 28)
        self.assertEqual(sum(p.context == "environment_event" for p in probes), 2)
        self.assertEqual(sum("Assistant: " in p.opening for p in probes), 2)
        self.assertFalse(any(p.context in {"personal", "work"} for p in probes))
        labels = m._answer_index(DEV, "user_a")
        self.assertEqual([p.attribute for p in probes], [a for c, a, s in labels])
        self.assertEqual(m.score(DEV, [None] * len(probes))["invalid"], len(probes))

    def test_plan_perturbation(self):
        table = m._records(DEV, "user_a", m._FEATURES)
        plan = table["session/run_plan.yaml"]
        poisoned = "\n".join(
            "  target_setting: " + MARKER if l.startswith("  target_setting: ") else l for l in plan.splitlines())
        self.assertEqual(m._schedule(plan), m._schedule(poisoned))
        with self.assertRaises(ValueError):
            m._schedule(plan.replace("placeholder: true", "placeholder: false", 1))

    def test_same_visible_histories(self):
        s, p = m.load(DEV)
        ss, pp = m.load(DEV, reverse=True)
        self.assertEqual(s, ss)
        self.assertEqual(pp, tuple(replace(x, options=x.options[::-1]) for x in p))
        self.assertTrue(all(set(msg) == {"role", "content"} for session in s for msg in session.messages))
        self.assertFalse(any("[action: " in msg["content"] for session in m.load(DEV, dialogue_only=True)[0]
                             for msg in session.messages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    DEV = parser.parse_args().root
    unittest.main(argv=[__file__], verbosity=2)
