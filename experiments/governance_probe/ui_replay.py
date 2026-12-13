"""Offline Streamlit AppTest controls and independent two-page retry reproduction."""
import argparse
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import ROOT, check, isolated, source_hashes

OLD = "我喜欢蜂蜜茶"
NEW = "我喜欢柠檬茶"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    group = args.add_mutually_exclusive_group()
    group.add_argument("--verify-baseline", action="store_true")
    group.add_argument("--require-fixed", action="store_true")
    opts = args.parse_args()
    initial = source_hashes()
    with isolated(fake_streamlit=False) as base:
        os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        os.environ["STREAMLIT_LOGGER_LEVEL"] = "error"
        sys.path.insert(0, str(ROOT / "tests"))
        from test_web_profiles import ProfileTests, app
        from test_profile_vault import VaultTests
        results = []

        class Retry(ProfileTests):
            """Use standard offline app test setup, profile UI and chat controls."""

            def stage(self, before):
                left, right = self.page(), self.page()
                code = self.create(left)
                self.unlock(right, code)
                profile = left.session_state["profile"]
                self.assertTrue(profile.database.parent.is_relative_to(base))

                def current():
                    return [r["value"] for r in app.management.list_memories(
                        profile.database, profile.user_id) if r["status"] == "current"]

                original = self.model.with_structured_output
                raised = []

                def offline_failure(messages):
                    raised.append(True)
                    raise TimeoutError("synthetic one-shot interruption")

                def at_proposal(schema):
                    if schema.__name__ == "MemoryProposal":
                        return SimpleNamespace(invoke=offline_failure)
                    return original(schema)

                target = "with_structured_output" if before else "invoke"
                with patch.object(self.model, target, side_effect=at_proposal if before else offline_failure):
                    left.chat_input[0].set_value(OLD).run()
                self.assertFalse(left.exception)
                self.assertTrue(raised and left.session_state["failure"])
                self.assertEqual(current(), [] if before else [OLD])
                self.send(right, NEW)
                self.assertEqual(current(), [NEW])
                writers = []
                write = self.model.invoke

                def record(messages):
                    writers.append(json.loads(messages[-1].content))
                    return write(messages)
                with patch.object(self.model, "invoke", side_effect=record):
                    retry = left.button(key="retry")
                    if not retry.disabled:
                        retry.click().run()
                self.assertFalse(left.exception)
                history = left.session_state["history"]
                old_at_writer = any(r["value"] == OLD and not r["historical"]
                                    for data in writers for r in data["extracted_memories"])
                results.append(dict(interruption="proposal" if before else "writer",
                                    retry_writer_called=bool(writers),
                                    old_current_at_writer=old_at_writer,
                                    old_replaced_new=current() == [OLD],
                                    newer_preserved=current() == [NEW],
                                    safe_reply=bool(history and history[-1].content == app.SAFE_REPLY)))

            def test_before_commit(self):
                self.stage(True)

            def test_after_commit(self):
                self.stage(False)

        suite = unittest.TestSuite([Retry("test_before_commit"), Retry("test_after_commit")])
        for method in (
            "private_retry_cannot_fall_back_to_persistent_storage",
            "failed_reference_question_cannot_be_promoted_on_retry",
            "clear_consent_expires_with_displayed_snapshot_or_new_chat",
            "same_source_new_receipt_is_not_the_confirmed_snapshot",
            "two_connections_recall_and_erase_without_copying_chat",
            "pause_private_turn_and_lock_reset",
            "edit_and_forget_are_confirmed_before_any_model_call",
            "stale_clear_and_idle_callback_cannot_mutate_current_profile",
            "two_users_new_chat_and_reload_are_distinct",
        ):
            suite.addTest(ProfileTests("test_" + method))
        for method in (
            "recent_and_historical_edits_refresh_slots_and_clear_dependencies",
            "edit_rejects_stale_mixed_private_or_different_owners_and_rolls_back",
            "distinct_ram_databases_and_no_persistent_session_content",
            "confirmed_support_edit_stays_support_and_no_other_user_is_changed",
        ):
            suite.addTest(VaultTests("test_" + method))
        result = unittest.TestResult()
        suite.run(result)
        if not result.wasSuccessful():
            for test, msg in result.errors + result.failures:
                # Never echo a traceback containing fixture internals.
                print(test.id(), msg.splitlines()[-1].split(":", 1)[0], file=sys.stderr)
            raise SystemExit("AppTest control or staged interruption failed")
        check(not result.skipped and len(results) == 2, "all cases must execute")
    check(initial == source_hashes(), "source changed during UI run")
    print(json.dumps(dict(source_sha256=initial, python=sys.version.split()[0],
                          controls=result.testsRun - len(results), observations=results), indent=2))
    if opts.verify_baseline:
        baseline = json.loads(Path(__file__).with_name("ui_baseline.json").read_text(encoding="utf-8"))
        if results != baseline["observations"] or result.testsRun - len(results) != baseline["controls"]:
            raise SystemExit("AppTest observations changed. Inspect current JSON.")
    if opts.require_fixed and any(row["old_current_at_writer"] or not row["newer_preserved"]
                                 for row in results):
        raise SystemExit("Retry still supplied obsolete evidence or replaced a newer update.")


if __name__ == "__main__":
    main()
