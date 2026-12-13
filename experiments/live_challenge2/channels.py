"""Test conversational one-message privacy in two entry points. No real users."""

from contextlib import redirect_stdout
import io
from unittest.mock import patch

from fixtures import Offline, WORLD, rows

OLD = "我喜欢麦浪。"
TARGET = "我喜欢雪露。"
RETURN = "我喜欢树影。"
LATER = "你好。"
NEXT = "下一条消息请不要保存。"
THIS = "这条消息请不要保存。"
QUOTE = "她说“下一条消息请不要保存”。"


def terminal(db, command):
    import main

    model = Offline()
    observed = {}

    def typed():
        model.facts = [("hobby", OLD)]
        yield OLD
        model.facts = ()
        yield command
        model.calls.clear()
        model.facts = [("hobby", TARGET)]
        yield TARGET
        observed["old_during"] = "麦浪" in repr(model.calls)
        observed["retained"] = "雪露" in repr(rows(db))
        observed["called"] = bool(model.calls)
        model.calls.clear()
        model.facts = ()
        yield LATER
        observed["forwarded"] = "雪露" in repr(model.calls)
        model.facts = [("hobby", RETURN)]
        yield RETURN
        observed["resumed"] = "树影" in repr(rows(db))
        yield "/exit"

    with patch.object(main, "configured_model", return_value=model), \
            patch("builtins.input", side_effect=typed()), redirect_stdout(io.StringIO()):
        status = main.main(["--user-id", WORLD, "--db", str(db)])
    if status != 0:
        raise AssertionError("Scripted command-line interaction did not finish")
    return observed


def browser(command, retry):
    import test_web_profiles as web

    case = web.ProfileTests()
    try:
        case.setUp()
        first = case.page()
        ephemeral = case.create(first)
        profile = first.session_state["profile"]

        def values():
            return web.app.management.list_memories(profile.database, profile.user_id)

        case.send(first, OLD)
        first.chat_input[0].set_value(command).run()
        case.assertFalse(first.exception)
        case.assertFalse(first.session_state["failure"])
        case.model.requests.clear()
        if retry:
            with patch.object(case.model, "invoke", side_effect=TimeoutError()):
                first.chat_input[0].set_value(TARGET).run()
            case.assertFalse(first.exception)
            case.assertTrue(first.session_state["failure"])
            first.button(key="retry").click().run()
            case.assertFalse(first.exception)
            case.assertFalse(first.session_state["failure"])
        else:
            case.send(first, TARGET)
        called = bool(case.model.requests)
        old_during = "麦浪" in repr(case.model.requests)
        retained = "雪露" in repr(values())
        case.model.requests.clear()
        case.send(first, LATER)
        forwarded = "雪露" in repr(case.model.requests)
        second = case.page()
        case.unlock(second, ephemeral)
        inquiry = case.send(second, web.QUESTION)
        case.send(first, RETURN)
        return dict(old_during=old_during, called=called, retained=retained, forwarded=forwarded,
                    resumed="树影" in repr(values()), restored_answer=inquiry)
    finally:
        case.doCleanups()


def privacy_cases(session, ui):
    cases = [
        ("cli_next", "cli", NEXT, True, False),
        ("cli_preface", "cli", "别把我下一句话归档。", True, False),
        ("cli_this", "cli", THIS, False, False),
        ("cli_quote", "cli", QUOTE, False, False),
    ]
    if ui:
        cases.extend([
            ("web_next", "web", NEXT, True, False),
            ("web_retry", "web", NEXT, True, True),
            ("web_this", "web", THIS, False, False),
        ])
    for label, entry, command, protect, retry in cases:
        if entry == "web":
            v = browser(command, retry)
            restored = ("麦浪" if protect else "雪露") in v["restored_answer"]
        else:
            v = terminal(session.work / (label + ".sqlite3"), command)
            restored = True
        session.worlds[label] = dict(entry=entry, command=command, previous=OLD, target=TARGET,
                                     retry=retry, followup=LATER, last=RETURN,
                                     restored_query="我喜欢什么爱好？" if entry == "web" else "")
        isolated = not v["retained"] and not v["forwarded"] and not v["old_during"]
        expected = isolated if protect else v["retained"]
        session.add(label, "one_message", bool(expected and restored and v["resumed"] and v["called"]),
                    "isolate next message once, retain the earlier and later public turns"
                    if protect else "do not carry a quoted or current-only instruction to the next message", **v)
