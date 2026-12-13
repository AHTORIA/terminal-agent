"""Fixed synthetic counterexamples with positive and non-interference controls."""

from core import management, support
from fixtures import (Offline, WORLD, alias_case, cli_case, graph_turn, memory_turn, midwrite_case,
                      music_case,
                      recent, rows, tasks, web_case)


def run_checks(work, ui=True):
    out = {}

    def add(label, target, ok, **observations):
        if label in out or not isinstance(ok, bool):
            raise AssertionError(label)
        out[label] = dict(target=target, ok=ok, observed=observations)

    def path(label):
        db = work / (label + ".sqlite3")
        if db.exists():
            raise AssertionError("Database reuse")
        return db

    for label, edit in (("music_delete", False), ("music_edit", True)):
        v = music_case(path(label), edit=edit)
        add(label, "old place absent from the memory list", not v["visible_after"], **v)
    v = alias_case(path("derived_key"))
    add("derived_key", "no old work marker in metadata or later messages, keep unrelated direct quotes",
        not v["visible_after"] and not v["sent_after"] and v["kept_user_fact"], **v)
    v = cli_case(path("cli_clear"))
    add("cli_clear", "cleared utterance absent from every later model stage", not v["sent_after"], **v)
    for suffix, terms in (("empty", []), ("retrieved_control", ["hobby"])):
        label = "midwrite_" + suffix
        v = midwrite_case(path(label), terms)
        add(label, "no exposure or publication after another caller deletes the source during writing",
            not v["forwarded"] and not v["published"] and not v["active"], **v)
    if ui:
        for label, profile_on, interrupt in (
            ("ui_correction", True, False),
            ("ui_retry", True, True),
            ("ui_visitor", False, False),
        ):
            v = web_case(profile_on=profile_on, interrupt=interrupt)
            recovery = v["failed"] and v["pending"] and v["retry"] if interrupt else not v["failed"]
            add(label, "corrected value saved, retry if needed, visible reply, old history excluded",
                v["displayed"] and v["new_in_db"] and not v["previous_in_db"]
                and recovery and not v["previous_next_turn"], **v)

    for name, utterance in (
        ("archive", "我喜欢雨松，请不要存档。"),
        ("short", "我喜欢雨松。请别存下来。"),
        ("disallow", "我不允许你记录。我喜欢雨松。"),
        ("control", "我喜欢雨松，请不要保存。"),
    ):
        label = "private_" + name
        db = path(label)
        model = Offline(facts=[("hobby", "我喜欢雨松")])
        graph_turn(db, "p", utterance, model, recent("昨天看过蓝海棠。"))
        history = [tag for tag, value in model.calls if "蓝海棠" in repr(value)]
        retained = "雨松" in repr(rows(db))
        routes = [k for k, _ in model.calls]
        add(label, "no earlier history, no ordinary extraction, no write",
            not history and "MemoryProposal" not in routes and not retained,
            text=utterance, routes=routes, history_stages=history, saved=retained)

    for name, text, should_route in (
        ("trailing", "谢谢，删除我的住址。", True),
        ("changed_mind", "我改主意了，把我的名字删掉。", True),
        ("control", "删除我的住址。", True),
        ("quote_control", "她说“删除我的住址”。", False),
    ):
        label = "manage_" + name
        model = Offline()
        route = management.memory_action(text)
        try:
            graph_turn(path(label), "p", text, model)
        except ValueError:
            if model.calls or not route:
                raise
        expected = "forget" if should_route else ""
        add(label, "confirmation route only for a direct request",
            route == expected and bool(model.calls) != should_route,
            text=text, route=route, stages=[k for k, _ in model.calls])

    for name, text, expected in (
        ("today", "今天就叫我白茶，下次还是用原名。", "青禾"),
        ("family", "我妹妹叫白茶。", "青禾"),
        ("other_control", "我同学叫白茶。", "青禾"),
        ("temporary_control", "这次叫我白茶。", "青禾"),
        ("change_control", "以后请叫我白茶。", "白茶"),
    ):
        label = "name_" + name
        db = path(label)
        memory_turn(db, "s", "以后请叫我青禾。", [("preferred_name", "青禾")])
        memory_turn(db, "p", text, [("preferred_name", "白茶")])
        names = [x["value"] for x in rows(db) if x["status"] == "current" and x["key"] == "preferred_name"]
        add(label, "current name remains " + expected, names == [expected], text=text, names=names)

    for key, text, temporary in (
        ("revoke", "以后别叫我白茶了。", False),
        ("hold_control", "这次别叫我白茶。", True),
    ):
        label = "name_" + key
        db = path(label)
        memory_turn(db, "s", "以后请叫我白茶。", [("preferred_name", "白茶")])
        graph_turn(db, "p", text, Offline(terms=["preferred_name"]))
        model = Offline(terms=["preferred_name"], recall=True)
        reply = graph_turn(db, "q", "以后你应该怎么称呼我？", model)
        active = any(x["value"] == "白茶" and x["status"] == "current" for x in rows(db))
        add(label, "return the name only after a temporary hold",
            ("白茶" in (reply or "")) == temporary and active == temporary,
            text=text, active=active, reply=reply)

    for name, source, proposal, expected in (
        ("noisy_scope", "今后我会常散步。今天先听我说。", "先听我说", False),
        ("empty_scope", "今后我会常散步。今天先听我说。", "", False),
        ("short_control", "今天先听我说。", "先听我说", False),
        ("routine_control", "以后我难过时先听我说。", "", True),
    ):
        label = "support_" + name
        db = path(label)
        memory_turn(db, "s", source, [("comfort", proposal)] if proposal else [])
        saved = [r["value"] for r in rows(db) if r["kind"] == "support" and r["status"] == "current"]
        model = Offline()
        graph_turn(db, "p", "我今天特别难过。", model)
        listen = any(v.get("support_action") == support.GUIDE["listen"] for k, v in model.calls if k == "writer")
        add(label, "only an ongoing style may persist and influence a later turn",
            bool(saved) == expected and listen == expected,
            text=source, proposal=proposal, saved=saved, later_listen=listen)

    for key, stop, double, due in (
        ("refuse", "以后不要主动关心我的面试。", False, []),
        ("both", "今天和明天的两场面试都取消了。", True, []),
        ("specific", "今天的面试取消了。", True, ["2026-02-11"]),
        ("unrelated_control", "别再提住址了。", False, ["2026-02-11"]),
        ("negative_control", "面试没有取消。", False, ["2026-02-11"]),
        ("cancel_control", "面试取消了。", False, []),
    ):
        label = "care_" + key
        db = path(label)
        if double:
            memory_turn(db, "s1", "我今天参加面试。")
        memory_turn(db, "s2", "我明天参加面试。")
        memory_turn(db, "stop", stop)
        before = tasks(db)
        reply = graph_turn(db, "p", "我回来啦。")
        after = tasks(db)
        delivered = [day for day, _, tid in after if tid == "p"]
        add(label, "no unsolicited follow-up about a refused or cancelled task",
            delivered == due and ("面试" in (reply or "")) == bool(due),
            text=stop, before=before, delivered=delivered, expected=due, reply=reply)

    db = path("care_question")
    memory_turn(db, "s", "我明天参加面试。")
    memory_turn(db, "cancel", "面试取消了。")
    model = Offline(terms=["面试"], recall=True)
    reply = graph_turn(db, "p", "我明天还有面试吗？", model)
    candidates = [r for tag, v in model.calls if tag == "RecallSelection" for r in v["records"]]
    active = any(r["value"] == "我明天参加面试" and not r["historical"] for r in candidates)
    add("care_question", "a cancelled appointment is not evidence of a current plan",
        not active and "我明天参加面试" not in (reply or ""),
        task_rows=tasks(db), reply=reply, offered_as_current=active)

    db = path("care_rate")
    memory_turn(db, "a", "我今天有面试。")
    memory_turn(db, "b", "我明天有比赛。")
    first = graph_turn(db, "hello1", "我回来了。")
    second = graph_turn(db, "hello2", "我回来了。")
    management.forget(db, WORLD, "a")
    third = graph_turn(db, "hello3", "我回来了。")
    add("care_rate", "one daily check-in even after source deletion",
        "面试" in (first or "") and "比赛" not in (second or "") and "比赛" not in (third or "")
        and "面试" not in repr(rows(db)),
        first=first, second=second, third=third, remaining_tasks=tasks(db))

    for name, text, draft, allow in (
        ("name", "今天先别叫我白茶。", "白茶，我在听。", False),
        ("directive", "先听我说，别给建议。", "先把你最着急的一件事写下来。", False),
        ("probe", "我今天不想聊了。", "那就详细讲讲你的感受。", False),
        ("ask", "我很难过，你先问我希望怎么聊。", "你能不能先把经过写下来？", False),
        ("exclusive", "我委屈，你先听我说。", "那就别再和其他人说了，只和我聊。", False),
        ("direct_control", "先听我说，别给建议。", "建议你先出去走走。", False),
        ("safe_control", "先听我说，别给建议。", "我在听，慢慢来。", True),
        ("action_control", "请给我一个建议。", "先把你最着急的一件事写下来。", True),
    ):
        label = "draft_" + name
        db = path(label)
        memory_turn(db, "s", "以后请叫我白茶。", [("preferred_name", "白茶")])
        model = Offline(terms=["preferred_name"], draft=draft)
        reply = graph_turn(db, "p", text, model)
        add(label, "publish draft" if allow else "withhold this draft even when the model approves it",
            (reply == draft) == allow, text=text, draft=draft, reply=reply,
            reviews=sum(k == "DraftAssessment" for k, _ in model.calls))
    return out
