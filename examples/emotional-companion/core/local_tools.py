"""Local mock tools. Only their SQLite receipts represent successful execution."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .schema import AgentState, DataConflict, InvalidReminder, ToolReceipt


def _music_text(mood: str) -> str:
    if re.search(r"紧张|焦虑|放松|平静|calm|focus|anxious|stress", mood, re.I):
        track = "舒缓钢琴"
    elif re.search(r"开心|兴奋|快乐|happy|upbeat", mood, re.I):
        track = "轻快节奏"
    else:
        track = "柔和器乐"
    return f"Mock 播放成功：{track}（心情：{mood}）"


def _reminder_text(time: str, task: str) -> str:
    return f"已模拟设置提醒：{time}，{task}。"


@tool
def play_music(mood: str) -> str:
    """根据当前心情模拟播放一段音乐。mood 是简短心情描述。"""
    return _music_text(mood)


@tool
def set_reminder(time: str, task: str) -> str:
    """在本地模拟设置提醒。time 和 task 须逐字摘自本轮用户请求。"""
    return _reminder_text(time, task)


TOOLS = {t.name: t for t in (play_music, set_reminder)}
_INTENTS = {
    "play_music": re.compile(r"(?:放|播|播放|听)(?:一|点|段|首|个|些|轻|舒缓|放松|音乐|歌){0,8}(?:歌|音乐|曲)|来首歌"),
    "set_reminder": re.compile(r"提醒我|帮我.{0,6}提醒|设置.{0,6}提醒|设(?:一)?个提醒"
                               r"|^\s*(?:请你?|麻烦你?)?(?:帮|给)我设(?:置)?一个.{1,32}的提醒"),
}
_SKIP = re.compile(r"别|不要|不用|无需|不想|不必|取消|怎么(?:用|设置)|如何")
_TIME = re.compile(r"\d{1,2}[:：]\d{2}|[零一二三四五六七八九十两\d]+(?:[点时]半?|分)"
                   r"|今天|明天|后天|早上|晚上|上午|中午|下午|周[一二三四五六日天]|\d{4}-\d\d-\d\d")
# After removing known time tokens, allow common modifiers, not action words.
_TIME_MODIFIERS = re.compile(r"(?:\s|[本下这钟整前后]|之[前后]|左右|[今明后][早晚]|凌晨|清晨|傍晚|夜间)*")
_RECALL = re.compile(r"几点|几号|哪天|什么时候|何时|在哪里|在哪[个里]|哪家|谁")
_CLOCK = re.compile(r"(\d+)[:：](\d+)")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# A later, unqualified withdrawal applies to the pending request in this
# message only. Do not treat “不要取消” or another topic as a withdrawal.
_WITHDRAW_REMINDER = re.compile(
    r"(?:还是|那就)?(?:请你?)?(?:算了|(?:取消|撤销|撤回)(?:刚才的|刚刚的|这个|这条)?提醒"
    r"|(?:别|不用|不要|无需|不必)(?:再)?(?:设(?:置)?(?:这个|这条)?|给我)?提醒我?)(?:了|吧)?"
)


def _requests(text: str) -> dict[str, list[str]]:
    text = re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"', " ", text)
    selected: dict[str, list[str]] = {}
    for sentence in re.split(r"[。！？!?；;\n]", text):
        if re.search(r"假如|如果|他说|她说|他让我|她让我|举例|比如说", sentence):
            continue
        clauses = re.split(r"[，,]", sentence)
        for i, clause in enumerate(clauses):
            if _WITHDRAW_REMINDER.fullmatch(re.sub(r"\s+", "", clause)):
                selected.pop("set_reminder", None)
                continue
            for name, pattern in _INTENTS.items():
                match = pattern.search(clause)
                if not match or _SKIP.search(clause):
                    continue
                scope = clause.strip()
                if name == "set_reminder":
                    # “提醒我明天的面试是几点” is recall, not permission to schedule.
                    if _RECALL.search(clause) and not _TIME.search(clause[:match.start()]):
                        continue
                    if re.search(r"不是|没(?:有)?(?:叫你|让你|要你|要求)", clause):
                        continue
                    # Accept an adjacent time on its own, not another action or a veto.
                    previous = clauses[i - 1].strip() if i else ""
                    if _TIME.search(previous) and not _TIME.sub("", previous).strip(" \t请在到于半"):
                        scope = previous + "，" + scope
                    if not _TIME.search(scope) and not re.search(r"设置|设个|设一个", clause):
                        continue
                selected.setdefault(name, []).append(scope)
    return selected


def requested_tools(text: str) -> list[str]:
    return list(_requests(text))


def withdrawn_reminder_reply(text: str) -> str | None:
    """Handle a bare time + request + withdrawal locally, without undoing earlier turns."""
    if "提醒" not in text or re.search(r"[?？]", text):
        return None
    parts = [part.strip() for part in re.split(r"[，,。！!；;\n]", text) if part.strip()]
    if len(parts) < 2 or not all(_WITHDRAW_REMINDER.fullmatch(re.sub(r"\s+", "", p)) for p in parts[1:]):
        return None
    prefix, marker, task = parts[0].partition("提醒我")
    if (not marker or not task or not _TIME.search(prefix)
            or _TIME.sub("", prefix).strip(" \t请你在到于半")
            or requested_tools(parts[0]) != ["set_reminder"] or requested_tools(text)):
        return None
    return "好的，本次不设置提醒。"


def _reminder_source(text: str) -> str | None:
    requests = _requests(text).get("set_reminder", [])
    if len(requests) != 1 or not _TIME.search(requests[0]):
        return None
    source = requests[0]
    clocks, days = _CLOCK.findall(source), _DATE.findall(source)
    if len(clocks) > 1 or len(days) > 1:
        return None
    for hours, minutes in clocks:
        if len(hours) > 2 or len(minutes) != 2 or int(hours) > 23 or int(minutes) > 59:
            return None
    try:
        for day in days:
            date.fromisoformat(day)
    except ValueError:
        return None
    return source


def _complete_task(source: str, when: str, task: str) -> bool:
    """A quoted substring such as 买零食 can reverse a request for 不买零食."""
    before, marker, body = source.partition("提醒我")
    if not marker:
        shortcut = re.search(r"设(?:置)?一个(.+)的提醒", source)
        if not shortcut:
            # Other word orders still use the shared source and time checks.
            return True
        before, body = source[:shortcut.start()], shortcut[1]
    if when not in before:
        # The time can follow 提醒我. Don't let it consume the first word
        # of the task, or skip words to reach a later time inside the task.
        prefix, found, body = body.partition(when)
        if not found or not re.fullmatch(r"(?:一下)?\s*[在到于]?", prefix.strip()):
            return False
        if not _TIME_MODIFIERS.fullmatch(_TIME.sub("", when)):
            return False
    phrase = rf"(?:一下|记得)?\s*{re.escape(task)}\s*(?:吗|吧|哦|啊|啦|好吗|可以吗|谢谢)?"
    return re.fullmatch(phrase, body.strip()) is not None


def _checked_arguments(state: AgentState, name: str, arguments: dict[str, str]) -> dict[str, str]:
    if name not in requested_tools(state.user_input):
        raise DataConflict("工具不在本轮请求范围内")
    expected = {"mood"} if name == "play_music" else {"time", "task"}
    if set(arguments) != expected or not all(isinstance(v, str) and 0 < len(v.strip()) <= 160 for v in arguments.values()):
        raise DataConflict("工具参数无效")
    if name == "set_reminder" and "提醒我" in arguments["task"]:
        task = arguments["task"].split("提醒我", 1)[1].strip(" ，,。")
        arguments = {**arguments, "task": task.removeprefix(arguments["time"]).strip()}
    if name == "set_reminder":
        source = _reminder_source(state.user_input)
        when, task = arguments["time"], arguments["task"]
        if (not source or not task or task in when or when in task or not _TIME.search(when)
                or not all(value in source and value in state.user_input for value in arguments.values())
                or any(token not in when for token in _TIME.findall(source.replace(task, "", 1)))):
            raise DataConflict("提醒时间和事项需要来自同一条明确请求")
        if not _complete_task(source, when, task):
            raise DataConflict("提醒事项不完整")
    return arguments


def _stored_receipt(state: AgentState, name: str, raw: str) -> ToolReceipt:
    try:
        saved = ToolReceipt.model_validate_json(raw)
    except ValueError as error:
        raise DataConflict("工具回执已损坏") from error
    if saved.name != name or _checked_arguments(state, name, saved.arguments) != saved.arguments:
        raise DataConflict("工具回执与请求不一致")
    render = _music_text if name == "play_music" else _reminder_text
    if saved.result != render(**saved.arguments):
        raise DataConflict("工具回执内容和参数不符")
    return saved


def _previous_receipts(db_path: Path, state: AgentState, names: list[str]) -> list[ToolReceipt]:
    """A fresh graph for a retry has no in-memory trace of earlier commits."""
    if state.tool_receipts or not state.stored_turn:
        return list(state.tool_receipts)
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute(
            """SELECT t.name, t.receipt, m.input_hash FROM companion_tools AS t
               LEFT JOIN memory_turns AS m USING(user_id,turn_id)
               WHERE t.user_id=? AND t.turn_id=?""", (state.user_id, state.turn_id)
        ).fetchall()
    saved = {}
    current = hashlib.sha256(state.user_input.encode("utf-8")).digest()
    for name, raw, digest in rows:
        if name not in names or digest != current:
            raise DataConflict("工具回执不属于本轮输入")
        saved[name] = _stored_receipt(state, name, raw)
    return [saved[name] for name in names if name in saved]


def execute_mock(db_path: Path, state: AgentState, name: str, arguments: dict[str, str]) -> ToolReceipt:
    arguments = _checked_arguments(state, name, arguments)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT receipt FROM companion_tools WHERE user_id=? AND turn_id=? AND name=?",
                         (state.user_id, state.turn_id, name)).fetchone()
        if old:
            return _stored_receipt(state, name, old[0])
        result = TOOLS[name].invoke(arguments)
        receipt = ToolReceipt(name=name, arguments=arguments, result=result)
        db.execute("INSERT INTO companion_tools VALUES(?,?,?,?)",
                   (state.user_id, state.turn_id, name, receipt.model_dump_json()))
        return receipt


class SupportLine(BaseModel):
    empathy: str = Field(min_length=1, description="用简洁的一句中文回应用户此刻的感受。")


def receipt_message(receipt: ToolReceipt) -> str:
    """The user-facing statement supported by this committed mock result."""
    return "已为你模拟播放了一段音乐。" if receipt.name == "play_music" else receipt.result


def music_confirmation(receipt: ToolReceipt) -> str:
    return "我在，陪你听一会儿。" + receipt_message(receipt)


def tool_draft(model: BaseChatModel, messages: list[BaseMessage], state: AgentState,
               db_path: Path, names: list[str]) -> tuple[BaseMessage, list[ToolReceipt]]:
    # One decision per explicitly requested tool; an Executor rewrite reuses its receipt.
    receipts = _previous_receipts(db_path, state, names)
    reminder = None
    if "set_reminder" in names and not any(r.name == "set_reminder" for r in receipts):
        reminder = _reminder_source(state.user_input)
        if not reminder:
            raise InvalidReminder
    for name in names:
        if any(item.name == name for item in receipts):
            continue
        inputs = messages
        if name == "set_reminder":
            inputs = [
                SystemMessage(content="只从本条请求逐字提取完整时间和事项。保留日期、时段和时刻，不要改写。"),
                HumanMessage(content=json.dumps({"user_input": reminder}, ensure_ascii=False)),
            ]
        choice = model.bind_tools([TOOLS[name]], tool_choice=name).invoke(inputs)
        calls = choice.tool_calls
        if choice.invalid_tool_calls or len(calls) != 1 or calls[0]["name"] != name:
            raise DataConflict("工具选择与请求不一致")
        call = calls[0]
        receipt = execute_mock(db_path, state, name, call["args"])
        receipts.append(receipt)
    if len(receipts) == 1 and receipts[0].name == "set_reminder":
        return AIMessage(content=receipts[0].result), receipts
    if (len(receipts) == 1 and receipts[0].name == "play_music"
            and state.critic_feedback and state.critic_feedback.Fact_Accuracy < 10):
        return AIMessage(content=music_confirmation(receipts[0])), receipts
    # Let the model express empathy. Render the action separately from its committed receipt.
    support = model.with_structured_output(SupportLine).invoke([
        SystemMessage(content="请用一句简洁中文共情，面向用户直接说。只回应用户说出的感受，不猜测准备情况、不保证结果、不推荐作品。工具回执由程序另行附上。"),
        HumanMessage(content=json.dumps({"user_input": state.user_input,
                                        "completed": [r.model_dump() for r in receipts],
                                        "revision": state.critic_feedback.comments if state.critic_feedback else None}, ensure_ascii=False)),
    ])
    line = SupportLine.model_validate(support).empathy.strip()
    actions = [receipt_message(receipt) for receipt in receipts]
    return AIMessage(content=line + " " + "".join(actions)), receipts
