"""Local mock tools. Only their SQLite receipts represent successful execution."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .directives import Reminder, requests, withdrawn_reminder_reply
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


def requested_tools(text: str) -> list[str]:
    return list(requests(text))


def _one_reminder(text: str) -> Reminder | None:
    candidates = requests(text).get("set_reminder", [])
    if len(candidates) == 1 and candidates[0].when and candidates[0].task:
        return candidates[0]
    return None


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
        request = _one_reminder(state.user_input)
        if not request or not request.accepts(arguments["time"], arguments["task"]):
            raise DataConflict("提醒时间和完整事项需要来自同一条明确请求")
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
        request = _one_reminder(state.user_input)
        if not request:
            raise InvalidReminder
        reminder = request.source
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
