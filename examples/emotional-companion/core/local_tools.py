"""Local mock tools. Only their SQLite receipts represent successful execution."""
import json
import re
from contextlib import closing

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .schema import AgentState, DataConflict, ToolReceipt
from .storage import Database, connect
from . import music_record


@tool
def play_music(mood: str) -> str:
    """根据当前心情模拟播放一段音乐。mood 是简短心情描述。"""
    return music_record.result(music_record.category(mood))


@tool
def set_reminder(time: str, task: str) -> str:
    """在本地模拟设置提醒。time 和 task 须逐字摘自本轮用户请求。"""
    return f"已模拟设置提醒：{time}，{task}。"


TOOLS = {t.name: t for t in (play_music, set_reminder)}
_INTENTS = {
    "play_music": re.compile(r"(?:放|播|播放|听)(?:一|点|段|首|个|些|轻|舒缓|放松|音乐|歌){0,8}(?:歌|音乐|曲)|来首歌"),
    "set_reminder": re.compile(r"提醒我|帮我.{0,6}提醒|设置.{0,6}提醒|设(?:一)?个提醒"),
}
_SKIP = re.compile(r"别|不要|不用|无需|不想|不必|取消|怎么(?:用|设置)|如何")
_TIME = re.compile(r"\d{1,2}[:：]\d{2}|[零一二三四五六七八九十两\d]+[点时分]|今天|明天|后天|早上|晚上|下午|周[一二三四五六日天]|\d{4}-\d\d-\d\d")


def requested_tools(text: str) -> list[str]:
    text = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"', "", text)
    selected = []
    for sentence in re.split(r"[。！？!?；;\n]", text):
        if re.search(r"假如|如果|他说|她说|他让我|她让我|举例|比如说", sentence):
            continue
        for clause in re.split(r"[，,]", sentence):
            for name, pattern in _INTENTS.items():
                if name in selected or not pattern.search(clause) or _SKIP.search(clause):
                    continue
                if name == "set_reminder" and not _TIME.search(sentence) and not re.search(r"设置|设个|设一个", clause):
                    continue  # “提醒我上次在哪家餐厅”是事实询问。
                selected.append(name)
    return selected


def execute_mock(db_path: Database, state: AgentState, name: str, arguments: dict[str, str]) -> ToolReceipt:
    if name not in requested_tools(state.user_input):
        raise DataConflict("工具不在本轮请求范围内")
    expected = {"mood"} if name == "play_music" else {"time", "task"}
    if set(arguments) != expected or not all(isinstance(v, str) and 0 < len(v.strip()) <= 160 for v in arguments.values()):
        raise DataConflict("工具参数无效")
    if name == "play_music":
        arguments = {"mood": music_record.category(state.user_input)}
    if name == "set_reminder" and "提醒我" in arguments["task"]:
        task = arguments["task"].split("提醒我", 1)[1].strip(" ，,。")
        arguments = {**arguments, "task": task.removeprefix(arguments["time"]).strip()}
    if name == "set_reminder" and (not arguments["task"] or not _TIME.search(arguments["time"])
                                   or not all(value in state.user_input for value in arguments.values())):
        raise DataConflict("提醒缺少用户提供的时间或事项")
    with closing(connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM memory_turns WHERE user_id=? AND turn_id=?",
                          (state.user_id, state.turn_id)).fetchone():
            raise DataConflict("记忆已被清除，旧轮次不能再写入工具回执")
        old = db.execute("SELECT receipt FROM companion_tools WHERE user_id=? AND turn_id=? AND name=?",
                         (state.user_id, state.turn_id, name)).fetchone()
        if old:
            raw = music_record.safe(old[0]) if name == "play_music" else old[0]
            if name == "play_music" and "legacy" in json.loads(raw):
                raise DataConflict("旧回执缺少可核验的曲风，不能重试")
            return ToolReceipt.model_validate_json(raw)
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
               db_path: Database, names: list[str]) -> tuple[BaseMessage, list[ToolReceipt]]:
    # One decision per explicitly requested tool; an Executor rewrite reuses its receipt.
    receipts = list(state.tool_receipts)
    for name in names:
        if any(item.name == name for item in receipts):
            continue
        choice = model.bind_tools([TOOLS[name]], tool_choice=name).invoke(messages)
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
