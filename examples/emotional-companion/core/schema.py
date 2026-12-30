import re
from typing import Annotated, Final, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


PASS_SCORE: Final[int] = 80
MAX_DRAFTS: Final[int] = 3  # 包含初稿，最多重写两次
Text = Annotated[str, Field(min_length=1)]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: Text


class MemoryEntity(BaseModel):
    key: Text             # 用户范围内的稳定键，如 preferred_name
    value: Text
    source_turn_id: Text  # 提供这一信息的原始轮次


class DataConflict(ValueError):
    """持久化状态或节点结果互相矛盾，终端应隐藏内部数据。"""


class InvalidReminder(DataConflict):
    """A local input check failed before any tool ran. Never echo raw arguments."""
    reply = "提醒未设置。请确认一个有效的日期或时间，每次只安排一件事。"


class ToolReceipt(BaseModel):
    name: Literal["play_music", "set_reminder"]
    arguments: dict[str, str]
    result: Text


class CareTask(BaseModel):
    key: Text
    quote: Text
    source_turn_id: Text
    due_on: str


class ResponsePlan(BaseModel):
    intent: Text          # 用户这一轮想得到什么
    tone: Text            # 回复应采用的基调
    steps: list[Text] = Field(min_length=1)
    personal_fact_query: bool = False  # 回忆已发生的具体事实，与寻求建议或倾诉分开


class CriticFeedback(BaseModel):
    Fact_Accuracy: int = Field(default=10, ge=0, le=10, strict=True)
    score: int = Field(ge=0, le=100, strict=True)
    comments: Text        # 给出评分理由，退回时写明具体修改要求

    @property
    def approved(self) -> bool:
        return self.score >= PASS_SCORE and self.Fact_Accuracy == 10


_THIS_MESSAGE = r"(?:这一?条|本条)(?:消息|信息)?"
_REFUSE = r"(?:不要|别|不用|勿)"
_STORE = r"(?:保存|记录|记住|记|存)(?:下来)?"
_MEMORY_DESTINATION = r"(?:到|进|入|在)(?:你的)?(?:长期|个人)?记忆[里中]?"
_TEMPORARY = re.compile(
    rf"^(?:请你?)?(?:{_THIS_MESSAGE}(?:请你?)?{_REFUSE}{_STORE}"
    rf"|{_REFUSE}(?:[把将]{_THIS_MESSAGE}{_STORE}|{_STORE}{_THIS_MESSAGE}))"
    rf"(?:{_MEMORY_DESTINATION})?(?:$|[，,。.!！:：；;\n])"
)


class TurnInput(BaseModel):
    user_id: Text         # 由调用方从已认证会话注入
    turn_id: Text         # 同一轮的重试复用此 ID
    user_input: Text
    chat_history: list[ChatMessage] = Field(default_factory=list)

    @property
    def temporary(self) -> bool:
        """A direct leading opt-out at the CLI and web entrances, not a quoted example."""
        return bool(_TEMPORARY.match(re.sub(r"[^\S\n]+", "", self.user_input.strip())))


class AgentState(TurnInput):
    """一次图运行处理一轮输入。chat_history 只含此前已完成的对话。"""

    extracted_memories: list[MemoryEntity] = Field(default_factory=list)
    retrieved_memories: list[MemoryEntity] = Field(default_factory=list)
    plan: ResponsePlan | None = None
    care_task: CareTask | None = None
    stored_turn: bool = False  # 由完成记忆事务后的 Proactive_Check 设置
    tool_receipts: list[ToolReceipt] = Field(default_factory=list)
    draft_response: Text | None = None
    draft_count: int = Field(default=0, ge=0, le=MAX_DRAFTS)
    critic_feedback: CriticFeedback | None = None
    final_response: Text | None = None


# 以下四种局部更新分别限定每个节点负责写入的字段。
class PlannerUpdate(TypedDict):
    plan: ResponsePlan


class MemoryUpdate(TypedDict):
    extracted_memories: list[MemoryEntity]
    retrieved_memories: list[MemoryEntity]


class ToolUpdate(TypedDict, total=False):
    tool_receipts: list[ToolReceipt]


class ExecutorUpdate(ToolUpdate):
    draft_response: Text
    draft_count: int


class CriticUpdate(TypedDict):
    critic_feedback: CriticFeedback
    final_response: Text | None


class TurnOutput(TypedDict):
    final_response: Text | None  # 正常结束时，None 表示达到稿次上限仍未通过
