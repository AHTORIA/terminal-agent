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
    recorded_on: str = ""  # 用户陈述时间，旧数据库未知
    event_on: str = ""     # 原话能确定的事件日期，否则采用陈述时间
    historical: bool = False
    kind: str = "fact"


class DataConflict(ValueError):
    """持久化状态或节点结果互相矛盾，终端应隐藏内部数据。"""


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
    care_scope: Literal["skip", "same_topic", "open_chat"] = "skip"


class CriticFeedback(BaseModel):
    Fact_Accuracy: int = Field(default=10, ge=0, le=10, strict=True)
    score: int = Field(ge=0, le=100, strict=True)
    comments: Text        # 给出评分理由，退回时写明具体修改要求
    local_check: str = ""  # Display a verified local outcome separately from model ratings.

    @property
    def approved(self) -> bool:
        return self.score >= PASS_SCORE and self.Fact_Accuracy == 10


class TurnInput(BaseModel):
    user_id: Text         # 由调用方从已认证会话注入
    turn_id: Text         # 同一轮的重试复用此 ID
    user_input: Text
    off_record: bool = False  # Caller-bound privacy scope, including retries.
    chat_history: list[ChatMessage] = Field(default_factory=list)
    adjacent_turn_id: str | None = None  # Immediate completed public turn in this same conversation.


class ReplySettings(BaseModel):
    """Turn-local view of conversational settings. Never stored in the model's transcript."""

    active: dict[str, str] = Field(default_factory=dict)
    sources: dict[str, int] = Field(default_factory=dict)
    temporary: list[str] = Field(default_factory=list)
    due: int | None = None
    changed: list[str] = Field(default_factory=list)
    correction: bool = False
    isolate_history: bool = False
    notice: str = ""


class AgentState(TurnInput):
    """一次图运行处理一轮输入。chat_history 只含此前已完成的对话。"""

    extracted_memories: list[MemoryEntity] = Field(default_factory=list)
    retrieved_memories: list[MemoryEntity] = Field(default_factory=list)
    plan: ResponsePlan | None = None
    settings: ReplySettings | None = None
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
