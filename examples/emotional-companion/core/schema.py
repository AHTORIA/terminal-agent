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


class ResponsePlan(BaseModel):
    intent: Text          # 用户这一轮想得到什么
    tone: Text            # 回复应采用的基调
    steps: list[Text] = Field(min_length=1)


class CriticFeedback(BaseModel):
    score: int = Field(ge=0, le=100, strict=True)
    comments: Text        # 给出评分理由，退回时写明具体修改要求

    @property
    def approved(self) -> bool:
        return self.score >= PASS_SCORE


class TurnInput(BaseModel):
    user_id: Text         # 由调用方从已认证会话注入
    turn_id: Text         # 同一轮的重试复用此 ID
    user_input: Text
    chat_history: list[ChatMessage] = Field(default_factory=list)


class AgentState(TurnInput):
    """一次图运行处理一轮输入。chat_history 只含此前已完成的对话。"""

    extracted_memories: list[MemoryEntity] = Field(default_factory=list)
    retrieved_memories: list[MemoryEntity] = Field(default_factory=list)
    plan: ResponsePlan | None = None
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


class ExecutorUpdate(TypedDict):
    draft_response: Text
    draft_count: int


class CriticUpdate(TypedDict):
    critic_feedback: CriticFeedback
    final_response: Text | None


class TurnOutput(TypedDict):
    final_response: Text | None  # 正常结束时，None 表示达到稿次上限仍未通过
