from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Preference(BaseModel):
    """A stable topic and a verbatim excerpt from the current user message."""

    model_config = ConfigDict(extra="forbid")
    key: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preferences: list[Preference] = Field(max_length=8)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AgentState(BaseModel):
    user_text: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list)
    plan: str = ""
    preferences: list[Preference] = Field(default_factory=list)
    draft: str = ""
    answer: str = ""
    error: str = ""
    reviewed: bool = False
    status: str = ""
