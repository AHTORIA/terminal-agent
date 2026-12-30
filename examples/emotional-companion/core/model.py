"""Model configuration shared by the CLI and web interface."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal
from urllib.parse import urlsplit

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr


class DeepSeekChat(ChatOpenAI):
    """Use JSON Output for schema data and reserve named calls for real tools."""

    def with_structured_output(
        self, schema: dict[str, Any] | type | None = None, *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_mode",
        **kwargs: Any,
    ) -> Runnable:
        parser = super().with_structured_output(schema, method=method, **kwargs)
        if method != "json_mode" or not isinstance(schema, type) or not issubclass(schema, BaseModel):
            return parser
        instructions = (
            "请只输出一个符合下列 JSON Schema 的 JSON 对象。填写字段值；不要复述 Schema 或添加代码围栏。\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        )

        def describe_schema(value: LanguageModelInput) -> list[BaseMessage]:
            messages = self._convert_input(value).to_messages()
            if messages and isinstance(messages[0], SystemMessage) and isinstance(messages[0].content, str):
                first = messages[0].model_copy(update={"content": messages[0].content + "\n\n" + instructions})
                return [first, *messages[1:]]
            return [SystemMessage(content=instructions), *messages]

        # A syntactically valid JSON object can still miss a required field.
        # Retry only this read-only model call, never the graph or a tool action.
        return RunnableLambda(describe_schema) | parser.with_retry(
            retry_if_exception_type=(OutputParserException,), stop_after_attempt=2, wait_exponential_jitter=False)


@dataclass(frozen=True)
class PreparedChat:
    """Validated settings for a web session. Local actions need no SDK client."""
    backend: type[ChatOpenAI]
    options: dict[str, Any] = field(repr=False)

    @cached_property
    def client(self) -> ChatOpenAI:
        return self.backend(**self.options)


def configured_model(settings: Mapping[str, str] | None = None, *, defer: bool = False) -> ChatOpenAI | PreparedChat:
    config = os.environ if settings is None else settings
    name = config.get("OPENAI_MODEL", "").strip()
    if not name:
        raise ValueError("请设置 OPENAI_MODEL，指定服务提供的模型名。")
    base_url = config.get("OPENAI_BASE_URL") or config.get("OPENAI_API_BASE")
    key = config.get("OPENAI_API_KEY", "").strip()
    if not key:
        if base_url and urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
            key = "local-no-auth"  # 兼容本机免鉴权服务及 SDK 的非空密钥要求
        else:
            raise ValueError("请通过 OPENAI_API_KEY 配置模型服务的密钥。")
    options = dict(
        model=name, base_url=base_url, api_key=SecretStr(key),
        use_responses_api=False, timeout=120, max_retries=1,
    )
    backend = ChatOpenAI
    if base_url and urlsplit(base_url).hostname == "api.deepseek.com":
        # DeepSeek accepts named tools in non-thinking mode. Use the same mode
        # across the graph, including the Executor's explicit music/reminder tools.
        backend = DeepSeekChat
        options.update(extra_body={"thinking": {"type": "disabled"}},
                       disabled_params={"parallel_tool_calls": None})
    prepared = PreparedChat(backend, options)
    return prepared if defer else prepared.client
