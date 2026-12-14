"""Model configuration shared by the CLI and web interface."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from .model_settings import resolve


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


def configured_model(settings: Mapping[str, str] | None = None) -> ChatOpenAI:
    config = resolve(settings)
    options = dict(
        model=config.name, base_url=config.base_url, api_key=SecretStr(config.api_key),
        use_responses_api=False, timeout=120, max_retries=1,
    )
    if settings is not None and settings.get("ECHO_LOCAL") == "1":
        from .model_settings import local_target
        if not local_target(settings):
            raise ValueError("本机对话仅允许本地启动器的模型地址。")
        import httpx
        options.update(timeout=180, max_retries=0, temperature=.35, top_p=.9, seed=1729,
                       max_tokens=512, http_client=httpx.Client(trust_env=False, follow_redirects=False),
                       http_async_client=httpx.AsyncClient(trust_env=False, follow_redirects=False))
    if config.deepseek:
        # DeepSeek accepts named tools in non-thinking mode. Use the same mode
        # across the graph, including the Executor's explicit music/reminder tools.
        return DeepSeekChat(**options, extra_body={"thinking": {"type": "disabled"}},
                            disabled_params={"parallel_tool_calls": None})
    return ChatOpenAI(**options)
