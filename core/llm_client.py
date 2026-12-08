import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, DefaultHttpxClient, OpenAI
from pydantic import BaseModel, Field, SecretStr, ValidationError


LOG = logging.getLogger("agent.api")
PROJECT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    api_key: SecretStr
    base_url: str
    model: str
    timeout: float = Field(gt=0, le=600, allow_inf_nan=False)
    retries: int = Field(ge=0, le=3)
    json_schema_mode: bool = False
    database: Path

    @classmethod
    def load(cls, defaults: dict[str, str] | None = None):
        config = {**(defaults or {}), **dotenv_values(PROJECT / ".env", encoding="utf-8-sig"), **os.environ}
        required = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
        missing = [name for name in required if not (config.get(name) or "").strip()]
        if missing:
            raise ValueError("请在 .env 中填写 " + "、".join(missing))
        address = config["OPENAI_BASE_URL"].strip().rstrip("/")
        parts = urlsplit(address)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.query or parts.fragment):
            raise ValueError("OPENAI_BASE_URL 应为服务商的 HTTP(S) API 基址。")
        if parts.path.rstrip("/").endswith("/chat/completions"):
            raise ValueError("OPENAI_BASE_URL 请去掉末尾的 /chat/completions。")
        try:
            return cls(
                api_key=config["OPENAI_API_KEY"].strip(), base_url=address,
                model=config["OPENAI_MODEL"].strip(),
                timeout=config.get("LLM_TIMEOUT_SECONDS", "90"),
                retries=config.get("LLM_MAX_RETRIES", "1"),
                json_schema_mode=config.get("LLM_JSON_SCHEMA", "0"),
                database=PROJECT / (config.get("MEMORY_DB") or "data/memory.sqlite3"),
            )
        except ValidationError as exc:
            raise ValueError("请检查 LLM_TIMEOUT_SECONDS（大于 0、至多 600）、LLM_MAX_RETRIES（0 到 3）和 LLM_JSON_SCHEMA（0 或 1）。") from exc


class ModelFailure(Exception):
    """Safe to show in the terminal. Never includes request bodies or credentials."""


class LLMClient:
    def __init__(self, settings: Settings):
        self.model = settings.model
        self.json_schema_mode = settings.json_schema_mode
        local = urlsplit(settings.base_url).hostname in {"127.0.0.1", "localhost", "::1"}
        self.sdk = OpenAI(
            base_url=settings.base_url, api_key=settings.api_key.get_secret_value(),
            timeout=settings.timeout, max_retries=settings.retries,
            http_client=DefaultHttpxClient(trust_env=False) if local else None,
        )

    def close(self):
        self.sdk.close()

    def chat(self, system: str, user: str, *, schema: type[BaseModel] | None = None) -> str:
        options = {}
        if schema is not None and self.json_schema_mode:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
            }
        try:
            response = self.sdk.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **options,
            )
        except APITimeoutError as exc:
            raise ModelFailure("模型请求超时，请稍后重试或调高 LLM_TIMEOUT_SECONDS。") from exc
        except APIConnectionError as exc:
            raise ModelFailure("连接失败，请检查模型服务、网络和 OPENAI_BASE_URL。") from exc
        except APIStatusError as exc:
            advice = {
                401: "请检查 API 密钥。", 403: "请检查密钥权限和服务可用地区。",
                402: "请检查账户余额。", 404: "请检查基址和模型名。",
                429: "请检查额度或稍后重试。",
            }.get(exc.status_code, "请检查模型服务和配置，稍后重试。")
            raise ModelFailure(f"模型服务返回 HTTP {exc.status_code}。{advice}") from exc
        except APIError as exc:
            raise ModelFailure("模型接口异常，请确认服务支持 Chat Completions。") from exc
        choices = getattr(response, "choices", None)
        if not choices:
            raise ModelFailure("接口没有返回候选回复，请检查兼容服务的返回格式。")
        choice = choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise ModelFailure("模型输出被截断，请缩短输入或增大服务端上下文及输出上限。")
        content = getattr(getattr(choice, "message", None), "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ModelFailure("模型返回了空内容或非文本消息。")
        LOG.debug("model_response_received")
        return content.strip()
