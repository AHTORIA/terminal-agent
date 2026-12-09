"""Model configuration shared by the CLI and web interface."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pydantic import SecretStr

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI


def configured_model(settings: Mapping[str, str] | None = None) -> ChatOpenAI:
    from langchain_openai import ChatOpenAI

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
    return ChatOpenAI(
        model=name, base_url=base_url, api_key=SecretStr(key),
        use_responses_api=False, timeout=120, max_retries=1,
    )
