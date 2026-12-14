"""Validate configuration without initializing HTTP clients or loading provider SDKs."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True, repr=False)
class ModelSettings:
    name: str
    base_url: str | None
    api_key: str
    deepseek: bool


def resolve(settings: Mapping[str, str] | None = None) -> ModelSettings:
    config = os.environ if settings is None else settings
    name = config.get("OPENAI_MODEL", "").strip()
    if not name:
        raise ValueError("请设置 OPENAI_MODEL，指定服务提供的模型名。")
    base_url = config.get("OPENAI_BASE_URL") or config.get("OPENAI_API_BASE")
    host = urlsplit(base_url).hostname if base_url else None
    key = config.get("OPENAI_API_KEY", "").strip()
    if not key:
        if host in {"localhost", "127.0.0.1", "::1"}:
            key = "local-no-auth"  # 兼容本机免鉴权服务及 SDK 的非空密钥要求
        else:
            raise ValueError("请通过 OPENAI_API_KEY 配置模型服务的密钥。")
    return ModelSettings(name, base_url, key, host == "api.deepseek.com")


def configured_model(settings: Mapping[str, str] | None = None):
    """For UI callers. Keep core.model.configured_model as the single client factory."""
    from .model import configured_model as build_client

    return build_client(settings)


def local_target(settings: Mapping[str, str]) -> bool:
    """Limit the optional local runner to the literal loopback address it creates."""
    try:
        cfg = resolve(settings)
        parsed = urlsplit(cfg.base_url or "")
        return bool(parsed.port and cfg.base_url == f"http://127.0.0.1:{parsed.port}/v1"
                    and cfg.name == "echo-qwen")
    except ValueError:
        return False
