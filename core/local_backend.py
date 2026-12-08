"""Optional, on-demand loopback backend for the preinstalled Windows copy."""

import os
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from .llm_client import PROJECT


@contextmanager
def bundled_settings():
    server = PROJECT / ".local/bin/llama-server.exe"
    weights = PROJECT / ".local/qwen.gguf"
    has_config = (PROJECT / ".env").exists() or any(
        key in os.environ for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
    )
    if has_config or not (server.is_file() and weights.is_file()):
        yield {}
        return

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    token = secrets.token_urlsafe(32)
    alias = "Qwen2.5-1.5B-Instruct"
    print(f"正在本机加载 {alias} …", flush=True)
    process = subprocess.Popen(
        [str(server), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
         "--alias", alias, "--ctx-size", "8192", "--parallel", "1", "--no-webui",
         "--threads", str(min(os.cpu_count() or 2, 8)), "--temp", "0"],
        env={**os.environ, "LLAMA_API_KEY": token},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        opener = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"本地模型服务提前退出，退出码 {process.returncode}。")
            try:
                with opener.open(base + "/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except (URLError, OSError):
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError("等待本地模型加载超时，请检查可用内存。")
        yield {"OPENAI_BASE_URL": base + "/v1", "OPENAI_API_KEY": token,
               "OPENAI_MODEL": alias, "LLM_JSON_SCHEMA": "1"}
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
