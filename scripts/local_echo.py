"""Run Echo Studio against a local GGUF, never selecting an external provider."""
from __future__ import annotations

import argparse
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def process(command, env, health, key=""):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    child = subprocess.Popen(command, cwd=ROOT, env=env, creationflags=flags,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(health)
        if key:
            request.add_header("Authorization", "Bearer " + key)
        for _ in range(180):
            if child.poll() is not None:
                raise RuntimeError(f"{Path(command[0]).name} 退出，返回码 {child.returncode}")
            try:
                with opener.open(request, timeout=1) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("本机服务启动超时")
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--profiles-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--encoder", type=Path, help="local bge-small-zh-v1.5 directory")
    parser.add_argument("--no-browser", action="store_true", help="print URL and wait for Ctrl+C")
    parser.add_argument("--cpu", action="store_true", help="CPU only, for machines without a free GPU")
    parser.add_argument("--stop-file", type=Path, help="exit if this previously absent file appears")
    parser.add_argument("--ready-file", type=Path, help="create a fresh file with the loopback URL")
    args = parser.parse_args()
    if any(p and p.exists() for p in (args.stop_file, args.ready_file)):
        parser.error("控制文件已存在。请核对服务是否已在运行。")
    if args.encoder:
        from importlib import import_module
        sys.path.insert(0, str(ROOT))
        module = import_module("examples.emotional-companion.core.episode_encoder")
        module.load_encoder(str(args.encoder.resolve()))
    if not (args.server.is_file() and args.model.is_file()):
        parser.error("缺少 llama-server 或模型权重，请核对参数。")
    # Streamlit Secrets would take precedence over environment variables in app.py.
    if any((p / ".streamlit" / "secrets.toml").is_file() for p in (ROOT, Path.home())):
        parser.error("检测到可能覆盖本地模型的 Streamlit Secrets 配置。请使用独立运行环境。")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("OPENAI_", "LANGCHAIN_", "LANGSMITH_", "ECHO_", "STREAMLIT_", "LLAMA_", "OTEL_"))
           and k.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "PYTHONPATH", "PYTHONHOME"}}
    model_port = port()
    model_url = f"http://127.0.0.1:{model_port}"
    key = secrets.token_hex(32)
    env.update(NO_PROXY="127.0.0.1,localhost", OPENAI_MODEL="echo-qwen", OPENAI_BASE_URL=model_url + "/v1",
               ECHO_LOCAL="1", ECHO_PROFILES="1", ECHO_PROFILE_DIR=str(args.profiles_dir.resolve()),
               LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    if args.encoder:
        env["ECHO_BOOK_ENCODER"] = str(args.encoder.resolve())
    cmd = [str(args.server.resolve()), "-m", str(args.model.resolve()), "--host", "127.0.0.1",
           "--port", str(model_port), "-c", "12288", "-np", "1", "-ngl", "0" if args.cpu else "99",
           "--temp", "0.35", "--seed", "1729", "--alias", "echo-qwen",
           "--no-ui", "--no-slots", "--cache-ram", "0", "--no-cache-prompt", "--log-disable"]
    if args.cpu:
        cmd.extend(["--device", "none", "--threads", "4", "--threads-batch", "4"])
    print("正在加载本地模型…", flush=True)
    with process(cmd, dict(env, LLAMA_API_KEY=key), model_url + "/health", key) as backend:
        web_port = port()
        url = f"http://127.0.0.1:{web_port}"
        streamlit = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true",
                     "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
                     "--server.address=127.0.0.1", f"--server.port={web_port}"]
        with process(streamlit, dict(env, OPENAI_API_KEY=key), url + "/_stcore/health") as web:
            if args.smoke_test:
                print("本机模型和网页服务就绪。")
                return
            print(f"Echo Studio 已就绪，请打开 {url} 。按 Ctrl+C 关闭服务。", flush=True)
            if args.ready_file:
                with args.ready_file.open("x", encoding="ascii") as out:
                    out.write(url)
            if not args.no_browser:
                webbrowser.open(url)
            while backend.poll() is None and web.poll() is None:
                if args.stop_file and args.stop_file.exists():
                    return
                time.sleep(.5)
            raise RuntimeError("本机服务意外停止，已同时关闭另一端。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
