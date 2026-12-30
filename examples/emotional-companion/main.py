"""多轮情感陪伴 CLI。模型配置使用 OPENAI_MODEL、OPENAI_API_KEY 和 OPENAI_BASE_URL。"""

from __future__ import annotations

import argparse
import getpass
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

from core import name_control, send_control
from core.graph import PlannerContext, build_graph
from core.grounding import SAFE_REPLY
from core.local_tools import withdrawn_reminder_reply
from core.model import configured_model
from core.schema import AgentState, ChatMessage, CriticUpdate, DataConflict, InvalidReminder, MemoryEntity, TurnInput, TurnOutput


def show_memories(label: str, memories: list[MemoryEntity]) -> None:
    if not memories:
        print(f"{label}：无")
    for memory in memories:
        print(f"{label}：{memory.key} = {memory.value}（来源轮次 {memory.source_turn_id}）")


def run_turn(
    graph: CompiledStateGraph[AgentState, PlannerContext, TurnInput, TurnOutput],
    context: PlannerContext, turn: TurnInput, show_memory: bool, trace: bool = False,
) -> str | None:
    """先处理本轮已撤回的提醒请求，其余输入只执行一次图。"""
    if show_memory:
        print(f"轮次：{turn.turn_id}")
    if reply := withdrawn_reminder_reply(turn.user_input):
        if trace:
            print('TRACE {"event":"withdrawn_reminder","route":"local"}')
        return reply
    last_review: CriticUpdate | None = None
    draft_count = 0
    try:
        updates = list(graph.stream(turn, context=context, stream_mode="updates"))
        draft = None
        for event in updates:
            if "executor" in event:
                draft = event["executor"]["draft_response"]
            if "critic" in event:
                review = event["critic"]
                expected = draft if review["critic_feedback"].approved else None
                if review["final_response"] != expected or draft is None:
                    raise DataConflict("终端交付与审查结果不一致")
    except InvalidReminder:
        if trace:
            print('TRACE {"event":"invalid_reminder","route":"clarify"}')
        return InvalidReminder.reply
    except (DataConflict, sqlite3.IntegrityError):
        if trace:
            print('TRACE {"event":"data_conflict","route":"safe_reply"}')
        return SAFE_REPLY
    for update in updates:
        if trace:
            # History filtering is an internal update. Never echo transcripts to traces.
            trace_update = {node: {k: v for k, v in data.items() if k != "chat_history"}
                            for node, data in update.items()}
            print("TRACE " + json.dumps(trace_update, ensure_ascii=False, default=lambda value: value.model_dump()))
        if "memory" in update and show_memory:
            show_memories("提取记忆", update["memory"]["extracted_memories"])
            show_memories("检索命中", update["memory"]["retrieved_memories"])
        if "executor" in update:
            draft_count = update["executor"]["draft_count"]
        if "critic" in update:
            last_review = update["critic"]
            feedback = last_review["critic_feedback"]
            print(f"审查（第 {draft_count} 稿）：{feedback.score}/100　Fact_Accuracy={feedback.Fact_Accuracy}/10")
    if last_review is None:
        raise RuntimeError("图已结束，但缺少审查结果。")
    return last_review["final_response"]


def error_summary(error: Exception) -> str:
    # 供应商错误的原始响应可能包含密钥片段或提示词，终端仅显示诊断所需的信息。
    if isinstance(error, APIStatusError):
        return f"模型服务返回 HTTP {error.status_code}，请核对鉴权、模型名和结构化输出支持。"
    if isinstance(error, APIConnectionError):
        return "连接模型服务失败或超时，请核对服务地址与运行状态。"
    if isinstance(error, ValidationError):
        return "模型结果不符合节点的结构化输出契约。"
    return f"本轮执行失败（{type(error).__name__}）。"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="情感陪伴多轮对话")
    parser.add_argument("--user-id", default=getpass.getuser(), help="记忆所属用户，默认使用本机登录用户名")
    parser.add_argument("--db", type=Path, default=Path("companion_memory.sqlite3"), help="SQLite 记忆库路径")
    parser.add_argument("--trace", action="store_true", help="输出本轮节点输入以外的状态更新及 Mock 工具回执")
    parser.add_argument("--show-memory", action="store_true", help="展示本轮提取、检索结果及来源轮次")
    parser.add_argument("--current-only", action="store_true", help="逐条独立发送，不带历史、不读写记忆库、不执行模拟工具")
    args = parser.parse_args(argv)
    if not args.user_id.strip():
        parser.error("--user-id 不能为空")
    try:
        context = PlannerContext(configured_model(), args.db, current_only=args.current_only)
    except ValueError as error:
        print(error_summary(error) if isinstance(error, ValidationError) else str(error), file=sys.stderr)
        return 2

    graph = build_graph()
    history: list[ChatMessage] = []
    pending: TurnInput | None = None
    paused = False
    interactive = sys.stdin.isatty()
    if interactive:
        print("输入消息开始对话，/pause 暂停发送，/resume confirm 恢复，/exit 退出。")
    while True:
        try:
            text = input("你： " if interactive else "").strip()
        except EOFError:
            return int(pending is not None)
        except KeyboardInterrupt:
            return 130
        if not text:
            continue
        if text == "/exit":
            return int(pending is not None)
        if text == "/resume confirm":
            paused = False
            print("已恢复发送。原有对话历史和记忆可再次使用。")
            continue
        if paused or text == "/resume":
            print("已暂停发送。输入 /resume confirm 恢复。" if paused else "当前未暂停。")
            continue
        veto = send_control.request(text)
        if veto == "pause":
            paused, pending = True, None
            print(send_control.PAUSED + "仅限本次运行，已清除待重试消息。输入 /resume confirm 恢复。")
            continue
        if veto == "skip":
            print(send_control.SKIPPED)
            continue
        if text == "/retry":
            if pending is None:
                print("当前没有待重试的轮次。")
                continue
            turn = pending
        else:
            turn = TurnInput(user_id=args.user_id, turn_id=uuid4().hex,
                             user_input=text, chat_history=history.copy())
        temporary = turn.temporary
        if temporary:
            print("本条仍发送给模型，不读写记忆、不加入聊天历史。终端或服务商可能留存内容。")
            pending = None
            turn = turn.model_copy(update={"chat_history": []})
        try:
            if temporary:
                reply = run_turn(graph, replace(context, current_only=True), turn, False)
            else:
                observation = None if args.current_only else name_control.Observation(turn, retire_lookups=True)
                reply = run_turn(graph, replace(context, observation=observation), turn, args.show_memory, args.trace)
                if observation:
                    observation.finish(args.db)
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            print(error_summary(error), file=sys.stderr)
            if not interactive:
                return 1
            if temporary:
                print("本条未保留重试内容。")
                continue
            pending = turn
            print("输入 /retry 可用原轮次重试，也可以直接输入新消息。")
            continue
        pending = None
        if reply is None:
            print("最终回复：无（稿次已耗尽）。", flush=True)
        else:
            print(f"最终回复：{reply}", flush=True)
            if not (args.current_only or temporary):
                history.extend(
                    ChatMessage(role=role, content=value, name_version=turn.history_version or 0,
                                memory_id=turn.turn_id)
                    for role, value in (("user", turn.user_input), ("assistant", reply))
                )


if __name__ == "__main__":
    raise SystemExit(main())
