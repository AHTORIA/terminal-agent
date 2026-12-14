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

from core.graph import PlannerContext, build_graph
from core.explicit_scope import isolate
from core import next_private, model_pause, preference_controls as preferences
from core.grounding import SAFE_REPLY
from core.model import configured_model
from core.management import (contains_code, correct_memory, forget, list_memories, memory_action,
                             private_turn, set_care_enabled, get_revision, revision_for)
from core.schema import AgentState, ChatMessage, CriticUpdate, DataConflict, MemoryEntity, TurnInput, TurnOutput


def show_memories(label: str, memories: list[MemoryEntity]) -> None:
    if not memories:
        print(f"{label}：无")
    for memory in memories:
        print(f"{label}：{memory.key} = {memory.value}（来源轮次 {memory.source_turn_id}）")


def run_turn(
    graph: CompiledStateGraph[AgentState, PlannerContext, TurnInput, TurnOutput],
    context: PlannerContext, turn: TurnInput, show_memory: bool, trace: bool = False,
) -> str | None:
    """只执行一次图，从同一次运行中取出各稿评分和最终审查结果。"""
    if show_memory:
        print(f"轮次：{turn.turn_id}")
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
    except (DataConflict, sqlite3.IntegrityError):
        if trace:
            print('TRACE {"event":"data_conflict","route":"safe_reply"}')
        return SAFE_REPLY
    for update in updates:
        if trace:
            print("TRACE " + json.dumps(update, ensure_ascii=False, default=lambda value: value.model_dump()))
        if "memory" in update and show_memory:
            show_memories("提取记忆", update["memory"]["extracted_memories"])
            show_memories("检索命中", update["memory"]["retrieved_memories"])
        if "executor" in update:
            draft_count = update["executor"]["draft_count"]
        if "critic" in update:
            last_review = update["critic"]
            feedback = last_review["critic_feedback"]
            if feedback.local_check:
                print(f"本地核对 · {feedback.local_check}")
            else:
                print(f"模型自评（第 {draft_count} 稿） {feedback.score}/100　Fact_Accuracy={feedback.Fact_Accuracy}/10")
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


def manage(text: str, path: Path, user: str) -> bool | None:
    """Handle controls before model construction. True resets pending turns, None is ordinary chat."""
    if contains_code(text) or "echo1_" in text.lower() or "echo2_" in text.lower():
        print("请勿在聊天里粘贴恢复码。本条未发送。")
        return True
    if text == "/prefs":
        for line in preferences.describe(preferences.read(path,user)):
            print(line)
        print("用 /pref 调整，/memory 核对历史来源。")
        return False
    if text.casefold().startswith("/pref"):
        parts = text.split()
        try:
            slot, op = parts[1:3]
            if parts[0] == "/pref" and len(parts)==4 and op in preferences.DURATIONS:
                values = dict(value=parts[3],period=op)
                op = "set"
            elif (parts[0] == "/pref" and len(parts)==3 and op in ("undo_timed","undo_default")
                  or parts[0] == "/pref" and parts[2:]==["clear","confirm"]):
                values = {}
            else:
                raise ValueError
            snap = preferences.read(path,user)
            if slot not in preferences.SLOTS or op not in snap.operations(slot):
                raise ValueError
            new = preferences.apply(path,user,snap.token,slot,op,**values)
        except ValueError:
            print("未保存。/prefs 查看。/pref 项目 有效期 取值。项目与取值为 name 称呼、"
                  "length short|long、support listen|advice、care deny|allow。"
                  "有效期可选 today、2h、default。也可用 /pref 项目 undo_timed、"
                  "undo_default 或 clear confirm。")
            return False
        except DataConflict:
            print("档案或有效时间已变化。请用 /prefs 重新核对。")
            return True
        print("已更新偏好并重置对话。")
        for line in preferences.describe(new):
            print(line)
        return True
    if text == "/memory":
        for row in list_memories(path, user):
            print(row["source_turn_id"], row["recorded_on"], row["status"], row["value"])
        return False
    if text in ("/care on", "/care off"):
        set_care_enabled(path, user, text == "/care on")
    elif text == "/clear confirm":
        forget(path, user)
    elif text.startswith("/forget ") and len(text.split()) == 2:
        if forget(path, user, text.split()[1]) == 0:
            print("没有找到这个来源，请用 /memory 核对。")
            return True
    elif text.startswith("/edit ") and len(parts := text.split(maxsplit=2)) == 3:
        try:
            source = correct_memory(path, user, parts[1], parts[2])
        except ValueError:
            print("未修改。请核对来源、日期和内容。只能修改能确认归属的单条陈述。")
            return True
        print("已更新，新的来源轮次为", source)
    elif text.startswith(("/forget", "/edit", "/memory", "/care", "/clear")):
        print("用法为 /memory、/forget 来源轮次、/edit 来源轮次 新内容、/clear confirm、/care on 或 /care off。")
        return False
    elif action := memory_action(text):
        command = "/forget 来源轮次" if action == "forget" else "/edit 来源轮次 新内容"
        print(f"本条没有发送给模型，也没有更改记录。请用 /memory 核对，再输入 {command}。")
        return True
    else:
        return None
    print("已处理，当前对话上下文已重置。")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="情感陪伴多轮对话")
    parser.add_argument("--user-id", default=getpass.getuser(), help="记忆所属用户，默认使用本机登录用户名")
    parser.add_argument("--db", type=Path, default=Path("companion_memory.sqlite3"), help="SQLite 记忆库路径")
    parser.add_argument("--trace", action="store_true", help="输出本轮节点输入以外的状态更新及 Mock 工具回执")
    parser.add_argument("--deep-audit", action="store_true", help="增加逐句核验，会增加模型调用")
    parser.add_argument("--show-memory", action="store_true", help="展示本轮提取、检索结果及来源轮次")
    args = parser.parse_args(argv)
    if not args.user_id.strip():
        parser.error("--user-id 不能为空")
    context = graph = None
    revision = None
    history: list[ChatMessage] = []
    adjacent = None
    pending: TurnInput | None = None
    pending_token = None
    interactive = sys.stdin.isatty()
    if interactive:
        print("本终端使用明文 SQLite，用户编号只隔离数据，不负责登录鉴权。加密档案请用 Echo Studio。")
        print("输入消息开始对话，/prefs 对话偏好，/memory 查看记忆，/forget 来源轮次，/edit 来源轮次 新内容，"
              "/clear confirm 清空，/pause 暂停模型，/resume confirm 恢复，/care on 或 off，/exit 退出。")
    while True:
        try:
            text = input("你： " if interactive else "").strip()
        except EOFError:
            return int(pending is not None)
        except KeyboardInterrupt:
            return 130
        if not text:
            continue
        previous, adjacent = adjacent, None
        if text == "/exit":
            return int(pending is not None)
        try:
            observed = get_revision(args.db,args.user_id)
            if revision is not None and observed != revision:
                history.clear()
                pending = None
                print("记忆已在其他窗口更改，对话上下文已重置。")
            revision = observed
            stopped = model_pause.current(args.db, args.user_id)
            if text == "/resume confirm":
                if stopped:
                    model_pause.set_state(args.db, args.user_id, revision, resume=stopped)
                    revision = get_revision(args.db, args.user_id)
                    history.clear()
                    pending, pending_token = None, None
                    print(model_pause.ON)
                else:
                    print("当前没有暂停。")
                continue
            stop = "hold" if text == "/pause" else model_pause.request(text)
            restrict = not text.startswith("/") and model_pause.past_veto(text)
            isolated = model_pause.isolated(stopped)
            if (stop or restrict) and not contains_code(text):
                if stop == "hold" or (restrict and (isolated or not stopped)):
                    model_pause.set_state(args.db, args.user_id, revision, history_only=stop != "hold")
                    revision = get_revision(args.db, args.user_id)
                    history.clear()
                    print(model_pause.HOLD if stop == "hold" else model_pause.ISOLATED)
                    print("核对后可用 /resume confirm 恢复原来的使用权限。")
                else:
                    print(model_pause.SKIP)
                pending, pending_token = None, None
                if next_private.requested(text):
                    next_private.arm(args.db, args.user_id)
                continue
            if next_private.requested(text) and not contains_code(text):
                next_private.arm(args.db, args.user_id)
                pending, pending_token = None, None
                print(next_private.ACK)
                continue
            token = next_private.current(args.db, args.user_id)
            reset = manage(text, args.db, args.user_id)
            if reset:
                revision = get_revision(args.db,args.user_id)
        except (OSError, sqlite3.Error, DataConflict) as exc:
            print("无法核对本地记忆。" + error_summary(exc), file=sys.stderr)
            if not interactive:
                return 1
            reset = True
        if reset is not None:
            if reset:
                history.clear()
                pending = None
            continue
        if stopped and not isolated:
            print(model_pause.STOPPED + "可用 /memory 核对，/resume confirm 恢复。")
            continue
        if text == "/retry":
            if pending is None:
                print("当前没有待重试的轮次。")
                continue
            turn, token = pending, pending_token
        else:
            off_record = bool(token or isolated or private_turn(text))
            if token:
                print(next_private.NOTICE)
            turn = TurnInput(user_id=args.user_id, turn_id=uuid4().hex, off_record=off_record,
                             user_input=text, chat_history=[] if off_record else history.copy(),
                             adjacent_turn_id=None if off_record else previous)
        if context is None:
            try:
                context = PlannerContext(configured_model(), args.db, deep_audit=args.deep_audit)
            except ValueError as error:
                print(error_summary(error) if isinstance(error, ValidationError) else str(error), file=sys.stderr)
                return 2
            graph = build_graph()
        try:
            private = turn.off_record or private_turn(turn.user_input)
            try:
                reply = run_turn(graph, replace(context,session_revision=revision), turn,
                                 args.show_memory and not private, args.trace and not private)
            finally:
                observed, own = revision_for(args.db,args.user_id,turn.turn_id)
                if observed != revision:
                    history.clear()
                    revision = observed
                    if not own:
                        # Another process revoked the in-flight input. It must
                        # not enter the next request or a new pending retry.
                        raise DataConflict("会话版本已变化") from None
                    turn = turn.model_copy(update={"chat_history":[]})
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            print(error_summary(error), file=sys.stderr)
            if not interactive:
                return 1
            if isinstance(error,DataConflict):
                history.clear()
                pending = None
                print("记忆已变化，请重新发送当前请求。")
                continue
            pending, pending_token = turn, token
            print("输入 /retry 可用原轮次重试，也可以直接输入新消息。")
            continue
        pending = None
        if reply is None:
            print("最终回复：无（稿次已耗尽）。", flush=True)
        else:
            print(f"最终回复：{reply}", flush=True)
            if token:
                try:
                    next_private.finish(args.db, args.user_id, token)
                except (OSError, sqlite3.Error):
                    print("未能核对隐私开关，下一条消息也可能被单独处理。", file=sys.stderr)
                    return 1
            if not private and not isolate(turn.user_input):
                adjacent = turn.turn_id
                history.extend([ChatMessage(role="user", content=turn.user_input),
                                ChatMessage(role="assistant", content=reply)])


if __name__ == "__main__":
    raise SystemExit(main())
