"""Explicit read, preview and confirm. Never send these controls through chat."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import streamlit as st

from . import fact_control as facts
from .schema import MANUAL_SUPPORT, DataConflict


def _label(row) -> str:
    return "手动陪伴偏好" if row.key == MANUAL_SUPPORT else row.key


def clear() -> None:
    for key in ("fact_view", "fact_rows", "fact_selection", "fact_replacement", "fact_preview",
                "fact_notice", "fact_error", "fact_inline", "fact_result"):
        st.session_state.pop(key, None)


def _allowed() -> bool:
    state = st.session_state
    return not (state.current_only or state.reference_lines or state.get("sending_paused", False))


def _open() -> None:
    clear()
    if _allowed():
        st.session_state.fact_inline = True


def offer() -> None:
    """No inferred target or original request is retained."""
    if not _allowed():
        st.info("本条没有删除记录，也未发给模型。请回到没有附件的个人对话，核对要移除的记录。")
        return
    st.info("本条没有删除记录，也未发给模型。请先选择并核对一条记录。称呼请在侧栏单独管理。")
    st.button("核对要移除的记忆", key="fact_open", on_click=_open)


def inline_open() -> bool:
    if st.session_state.get("fact_inline"):
        if _allowed():
            return True
        clear()
    return False


def display_result() -> None:
    result = st.session_state.pop("fact_result", None)
    if result:
        ok, message = result
        (st.success if ok else st.warning)(message)


def _db() -> Path:
    return Path(st.session_state.storage.name) / "memory.sqlite3"


def _confirm(reset) -> None:
    state = st.session_state
    preview = state.pop("fact_preview", None)
    inline = inline_open()
    if (not preview or not (inline or state.get("fact_view")) or state.current_only or state.reference_lines):
        return
    selected, value = preview
    if inline and value is not None:
        clear()
        return
    try:
        facts.apply(_db(), state.visitor, selected, value)
    except DataConflict:
        clear()
        state.fact_error = "记录已变化，未提交更改。请重新打开列表核对。"
    except (ValueError, sqlite3.Error, OSError):
        clear()
        state.fact_error = "未能确认更改，请重新打开列表核对。"
    else:
        reset()
        state.fact_notice = "已移除所选记录。" if value is None else "已更正所选记录。"
    if inline:
        ok = "fact_notice" in state
        state.fact_result = (ok, state.pop("fact_notice" if ok else "fact_error"))


def panel(reset, *, retention=None) -> None:
    state = st.session_state
    if state.current_only or state.reference_lines:
        clear()
        return
    if note := state.pop("fact_notice", ""):
        st.success(note)
    if error := state.pop("fact_error", ""):
        st.warning(error)
    # A chat or a second client may have changed the selected row while the
    # preview was open. Do not display a stale value as the current record.
    # apply() separately checks the snapshot inside the write transaction.
    inline = inline_open()
    if inline:
        st.caption("选择要移除的记录。退出核对后可继续聊天。")
        st.button("返回聊天", key="fact_back", on_click=clear)
    if (inline or state.get("fact_view")) and "fact_rows" in state:
        try:
            changed = state.fact_rows != facts.listed(_db(), state.visitor)
        except (ValueError, OSError, sqlite3.Error):
            clear()
            st.warning("无法核实当前记录，已关闭旧预览。请稍后重试。")
            return
        if changed:
            clear()
            st.info("个人记录已变化，旧预览已关闭。请重新打开列表核对。")
            if inline:
                return
    if not inline and not st.checkbox("查看或更改其他记忆", key="fact_view"):
        state.pop("fact_rows", None)
        state.pop("fact_preview", None)
        return
    st.caption("当前个人记录，不含称呼、待办或工具。查看和编辑不发给模型。"
               "之后正常对话可能引用并发送更正后的内容。关闭再打开可刷新列表。")
    if "fact_rows" not in state:
        try:
            state.fact_rows = facts.listed(_db(), state.visitor)
        except (ValueError, OSError, sqlite3.Error):
            st.warning("未能读取记录，请稍后再试。")
            return
    if not state.fact_rows:
        st.caption("没有可管理的其他记忆。")
        return
    if preview := state.get("fact_preview"):
        row, value = preview
        st.caption("将移除此记录" if value is None else "将更正此记录")
        st.text(_label(row))
        st.text(row.value)
        if retention is None:
            st.text("来源 " + row.source)
        elif value is not None:
            st.caption("更正后按你确认的新内容长期保留，仍可移除。")
        if value is not None:
            st.caption("新内容")
            st.text(value)
        st.warning("确认后清空本页聊天和选曲，停用本用户的旧重试。仅改所选记录，"
                   "不会清除其他事实、已发送请求、工具回执或备份。")
        st.button("确认移除所选记录" if value is None else "确认更正所选记录",
                  key="fact_commit", on_click=_confirm, args=(reset,))
        if st.button("放弃本次更改", key="fact_discard"):
            state.pop("fact_preview", None)
            st.rerun()
        return
    rows = state.fact_rows
    index = st.selectbox("选择一条记录", range(len(rows)), key="fact_selection", index=None if inline else 0,
                         placeholder="请选择要移除的记录" if inline else "选择一条记录",
                         format_func=lambda i: f"{i+1} · {_label(rows[i])[:48]} · {rows[i].value[:24]}")
    if index is None:
        return
    row = rows[index]
    st.text(row.value)
    if retention is not None and not inline:
        retention(row)
    else:
        st.text("来源 " + row.source)
    # Changing the selection must not carry another item's edited value.
    value = "" if inline else st.text_input("完整新内容", max_chars=512, key=f"fact_replacement_{index}")
    update = not inline and st.button("预览更正", key="fact_edit")
    delete = st.button("预览移除", key="fact_remove")
    if update or delete:
        try:
            state.fact_preview = (row, facts.validate(row, value) if update else None)
        except ValueError:
            st.warning("内容须不同，限一行 1 至 512 字。含标题的记录请保留相同标题及完整属性。")
        else:
            st.rerun()
