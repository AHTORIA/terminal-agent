"""Account controls. Authentication always goes through Streamlit's built-in OIDC flow."""
from datetime import timedelta

import streamlit as st

from .identity import AccessError, SignedOut, Stale
from .profile import DAYS, MAX_FACTS, Record, schema
from .session import Session, active, mark, reset


def _restart(message=""):
    reset()
    st.session_state.account_note = message
    st.rerun()


def _logout():
    reset()
    try:
        st.logout()
    except Exception:
        st.error("此页已清空，无法确认退出登录。请清除此网站的登录信息，再关闭共享设备上的所有页面。")
    st.stop()


def blocked(error: AccessError | None = None):
    # Clear once on entry. Clearing again on each rerun would discard the
    # reload/logout widget event, stranding a user with an expired cookie.
    if error is not None:
        reset()
        st.session_state.account_blocked = type(error).__name__
    reason = st.session_state.account_blocked
    if reason == SignedOut.__name__:
        st.warning("登录已失效。请退出后重新登录。")
    elif reason == Stale.__name__:
        st.warning("个人空间已变化或有记录到期。本页已停止读写，未自动重试，请重新读取后核对。")
    else:
        st.warning("暂时无法确认账号或同步结果，已停止读写。请重新读取后核对，切勿重复提交。")
    if st.button("重新读取个人空间", key="account_reload"):
        _restart()
    if st.button("退出此浏览器登录", key="account_sign_out"):
        st.caption("无法确认其他已打开的页面已退出，请将它们关闭。")
        _logout()
    st.stop()


def retention(row):
    s = st.session_state
    stored = s.resume_record.index().get((row.key, row.value))
    if stored is None:
        if not s.resume_record.confirmed_only:
            st.warning("此条尚未核对。")
            return
        st.caption("仅在本次连接中可用。确认后才会跨设备保留。")
    elif stored.confirmed:
        st.caption(f"记录于 {stored.day} · 已确认长期保留")
        return
    else:
        st.caption(f"记录于 {stored.day} · 近期记录，于 {stored.day + timedelta(days=DAYS)} 到期")
    if st.button("长期保留这条记录", key="retain_selected_fact"):
        s.retention_choice = row
        mark()
        st.rerun()


def add_preference(session: Session) -> None:
    """One owner-authored note, including when the extractor missed a preference."""
    s = st.session_state
    if (not s.get("fact_view") or s.get("fact_preview") or s.current_only or s.reference_lines
            or s.get("address_wait") or s.get("fact_inline")):
        return
    record = s.resume_record
    if any(f.key == schema.MANUAL_SUPPORT for f in record.facts):
        st.caption("可在上方选择「手动陪伴偏好」更正或移除。")
        return
    if len(record.facts) >= MAX_FACTS:
        st.caption("记忆已满。移除不需要的记录后可手动补录。")
        return
    with st.expander("手动补录陪伴偏好"):
        st.caption("没有提取到合适的记录时，可亲自补充一条。长期保留，普通聊天时会作为参考发送给模型。"
                   "保存会重开本页，关闭未同步的聊天、记录、附件、模拟事项和重试。")
        value = st.text_input("希望我怎样陪你", key="account_support_text", max_chars=512)
        if st.button("保存这条长期偏好", key="account_support_save"):
            try:
                updated = record.add_preference(value)
            except ValueError:
                st.warning("请填写一行不同于已有记录的内容，限 1 至 512 个字。已有记录可直接选择长期保留。")
                return
            session.store.save(session.revision, updated.pack())
            _restart("已保存你填写的陪伴偏好。")


def panel(session: Session) -> None:
    if not session.enabled:
        return
    s = st.session_state
    if message := s.pop("account_note", ""):
        st.info(message)
    if session.store is None:
        st.caption("访客 · 登录可在其他设备续聊。登录会离开本页，访客消息不会带入账号。")
        if st.button("登录", key="account_login"):
            try:
                st.login()
            except Exception:
                st.warning("登录服务暂不可用，请联系管理员核对登录配置。")
        return
    if active():
        st.caption("账号续聊已开启 · 已核对当前版本")
        with st.expander("管理跨会话记忆"):
            limited = s.resume_record.confirmed_only
            if limited:
                st.caption("只同步指定的称呼、手动更正和你确认的事实。普通对话和未确认记录只在本次连接中使用。")
            else:
                st.caption("称呼、手动更正和确认的事实长期保留。自动记录和最近至多 4 轮简短普通对话保留 14 天"
                           "（北京时间）。到期后下次打开时清理。更正、移除和新对话会清空续聊片段。")
            st.caption("手动更正或确认的普通事实需要在侧栏修改，聊天不会自动覆盖。")
            switch = ("今后也同步自动记录和最近 4 轮简短对话（14 天），不会补传本页旧内容" if limited
                      else "只保留称呼和已确认的事实，清除未确认的账号记录和续聊片段")
            if st.checkbox(switch + "。切换将关闭本页对话和附件。", key="account_scope_change"):
                if st.button("确认切换记忆范围", key="account_scope_apply"):
                    next_record = s.resume_record.change_scope(confirmed_only=not limited)
                    session.store.save(session.revision, next_record.pack())
                    _restart("已切换记忆范围。")
            st.caption("附件、临时消息、待重试、播放器和模拟提醒不随账号恢复。暂停发送和逐条独立会保留。")
            st.caption("清除会删除此账号的在线记忆和续聊片段，并关闭续聊。无法收回其他屏幕上已显示的内容、"
                       "已发出的请求或服务商的备份。")
            yes = st.checkbox("确认清除这个账号的全部记忆", key="account_erase_yes")
            if st.button("清除并关闭续聊", key="account_erase", disabled=not yes) and yes:
                session.store.erase(session.revision)
                _restart("已清除当前账号记忆并关闭续聊。")
    else:
        st.caption("已登录 · 还未开启续聊")
        with st.expander("启用账号续聊"):
            st.caption("从空白空间开始，不带入本页已有内容。同一账号登录会恢复称呼、手动更正和已确认事实。"
                       "自动记录和最近至多 4 轮简短普通对话保留 14 天。暂停发送和逐条独立也会保留。")
            st.caption("内容加密存入服务器。普通聊天会将相关记录交给配置的模型。可随时查看、更正或移除。"
                       "共用设备用完请退出，并关闭所有已打开的聊天页。")
            st.caption("普通聊天中提及的他人信息也可能被自动记录。可限制同步范围，或用「这条不要保存。」开头。")
            limited = st.checkbox("只同步我指定的称呼和我确认或手动更正的事实", key="account_confirmed_only",
                                  help="不跨设备同步聊天片段和未确认事实。暂停和逐条独立设置仍会保留。")
            denied = bool(s.get("sending_paused") or s.get("current_only"))
            if denied:
                st.caption("先处理暂停发送或逐条独立设置，再决定是否开启。")
            if st.button("开启并进入空白个人空间", key="account_enable", disabled=denied) and not denied:
                session.store.save(None, Record(confirmed_only=limited).pack())
                _restart("已开启账号续聊。")
    if st.button("退出登录", key="account_logout"):
        session.store.revoke()
        _logout()
