"""Echo Studio — Streamlit front end for the V4 emotional companion graph."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import time
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from html import escape
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st
from openai import APIStatusError
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from streamlit.errors import StreamlitSecretNotFoundError
from profile_vault import INTEGRITY_ERRORS, STORAGE_ERRORS, ProfileBusy, TransientDatabase, VaultDatabase, cipher
from web_music import Recording, player_reply
from web_profiles import Profile, contains_code, create_profile, profile_root, restore_profile
from web_transcript import MAX_BYTES, Line, answer_with_transcript, parse_transcript

# The root CLI has a different core package. Resolve the V4 implementation explicitly.
PACKAGE = "examples.emotional-companion.core"
graph_api = import_module(f"{PACKAGE}.graph")
schema = import_module(f"{PACKAGE}.schema")
model_api = import_module(f"{PACKAGE}.model_settings")
management = import_module(f"{PACKAGE}.management")
book = import_module(f"{PACKAGE}.episode_book")
preferences = import_module(f"{PACKAGE}.preference_controls")
next_private = import_module(f"{PACKAGE}.next_private")
model_pause = import_module(f"{PACKAGE}.model_pause")
SAFE_REPLY = import_module(f"{PACKAGE}.grounding").SAFE_REPLY
WELCOME = "我在。你可以说说今天的心情，也可以从一件想记住的小事聊起。"
PROFILE_IDLE_SECONDS = 30 * 60
SHORTCUTS = [
    ("聊聊心情", "今天有点累，想找个人聊聊。", "graphic_eq"),
    ("听首歌", "放首歌吧。", "music_note"),
    ("记个提醒", "请帮我设置一个明天早上九点散步的提醒。", "notifications"),
]


@st.cache_data(show_spinner=False)
def signal_art() -> str:
    """Draw the original signal ribbon at double resolution, entirely offline."""
    width, height = 1120, 430
    lines = Image.new("RGB", (width, height))
    pen = ImageDraw.Draw(lines)
    for strand in range(90):
        k = strand / 89
        color = (int(39 + 135*k), int(213 - 115*k), 247)
        points = []
        for x in range(0, width + 1, 4):
            t = x / width
            angle = t*8.7 + k*2.8 - 2.4
            envelope = 0.24 + 0.76*math.sin(math.pi*t)**0.85
            y = 218 + envelope*(97*math.sin(angle) + 48*math.sin(2*t*4.6-k*3.4)
                                + (k-0.5)*72*math.cos(8*t)) - 23*t
            points.append((x, round(y)))
        pen.line(points, fill=color, width=1)
    glow = lines.filter(ImageFilter.GaussianBlur(7))
    image = ImageChops.screen(lines, glow)
    image = ImageChops.screen(image, glow.filter(ImageFilter.GaussianBlur(20)))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


STYLE = """
<style>
:root {color-scheme:dark;--ink:#edf1ff;--muted:#a3aec8;--line:rgba(157,185,240,.17);
 --cyan:#65eaf1;--violet:#ad92ff;--mono:ui-monospace,Consolas,"Liberation Mono",monospace}
.stApp {color:var(--ink);background:#090c15;font-family:Inter,"Segoe UI","Microsoft YaHei",sans-serif}
.stApp:before {content:"";position:fixed;inset:-10%;pointer-events:none;
 background:radial-gradient(ellipse at 78% 0%,#2930645c,transparent 50%),
 radial-gradient(ellipse at 22% 86%,#3b23613b,transparent 40%),radial-gradient(at 70% 72%,#10354b35,transparent 50%);
 animation:breathe 12s ease-in-out infinite alternate}
@keyframes breathe {to{transform:scale(1.1) translateY(1%);opacity:.68}}
[data-testid="stHeader"] {background:transparent;height:2.3rem;pointer-events:none}
[data-testid="stHeader"] button,[data-testid="stHeader"] a {pointer-events:auto}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#131827d4,#0b101bdc 70%);
 backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-right:1px solid var(--line)}
[data-testid="stSidebarHeader"] {min-height:2.5rem;height:2.5rem;padding:.5rem .7rem 0}
[data-testid="stSidebarUserContent"] {padding:1rem 0 1.5rem}
[data-testid="stMainBlockContainer"] {max-width:1140px;padding:2.75rem clamp(1.15rem,4.2vw,4.5rem) 2.3rem}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:.8rem}
.brand {display:flex;align-items:center;gap:12px;margin:0 0 1.3rem}
.brand strong {display:block;font-size:21px;letter-spacing:-.7px;font-weight:650}
.brand small,.micro {font:10px/1.5 var(--mono);letter-spacing:.11em;color:var(--muted)}.brand small{white-space:nowrap}
.mark {display:inline-flex;align-items:center;justify-content:center;gap:3px;width:42px;height:42px;
 background:linear-gradient(145deg,#42dbea,#76a4ff 52%,#ae87fa);border:1px solid #bce4ff9c;
 box-shadow:0 0 22px #7185fd33,inset 0 1px 1px #c5faff80;border-radius:14px;flex-shrink:0}
.mark i {display:block;width:3px;background:#132137;border-radius:4px;height:10px}
.mark i:nth-child(2){height:19px}.mark i:nth-child(3){height:25px}.mark i:nth-child(4){height:15px}
.side-label {font:11px/1.6 var(--mono);letter-spacing:.11em;color:#9aa7c3;margin:1.05rem 0 .15rem}
.st-key-new_chat button,.st-key-choices button,.st-key-retry button {border:1px solid var(--line);
 background:linear-gradient(135deg,#1a2134b5,#151a2880);color:#dbe4f9;border-radius:12px;min-height:40px}
.st-key-new_chat button:hover,.st-key-choices button:hover,.st-key-retry button:hover {
 border-color:#68dae7a8;color:#acfcff;background:#19303c}
.console {background:#050909;border:1px solid #334641;border-radius:13px;overflow:hidden;
 box-shadow:0 12px 30px #0003,inset 0 0 19px #3fdd8f06}
.mac {display:flex;align-items:center;gap:6px;padding:12px;border-bottom:1px solid #22332a;background:#0c1110}
.mac i {width:8px;height:8px;background:#f4817d;border-radius:50%}.mac i:nth-child(2){background:#eac267}
.mac i:nth-child(3){background:#66cc92}.mac span {margin-left:auto;color:#9baaa3;font:10px var(--mono)}
.console-body {height:208px;overflow-y:auto;display:flex;flex-direction:column-reverse;scrollbar-width:thin;
 scrollbar-color:#365748 transparent;padding:12px;color:#91e3ad;font:11px/1.8 var(--mono)}
.console-body>div {margin-bottom:auto}.log {margin-bottom:7px;overflow-wrap:anywhere}
.log time {color:#81948b}.log b {color:#77f3a2;font-weight:600}.cursor{color:#67ef9a}
.session-note {display:flex;gap:10px;border-top:1px solid var(--line);padding-top:15px;margin-top:8px;
 color:#98a5c1;font-size:12px;line-height:1.7}.session-note b{color:#c7d2e7}
.topbar,.roomhead,.status,.row,.hero .kicker {display:flex;align-items:center}
.topbar,.roomhead {justify-content:space-between;gap:12px}
.topbar {color:#a4afc7;font-size:12px;margin:0 0 .35rem}.topbar b {font-weight:600;color:#dae4f6}
.slash{color:#586781;margin:0 9px}.status {gap:8px;font:11px/1.5 var(--mono);letter-spacing:.04em;color:#c4cfdf}
.dot {width:7px;height:7px;border-radius:50%;background:#73e6b8;box-shadow:0 0 9px #59dfa572}
.dot.off{background:#e7ba76;box-shadow:none}
.hero {position:relative;isolation:isolate;overflow:hidden;margin:8px 0 18px;padding:34px clamp(21px,3vw,40px) 36px;
 border:1px solid #43507193;border-radius:23px;background:linear-gradient(113deg,#182235,#171d32 57%,#23213d);
 box-shadow:inset 0 1px #dceaff0e,0 18px 48px #0002}
.hero:before {content:"";position:absolute;inset:0;z-index:-2;opacity:.2;
 background-image:radial-gradient(#b6bded 1px,transparent 1px);background-size:17px 17px}
.hero img {position:absolute;z-index:-1;right:-6%;top:0;width:60%;height:100%;object-fit:fill;
 mix-blend-mode:screen;mask-image:linear-gradient(to right,transparent,#000 22%)}
.hero .kicker {gap:8px;color:#a8eff4;font:10px var(--mono);letter-spacing:.16em}
.kicker:before {content:"";width:22px;height:2px;background:#62dfe7}
.hero h1 {font-size:clamp(28px,3.3vw,47px);letter-spacing:-.045em;line-height:1.2;margin:12px 0 9px;padding:0;
 font-weight:670;color:#f2f4ff}.hero p{margin:0;font-size:14px;color:#b7c2d9}
.st-key-room {isolation:isolate;min-height:clamp(248px,32vh,360px);border:1px solid var(--line);border-radius:22px;background:#141a29a3;
 backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);padding:18px clamp(14px,2vw,26px) 24px;
 box-shadow:inset 0 1px #f0f7ff09,0 18px 40px #0002}
.roomhead {padding:0 0 13px;border-bottom:1px solid var(--line)}.roomhead b{font-size:16px}
.roomhead .micro{font-size:10px}.row{align-items:flex-start;gap:10px;margin:9px 0}
.row.user{justify-content:flex-end}.avatar {display:grid;place-items:center;width:31px;height:31px;flex-shrink:0;
 border:1px solid #7cd8ff62;border-radius:10px;background:linear-gradient(135deg,#233c48,#32334b);
 font:bold 16px var(--mono);color:#9beff6}.msg {max-width:min(83%,680px);min-width:0}
.speaker {display:block;color:#b8c5df;font:10px/1.5 var(--mono);letter-spacing:.08em;margin-bottom:4px}
.user .speaker{text-align:right}.bubble {width:fit-content;background:#232b3bb8;color:#edf1fb;
 border:1px solid #71819b3f;backdrop-filter:blur(16px);border-radius:3px 16px 16px 16px;
 padding:11px 15px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;font-size:15px}
.user .bubble {background:linear-gradient(112deg,#166789,#5d4398);border-color:#9bc8ff55;
 box-shadow:0 3px 21px #625cde3b;border-radius:16px 3px 16px 16px}
[data-testid="stBottom"],[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"] {background:transparent!important}
[data-testid="stBottomBlockContainer"] {max-width:1140px;padding:10px clamp(1.15rem,4.2vw,4.5rem) 18px}
[data-testid="stChatInput"]{border:1px solid #96a9d959!important;border-radius:32px!important;
 background:transparent!important;backdrop-filter:blur(22px);box-shadow:0 10px 34px #0006;transition:box-shadow .2s}
[data-testid="stChatInput"] div,[data-testid="stChatInput"] textarea {background:transparent!important}
[data-testid="stChatInput"] textarea{color:#edf2ff;padding-left:18px;caret-color:var(--cyan)}
[data-testid="stChatInput"]:focus-within {border-color:#68edf5!important;box-shadow:0 0 0 2px #4febf326,0 0 24px #39d9ec66}
[data-testid="stChatInputSubmitButton"] {border-radius:50%!important;background:linear-gradient(135deg,#7cecf1,#a4a8ff)!important;color:#142536!important}
[data-testid="stChatInput"]:has(textarea:placeholder-shown){animation:rebound .33s ease-out}
@keyframes rebound{35%{transform:translateY(2px) scale(.994)}70%{transform:translateY(-2px)}}
@media(max-width:700px){[data-testid="stMainBlockContainer"]{padding-top:3.6rem}.hero{padding:24px 18px}
 .hero img{opacity:.55;right:-20%;width:72%}.hero p{max-width:73%;font-size:12px}.roomhead .micro{font-size:9px}
 .st-key-choices [data-testid="stHorizontalBlock"]{flex-wrap:wrap}.topbar{font-size:11px}}
.pref-overview{display:grid;grid-template-columns:auto 1fr;column-gap:1rem;row-gap:.4rem;margin:.1rem 0;padding:.8rem 0;border-block:1px solid #35415c;font-size:.875rem}
.pref-overview dt,.pref-plan span,.pref-plan small{color:#adb9d5}
.pref-overview dd{margin:0;color:#edf1ff;text-align:right;font-weight:600;overflow-wrap:anywhere}
ol.pref-plan{margin:0 0 0 .45rem!important;padding:0;list-style:none}
ol.pref-plan li{position:relative;padding:0 0 .78rem .9rem;margin:0;color:#edf1ff;border-left:1px solid #455773;font-size:.875rem}
ol.pref-plan li:last-child{border-left-color:transparent;padding-bottom:0}
ol.pref-plan li:before{position:absolute;content:"";width:.52rem;height:.52rem;top:.43rem;left:-.29rem;box-sizing:border-box;border:1px solid #ad92ff;background:#11172b;border-radius:50%}
ol.pref-plan li:first-child:before{background:#65eaf1;border-color:#65eaf1}
ol.pref-plan li:first-child b{color:#65eaf1}
.pref-plan span{padding-right:.4rem}.pref-plan small{display:block;font-variant-numeric:tabular-nums;font-size:.81rem;line-height:1.55}
[data-testid="stSidebar"] [data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primaryFormSubmit"] p{color:#0b1b27!important;font-weight:650}
[data-testid="stSidebar"] [data-testid="stBaseButton-primaryFormSubmit"]:focus-visible{outline:2px solid #e9fdff!important;outline-offset:3px}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>"""


def markup(body: str, slot=None) -> None:
    (slot if slot is not None else st).markdown(body, unsafe_allow_html=True)


def initialize() -> None:
    state = st.session_state
    if "visitor" not in state:
        state.visitor = uuid4().hex
        state.storage = TemporaryDirectory(prefix="echo-session-")
    if "history" not in state:
        state.history, state.events, state.pending, state.failure = [], [], None, ""
    if "selected_recording" not in state:
        state.player_message, state.selected_recording, state.choosing_song = None, None, False
    if "reference_epoch" not in state:
        state.reference_epoch, state.reference_lines, state.reference_start = 0, (), 0
        state.reference_messages = set()
    if "profile" not in state:
        state.profile, state.scope_epoch, state.revision = None, 0, ""
        state.private_messages, state.pending_private = set(), False
    if "pending_reference" not in state:
        state.pending_reference = False


def replace_reference(lines: tuple[Line, ...]) -> None:
    state = st.session_state
    state.reference_lines, state.reference_start = lines, len(state.history)
    state.reference_epoch += 1
    state.pending, state.failure = None, ""
    state.pending_reference, state.pending_private = False, False


def new_chat() -> None:
    state = st.session_state
    state.pop("manage_action", None)
    state.pop("quote_selection", None)
    state.pop("latest_quote", None)
    state.pop("adjacent_turn", None)
    state.approval_nonce = state.get("approval_nonce", 0) + 1
    state.pop("clear_snapshot", None)
    state.pop("pending_privacy_token", None)
    state.pop("privacy_offer", None)
    state.history, state.events, state.pending, state.failure = [], [], None, ""
    state.pop("retry_notice", None)
    state.player_message, state.selected_recording, state.choosing_song = None, None, False
    state.reference_messages = set()
    state.private_messages, state.pending_private = set(), False
    replace_reference(())


def memory_path() -> VaultDatabase | TransientDatabase:
    state = st.session_state
    profile = getattr(state, "profile", None)
    if profile:
        return profile.database
    if getattr(state, "transient", None) is None:
        state.transient = TransientDatabase(Path(state.storage.name))
    return state.transient


def profile_lease():
    profile = st.session_state.profile
    return profile.database.lease() if profile else nullcontext()


def authorized(root: Path | None) -> bool:
    state = st.session_state
    return not state.profile or (
        state.visitor == state.profile.user_id
        and state.profile.database.parent == root and state.profile.database.is_file()
        and time.monotonic() - state.get("profile_last", 0) < PROFILE_IDLE_SECONDS
    )


def switch_profile(profile: Profile | None, code: str | None = None) -> None:
    """Never promote temporary data or move history between profiles."""
    state = st.session_state
    revision = management.get_revision(profile.database, profile.user_id) if profile else ""
    if transient := state.pop("transient", None):
        transient.close()
    if state.storage:
        state.storage.cleanup()
    new_chat()
    state.scope_epoch += 1
    state.profile, state.revision = profile, revision
    state.profile_last = time.monotonic()
    state.visitor = profile.user_id if profile else uuid4().hex
    state.storage = None if profile else TemporaryDirectory(prefix="echo-session-")
    state.pop("new_code", None)
    if code:
        state.new_code = code
    st.rerun()


def check_revision(active=None) -> bool:
    """Discard stale history. Keep the current turn if it caused its own invalidation."""
    state = st.session_state
    if not state.profile and state.get("transient") is None:
        return False
    if state.profile and not state.profile.database.is_file():
        switch_profile(None)
    if active is not None and active.user_id == state.visitor:
        revision, own = management.revision_for(memory_path(), state.visitor, active.turn_id)
    else:
        revision, own = management.get_revision(memory_path(),state.visitor), False
    if revision == state.revision:
        return False
    new_chat()
    state.scope_epoch += 1
    state.revision = revision
    if own:
        # Failure after durable commit can be retried with the same ID. Never
        # attach the old context again, even to the retry button's pending copy.
        state.pending = active.model_copy(update={"chat_history": []})
        state.pending_reference = False
        return True
    st.rerun()
    return False


def profile_panel(root: Path | None, *, allow_quotes=False) -> None:
    state = st.session_state
    if not authorized(root):
        state.profile_notice = "档案已锁定。请用恢复码重新打开。"
        switch_profile(None)
    if message := state.pop("profile_notice", ""):
        st.warning(message)
    if state.profile:
        if st.button("锁定档案，返回临时会话", key="profile_lock", width="stretch"):
            switch_profile(None)
        state.profile_last = time.monotonic()
        if state.profile.plaintext_remains:
            st.warning("当前使用加密副本。旧版明文文件仍在，之后的修改和删除不会同步到旧文件。")
        if "new_code" in state:
            st.warning("仅在这里显示一次。请私下保存恢复码，任何持有码的人都能读取或删除记忆。")
            st.code(state.new_code, language=None, wrap_lines=True)
            if st.button("已保存，隐藏恢复码", key="profile_ack"):
                del state.new_code
                st.rerun()
            st.stop()
    elif root is not None:
        if cipher is None:
            st.warning("此环境缺少 SQLCipher，长期档案暂不可用。请安装项目依赖。")
            return
        with st.expander("创建或恢复长期档案"):
            st.caption("切换时清空本页对话、临时记忆和导入记录。长期档案在服务端加密保存，"
                       "打开档案后相关原话仍会发给当前模型。恢复码遗失或服务器重置可能导致丢失。")
            epoch = state.scope_epoch
            attempt = state.get("unlock_attempt", 0)
            with st.form(f"unlock_{epoch}_{attempt}", clear_on_submit=True):
                code = st.text_input("恢复码", type="password", max_chars=64, key=f"code_{epoch}_{attempt}")
                migrate = st.checkbox("若为旧版明文档案，我已关闭旧程序，同意复制到加密档案。原文件保留明文。",
                                      key=f"migrate_{epoch}_{attempt}")
                if st.form_submit_button("恢复档案"):
                    profile = restore_profile(root, code, migrate_plaintext=migrate)
                    if profile:
                        switch_profile(profile)
                    # A rejected credential may be valid on a different server.
                    # Rotate the widget ID even if the client fails to clear it.
                    state.unlock_attempt = attempt + 1
                    state.profile_notice = "无法恢复，请核对恢复码和服务器。首次使用旧版档案需要同意迁移。"
                    st.rerun()
            consent = st.checkbox("同意保存个人记忆并用于后续对话", key=f"consent_{epoch}")
            with_quotes = per_turn = False
            if allow_quotes:
                per_turn = st.checkbox("原话续聊 · 逐条授权", key=f"strict_quotes_{epoch}")
                if per_turn and state.get(f"quotes_{epoch}"):
                    state[f"quotes_{epoch}"] = False
                automatic = st.checkbox("原话续聊 · 自动保存（实验）", key=f"quotes_{epoch}",
                                        disabled=per_turn)
                with_quotes = per_turn or automatic
                if per_turn:
                    st.caption("未勾选本轮授权时，只处理当前一句，不带入聊天或更新档案。"
                               "授权仅限一次发送。暂停、撤回、设置管理和主动选择的导入记录另行处理。")
                elif automatic:
                    st.warning("语句识别有漏判风险。私密内容请提前打开「暂停记忆」或选择逐条授权。")
                if with_quotes:
                    st.caption("在授权范围内按原话加密保存，单条上限 320 字，保留到你删除。"
                               "每次从最近 192 条可用原话中取至多 4 条交给本机模型。"
                               "暂停记忆可让下一段聊天独立进行。设置、工具回执另行管理。")
            if st.button("创建新档案", key="profile_create", disabled=not consent) and consent:
                profile, new_code = create_profile(root)
                if with_quotes:
                    try:
                        with profile.database.lease():
                            book.enroll(profile.database, profile.user_id, revision="", consent=True, per_turn=per_turn)
                    except (ValueError, *STORAGE_ERRORS):
                        state.profile_notice = "新档案已创建，原话续聊未能确认。请保存恢复码后查看状态。"
                switch_profile(profile, new_code)


def source_snapshot(records: list[dict]) -> bytes:
    """Bind confirmation to the displayed scope, including status and new receipts."""
    rows = sorted(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in records)
    return hashlib.sha256("\n".join(rows).encode("utf-8")).digest()


def change_memory(epoch: int, snapshot: bytes, source: str | None = None,
                  edit_key: str | None = None, *, permission: str | None = None) -> None:
    """Streamlit callbacks run before main(), so authorize before any mutation."""
    state = st.session_state
    try:
        replacement = state.get(edit_key, "") if edit_key else ""
        if edit_key:
            state[edit_key] = ""
        if state.scope_epoch != epoch or not authorized(profile_root(settings(("ECHO_PROFILES", "ECHO_PROFILE_DIR")))):
            return
        with profile_lease():
            path = memory_path()
            if (
                management.get_revision(path, state.visitor) != state.revision
                or source_snapshot(management.list_memories(path, state.visitor)) != snapshot
            ):
                state.profile_notice = "另一页改动过档案，请重新确认。"
                state.scope_epoch += 1
                return
            if permission in {"allow", "pause"} and source:
                book.set_allowed(path, state.visitor, state.revision, source, allow=permission == "allow")
            elif permission == "hold" and source is None:
                book.hold(path, state.visitor, state.revision)
            elif permission is not None:
                return
            elif edit_key is not None:
                management.correct_memory(path, state.visitor, source, replacement)
            else:
                management.forget(path, state.visitor, source)
            state.revision = management.get_revision(path, state.visitor)
    except STORAGE_ERRORS:
        state.profile_notice = "档案正忙或暂时不可用。请先检查记忆列表，再决定是否重试。"
        return
    except ValueError:
        state.profile_notice = ("修正未保存。请只写同一字段的一条确定陈述，保持对象和日期不变，"
                                "移除凭证或指令。需要换字段时请删除后再重述。")
        return
    new_chat()
    state.scope_epoch += 1


def memory_panel() -> bool:
    state = st.session_state
    epoch = state.scope_epoch
    action = state.get("manage_action", "")
    with st.expander("记忆与关怀", expanded=bool(action)):
        if action:
            st.info("请选择来源轮并确认" + ("删除，或勾选清空全部记忆。" if action == "forget" else "修正。"))
            if st.button("取消操作", key=f"cancel_manage_{epoch}"):
                state.pop("manage_action", None)
                st.rerun()
        paused = st.toggle("暂停记忆", key="pause_memory",
                           help="每条消息单独发送，不读写个人记忆，不传历史。启用的导入记录仍会发送。")
        if not st.toggle("查看与管理记忆", key=f"inspect_{epoch}"):
            state.pop("clear_snapshot", None)
            return paused
        path, user = memory_path(), state.visitor
        enabled = management.care_enabled(path, user)
        setting = st.toggle("允许在聊天时主动关怀", value=enabled, key=f"care_{epoch}_{enabled}",
                            help="关闭会清空本页对话，不再主动跟进。你仍可点名询问已保存的安排。")
        if setting != enabled:
            management.set_care_enabled(path, user, setting)
            if not setting:
                new_chat()
            state.revision = management.get_revision(path, user)
            st.rerun()
        groups: dict[str, list[dict]] = {}
        records = management.list_memories(path, user)
        for record in records:
            groups.setdefault(record["source_turn_id"], []).append(record)
        expected = (epoch, source_snapshot(records))
        if any(r.get("kind") == book.KIND and r["status"] != "paused" for r in records):
            st.button("暂停引用全部旧原话", key=f"hold_{epoch}", on_click=change_memory,
                      args=expected, kwargs={"permission": "hold"})
            st.caption("原文仍在档案里，可按来源重新允许。现有对话会清空。偏好和关怀开关单独管理。")
        st.caption("按来源轮管理。删除会一并清除同轮记忆与关联，并清空本页对话。")
        if groups:
            numbers = {turn_id: n for n, turn_id in enumerate(groups, 1)}

            def label(turn_id: str) -> str:
                first = groups[turn_id][0]
                return f"{numbers[turn_id]}. {first['recorded_on'] or '日期未知'} · {first['value'][:25]}"

            selected = st.selectbox("选择来源轮", list(groups), format_func=label, key=f"origin_{epoch}")
            for record in groups[selected]:
                status = {"current":"当前", "cancelled":"已取消", "muted":"不主动跟进",
                          "paused":"暂停引用", "invalid_date":"日期无法核实，已隔离"}.get(record["status"],"历史")
                origin = ("偏好面板" if selected.startswith("pref_") else
                          "用户修正" if selected.startswith("edit_") else "原记录")
                st.text(f"{status} · {origin} · {record['value']}")
            if any(item["status"] == "invalid_date" for item in groups[selected]):
                st.caption("此记录不会用于聊天。核对日期后，可忘记所选轮次，再在聊天中重新说明。")
            if any(r.get("kind") == book.KIND and r["status"] == "paused" for r in groups[selected]):
                st.button("重新允许引用这条原话", key=f"allow_{epoch}_{selected}", on_click=change_memory,
                          args=(*expected, selected), kwargs={"permission": "allow"})
            elif any(r.get("kind") == book.KIND for r in groups[selected]):
                st.button("暂停引用这条原话", key=f"pause_one_{epoch}_{selected}", on_click=change_memory,
                          args=(*expected, selected), kwargs={"permission": "pause"})
            if management.can_edit(groups[selected]):
                item = groups[selected][0]
                st.text(f"记忆字段 · {item['key']}   事件日期 · {item['event_on'] or '未知'}")
                st.caption("只改同一对象和字段的一条陈述。修正会移除旧内容、重建关联并清空本页对话。"
                           "若对象、字段或日期有误，请先删除再重述。实际变化请在聊天中补充新经历。")
                field = f"edit_{epoch}_{selected}"
                with st.form(f"correct_{epoch}_{selected}", clear_on_submit=True):
                    st.text_input("修正后的原话", max_chars=4096, key=field)
                    st.form_submit_button("保存修正并移除原文", on_click=change_memory, args=(*expected, selected, field))
            st.button("忘记所选轮次", key=f"forget_{epoch}_{selected}",
                      on_click=change_memory, args=(*expected, selected))
        else:
            st.caption("暂无已保存的记忆。")
        clear_key = f"confirm_clear_{epoch}"
        if state.get("clear_snapshot") != expected and state.get(clear_key, False):
            state[clear_key] = False
            st.info("记忆或对话已变化。若仍要清空，请重新勾选确认。")
        state.clear_snapshot = expected
        if state.profile and book.enrolled(path, user):
            st.caption("清空后仍限本机使用，每次发送都需单独勾选才会读写档案。")
        confirmed = st.checkbox("确认清空全部记忆及工具回执", key=clear_key)
        st.button("清空全部记忆", key="clear_memory", disabled=not confirmed,
                  on_click=change_memory if confirmed else None, args=expected)
    return paused


def change_preference(epoch, snapshot, slot, op, prefix):
    """A form is bound to the profile generation and to the schedule that was shown."""
    state = st.session_state
    value = state.get(prefix + "_value", "")
    if slot == "name" and prefix + "_value" in state:
        state[prefix + "_value"] = ""
    if state.scope_epoch != epoch or not authorized(profile_root(settings(("ECHO_PROFILES", "ECHO_PROFILE_DIR")))):
        return
    if op == "clear" and not state.get(prefix + "_confirm"):
        state.profile_notice = "尚未清除。请先确认要清除这一项的所有偏好。"
        return
    try:
        with profile_lease():
            if state.revision != snapshot.revision:
                raise schema.DataConflict("档案已变化")
            updated = preferences.apply(
                memory_path(), state.visitor, snapshot.token, slot, op,
                value=value, period=state.get(prefix + "_period", ""))
        state.revision = updated.revision
    except schema.DataConflict:
        state.profile_notice = "档案或有效时间已变化，本次未保存。请重新核对。"
        state.scope_epoch += 1
        return
    except ValueError:
        state.profile_notice = ("未保存。称呼请用 1 至 16 个字，勿填写指令或凭证。"
                                if slot=="name" else "请从当前可用的选项中重新选择。")
        return
    except STORAGE_ERRORS:
        state.profile_notice = "暂时无法核对偏好。请刷新确认当前设置后再试。"
        return
    new_chat()
    state.scope_epoch += 1
    state[f"prefs_{state.scope_epoch}"] = True
    state[f"prefs_slot_{state.scope_epoch}"] = slot
    state["preference_saved"] = state.scope_epoch


def show_schedule(plan):
    lines = []
    for index, item in enumerate(plan):
        if item.end:
            end = item.end
            offset = end.strftime("%z")
            limit = f"{end:%Y-%m-%d %H:%M:%S} 到期<br>UTC{offset[:3]}:{offset[3:]}"
        else:
            limit = "默认 · 直到再次更改"
        lead = "当前" if index == 0 else "到期后"
        lines.append(f'<li><span>{lead}</span> <b>{escape(preferences.label(item))}</b>'
                     f'<small>{limit}</small></li>')
    if lines:
        markup('<ol class="pref-plan">' + "".join(lines) + "</ol>")


def preference_panel() -> None:
    state = st.session_state
    epoch = state.scope_epoch
    if not st.toggle("查看与调整对话偏好", key=f"prefs_{epoch}",
                     help="只列出已生效的对话设置。其他记忆与旧版档案内容请在「查看与管理记忆」中核对。"):
        return
    snap = preferences.read(memory_path(), state.visitor)
    if snap.revision != state.revision:
        check_revision()
        return
    if state.pop("preference_saved", None) == epoch:
        st.success("偏好已更新。本页已开始新对话。")
    if not state.profile:
        st.caption("临时会话的偏好只在本次连接内保留。")
    rows = []
    for key, title in preferences.SLOTS.items():
        name = preferences.label(snap.current(key))
        rows.append(f"<dt>{title}</dt><dd>{escape(name)}</dd>")
    markup('<dl class="pref-overview">' + "".join(rows) + "</dl>")
    if not snap.care:
        st.caption("主动关怀总开关已关闭，设置单项许可不会打开它。")
    slot = st.selectbox("调整哪一项", list(preferences.SLOTS), format_func=preferences.SLOTS.get,
                        key=f"prefs_slot_{epoch}")
    show_schedule(snap.schedule(slot))
    choices = snap.operations(slot)
    stem = f"prefs_{epoch}_{snap.token[:16]}_{slot}"
    op = st.selectbox("操作", list(choices), format_func=choices.get, key=stem+"_op") if len(choices)>1 else "set"
    prefix = stem+"_"+op
    with st.form(prefix, enter_to_submit=False, border=False):
        if op=="set":
            if slot=="name":
                st.text_input("希望我怎么称呼你", max_chars=16, key=prefix+"_value",
                              placeholder="例如，小禾", autocomplete="off")
            else:
                options = preferences.OPTIONS[slot]
                st.selectbox("新偏好", list(options), format_func=options.get, key=prefix+"_value")
            st.selectbox("有效期", list(preferences.DURATIONS), format_func=preferences.DURATIONS.get,
                         key=prefix+"_period", help="默认偏好会在限时偏好到期后生效。按服务端本地时间计算。")
        elif op=="clear":
            st.checkbox("确认清除本项默认、限时和可撤回的旧设置", key=prefix+"_confirm")
            st.caption("历史资料另在「查看与管理记忆」按来源删除。")
        else:
            st.caption("撤回后，仍有效的上一项设置可能重新生效。")
        st.caption("提交会清空本页对话、导入内容和待重试消息。设置时不调用模型，聊天时会使用生效的偏好。")
        st.form_submit_button("保存偏好" if op=="set" else "确认清除" if op=="clear" else "确认撤回",
                              type="primary", width="stretch", on_click=change_preference,
                              args=(epoch,snap,slot,op,prefix))


def reference_panel() -> bool:
    state = st.session_state
    epoch = state.reference_epoch
    if state.reference_lines:
        enabled = st.toggle(f"参考已导入的 {len(state.reference_lines)} 条消息", value=True,
                            key=f"use_reference_{epoch}")
        if enabled:
            st.caption("问答只会参考这份资料和围绕它的追问。普通聊天和个人记忆不随问题发送。")
        if st.button("移除记录", key="remove_reference"):
            replace_reference(())
            st.rerun()
        return enabled
    with st.expander("导入聊天记录"):
        st.caption("可粘贴与朋友或其他 AI 的对话。提问时，记录会交给当前配置的模型。仅在本次会话使用。")
        with st.form(f"reference_form_{epoch}"):
            pasted = st.text_area("粘贴聊天记录", placeholder="小林：我周五面试。\n小雨：加油！",
                                  height=100, max_chars=32000)
            upload = st.file_uploader("或上传 TXT / JSON", type=["txt", "json"],
                                      help="UTF-8 文本或含 role/content、speaker/text 的 JSON 消息数组。")
            submitted = st.form_submit_button("导入到当前对话")
        if submitted:
            try:
                if upload is not None and pasted.strip():
                    raise ValueError("请选择粘贴或文件中的一种。")
                if upload is not None and upload.size > MAX_BYTES:
                    raise ValueError("文件过大，请截取相关对话后再导入（最多 128 KiB）。")
                data = upload.getvalue() if upload is not None else pasted
                has_code = contains_code(data.decode("utf-8", errors="ignore") if isinstance(data, bytes) else data)
                lines = () if has_code else parse_transcript(
                    data, json_file=upload is not None and upload.name.lower().endswith(".json"))
                if has_code or any(contains_code(line.speaker) or contains_code(line.text) for line in lines):
                    state.reference_epoch += 1
                    state.profile_notice = "记录中包含档案恢复码，请移除后再导入。"
                    st.rerun()
            except ValueError as error:
                st.error(str(error))
            else:
                replace_reference(lines)
                st.rerun()
    return False


def settings(keys=("OPENAI_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE")) -> dict[str, str]:
    result = {key: os.environ[key] for key in keys if key in os.environ}
    if os.environ.get("ECHO_LOCAL") == "1":
        if "OPENAI_MODEL" in keys:
            result["ECHO_LOCAL"] = "1"
        return result
    try:
        result.update({key: str(st.secrets[key]) for key in keys if key in st.secrets})
    except StreamlitSecretNotFoundError:
        pass
    return result


def event(node: str, detail: str) -> None:
    rows = st.session_state.events
    rows.append((datetime.now(timezone.utc).strftime("%H:%M:%S"), node, detail))
    del rows[:-80]


def terminal(slot) -> None:
    rows = "".join(f'<div class="log"><time>{stamp}</time> <b>{escape(node)}</b><br>'
                   f'{escape(detail)}</div>' for stamp, node, detail in st.session_state.events)
    if not rows:
        rows = '<div class="log">等待第一条消息…</div>'
    markup('<section class="console" aria-label="Hacker Terminal"><div class="mac"><i></i><i></i><i></i>'
           '<span>graph.log · UTC</span></div><div class="console-body" role="log"><div>'
           + rows + '<span class="cursor">&gt; ▌</span></div></div></section>', slot)


def bubble(role: str, text: str, slot=None) -> None:
    user = role == "user"
    avatar = "" if user else '<span class="avatar" aria-hidden="true">∿</span>'
    speaker = "你" if user else "ECHO"
    markup(f'<div class="row {role}">{avatar}<div class="msg"><span class="speaker">{speaker}</span>'
           f'<div class="bubble">{escape(text)}</div></div></div>', slot)


def publish(text: str, slot) -> None:
    # Reveal only the final, approved response (or the fixed conflict fallback).
    stride = max(1, math.ceil(len(text) / 85))
    for end in range(stride, len(text), stride):
        bubble("assistant", text[:end] + "▍", slot)
        time.sleep(0.022)
    bubble("assistant", text, slot)


def render_player(recording: Recording) -> None:
    st.audio(str(recording.path), format="audio/ogg", autoplay=False)
    st.caption(f"《{recording.title}》 · {recording.credit} · "
               f"[录音来源]({recording.source}) · [CC BY-SA 2.0]({recording.license_url})")


@st.cache_resource(show_spinner=False)
def graph():
    return graph_api.build_graph()


@st.cache_resource(show_spinner=False)
def web_model(config: dict[str, str]):
    return model_api.configured_model(config)


def run_graph(turn, model, console, database: graph_api.Database | None = None, deep_audit: bool = False,
              *, approved_turn: str | None = None) -> str | None:
    attached = turn.user_id == getattr(st.session_state, "visitor", None)
    policy = None
    if (attached and not turn.off_record and getattr(st.session_state, "profile", None)
            and book.enrolled(database or memory_path(), turn.user_id)):
        cfg = settings()
        if not (cfg.get("ECHO_LOCAL") == "1" and model_api.local_target(cfg)):
            raise schema.DataConflict("原话续聊仅能在本机启动器中使用。")
        path = os.environ.get("ECHO_BOOK_ENCODER", "")
        encoder = import_module(f"{PACKAGE}.episode_encoder").load_encoder(path) if path else None
        policy = book.Policy(encoder, approved_turn=approved_turn)
    context = graph_api.PlannerContext(model, database or memory_path(), deep_audit=deep_audit, book=policy,
                                       session_revision=getattr(st.session_state,"revision",None) if attached else None)
    draft, final, reviewed = None, None, False
    selected = ()
    event("Graph", "开始本轮")
    terminal(console)
    try:
        for update in graph().stream(turn, context=context, stream_mode="updates"):
            for node, data in update.items():
                if node == "planner":
                    event("Planner", f"规划完成 · {len(data['plan'].steps)} 个步骤")
                elif node == "memory":
                    if policy and any(getattr(r, "kind", "") == book.KIND
                                      for r in data["extracted_memories"]):
                        st.session_state.latest_quote = turn.turn_id
                    selected = tuple(e.source_turn_id for e in data["retrieved_memories"]
                                     if getattr(e, "kind", "") == book.KIND)
                    event("Memory", f"提取 {len(data['extracted_memories'])} · 召回 {len(data['retrieved_memories'])}")
                elif node == "Proactive_Check":
                    event("Proactive_Check", "有关怀待办" if data.get("care_task") else "无待跟进事项")
                elif node == "executor":
                    draft, reviewed, final = data["draft_response"], False, None
                    event("Executor", f"第 {data['draft_count']} 稿已生成")
                    for receipt in data.get("tool_receipts", []):
                        event("Tool", f"{receipt.name} · mock 回执")
                elif node == "critic":
                    feedback = data["critic_feedback"]
                    final = data["final_response"]
                    if draft is None or final != (draft if feedback.approved else None):
                        raise schema.DataConflict("inconsistent publication")
                    reviewed = True
                    decision = "通过" if feedback.approved else "退回"
                    if feedback.local_check:
                        event("本地核对", feedback.local_check)
                    else:
                        event("模型自评", f"{feedback.score}/100 · 事实 {feedback.Fact_Accuracy}/10 · {decision}")
                terminal(console)
        if not reviewed:
            raise schema.DataConflict("missing review")
    except (schema.DataConflict, *INTEGRITY_ERRORS):
        event("Graph", "数据冲突 · 使用安全回复")
        terminal(console)
        return SAFE_REPLY
    if policy and selected and final:
        # Keep only IDs. Dereference through the currently authorized profile
        # after an explicit click. A later revision invalidates these IDs.
        st.session_state.quote_selection = (turn.turn_id, selected)
    return final


def show_latest_permission():
    """Only a turn ID lives in page state. Never display a previous quote by default."""
    state = st.session_state
    key = state.latest_quote
    try:
        with profile_lease():
            check_revision()
            records = management.list_memories(memory_path(), state.visitor)
            if not any(r.get("kind") == book.KIND and r["status"] == "history"
                       and r["source_turn_id"] == key for r in records):
                state.pop("latest_quote", None)
                return
            st.caption("这次发送的原话已保存，可用于续聊。暂停引用会清空本页对话，原文仍可在侧栏删除。")
            st.button("暂停引用这次的原话", key=f"withdraw_{key}", on_click=change_memory,
                      args=(state.scope_epoch, source_snapshot(records), key), kwargs={"permission": "pause"})
    except (ProfileBusy, *STORAGE_ERRORS):
        st.warning("未能核对最近的原话。请在侧栏查看。")


def show_selected_quotes():
    state = st.session_state
    turn_id, selected = state.quote_selection
    if not st.toggle(f"查看本轮选出的 {len(selected)} 条旧原话", key=f"sources_{turn_id}"):
        return
    try:
        with profile_lease():
            check_revision()
            records = management.list_memories(memory_path(), state.visitor)
            by_id = {r["source_turn_id"]: r for r in records
                     if r.get("kind") == book.KIND and r["status"] == "history"}
            if any(key not in by_id for key in selected):
                st.caption("相关记忆已经变更。")
                return
            st.caption("这些原话进入了本轮的检索结果。无法据此确定模型实际采用了哪一条。"
                       "暂停引用会清空本页对话，保留原文，之后可以在侧栏重新允许。")
            snapshot = source_snapshot(records)
            for i, key in enumerate(selected):
                record = by_id[key]
                st.caption(f"说于 {record['recorded_on']}")
                st.text(record["value"])
                st.button("以后先别用这条", key=f"quiet_{turn_id}_{i}", on_click=change_memory,
                          args=(state.scope_epoch, snapshot, key), kwargs={"permission": "pause"})
    except (ProfileBusy, *STORAGE_ERRORS):
        st.warning("未能核对这次使用的原话。请稍后再试。")


def main() -> None:
    st.set_page_config(page_title="Echo Studio · 回声", page_icon="🎧", layout="wide")
    initialize()
    state = st.session_state
    markup(STYLE)
    controls = settings(("ECHO_PROFILES", "ECHO_PROFILE_DIR", "ECHO_DEEP_AUDIT"))
    deep_audit = controls.get("ECHO_DEEP_AUDIT", "").strip() == "1"
    model_config = settings()
    try:
        deepseek = model_api.resolve(model_config).deepseek
    except ValueError:
        model_config, deepseek = None, False

    with st.sidebar:
        markup('<div class="brand"><span class="mark"><i></i><i></i><i></i><i></i><i></i></span>'
               '<div><strong>Echo Studio</strong><small>COMPANION CONSOLE</small></div></div>')
        st.button("新对话", icon=":material/add:", key="new_chat", width="stretch", on_click=new_chat)
        try:
            quotes_allowed = bool(model_config and model_config.get("ECHO_LOCAL") == "1"
                                  and model_api.local_target(model_config))
            profile_panel(profile_root(controls), allow_quotes=quotes_allowed)
            with profile_lease():
                check_revision()
                by_quote = bool(state.profile and book.enrolled(memory_path(), state.visitor))
                per_turn = bool(by_quote and book.manual(memory_path(), state.visitor))
                if by_quote and not quotes_allowed:
                    model_config, deepseek = None, False
                    st.warning("此档案按原话续聊，仅支持本机启动器。这里仍可以管理记忆。")
                elif by_quote:
                    mode = "语义与原词" if os.environ.get("ECHO_BOOK_ENCODER") else "原词"
                    consent_mode = "逐条授权" if per_turn else "自动保存"
                    st.caption(f"原话续聊 · {consent_mode} · {mode}检索。单条最多 320 字。"
                               "从最近 192 条可用原话中取至多 4 条。本轮和短期对话另计。")
                paused = memory_panel()
                preference_panel()
                hold = model_pause.current(memory_path(), state.visitor)
                if hold:
                    st.warning(model_pause.ISOLATED if model_pause.isolated(hold) else model_pause.HOLD)
                    if st.button("恢复正常对话并允许使用原有记忆", key=f"resume_model_{hold}_{state.revision}"):
                        model_pause.set_state(memory_path(), state.visitor, state.revision, resume=hold)
                        new_chat()
                        state.scope_epoch += 1
                        state.revision = management.get_revision(memory_path(), state.visitor)
                        state.retry_notice = model_pause.ON
                        st.rerun()
                elif st.button("暂停向模型发送", key=f"stop_model_{state.scope_epoch}"):
                    model_pause.set_state(memory_path(), state.visitor, state.revision)
                    new_chat()
                    state.scope_epoch += 1
                    state.revision = management.get_revision(memory_path(), state.visitor)
                    st.rerun()
                armed = next_private.current(memory_path(), state.visitor)
                shown = state.get("privacy_offer")
                state.privacy_offer = armed
        except ProfileBusy:
            st.warning("另一页正在使用此档案。请稍后刷新，或锁定后切换档案。")
            st.stop()
        except STORAGE_ERRORS:
            st.error("记忆库暂时不可用，请检查服务端存储后重试。")
            st.stop()
        use_reference = reference_panel() if not hold else False
        if deep_audit:
            st.caption("已开启逐句核验，会增加模型调用。")
        markup('<div class="side-label">极客终端 / HACKER TERMINAL</div>')
        console = st.empty()
        terminal(console)
        note = ("<b>长期档案 · SQLCipher</b><br>刷新后用恢复码打开。闲置 30 分钟后下次操作会锁定，离开前请主动锁定。"
                if state.profile else
                "<b>临时会话 · 内存</b><br>新对话保留本次连接的记忆，刷新后开启独立会话。")
        markup(f'<div class="session-note"><div>{note}</div></div>')

    status = "对话就绪" if model_config else "待配置模型"
    if deepseek:
        status = "DeepSeek · 对话就绪"
    dot = "dot" if model_config else "dot off"
    markup(f'<div class="topbar"><div>工作台<span class="slash">/</span><b>对话空间</b></div>'
           f'<span class="status"><i class="{dot}"></i>{status}</span></div>')
    markup('<section class="hero"><img alt="" src="data:image/png;base64,' + signal_art() + '">'
           '<div class="kicker">ECHO / COMPANION</div><h1>回声空间</h1><p>此刻，想从哪里聊起？</p></section>')
    if model_config is None and not by_quote:
        st.info("模型尚未配置。请在部署设置的 Secrets 中填写 OPENAI_MODEL 和 OPENAI_API_KEY。")
    if hold and not model_pause.isolated(hold):
        st.warning("已暂停向模型发送。可以在侧栏查看或删除记忆，再决定是否恢复。")
        return
    if model_pause.isolated(hold):
        st.info("仅发送这一条消息，不使用档案和对话历史。")
        paused = True
    elif paused:
        st.info("记忆已暂停。每条消息单独交给模型，已启用的导入记录仍会发送。")
    if armed:
        st.info(next_private.NOTICE)
    if notice := state.pop("retry_notice", None):
        st.info(notice)
    if state.get("manage_action"):
        if by_quote and state.manage_action == "forget":
            st.info("旧原话已暂停引用，未发送给模型。尚未删除任何原文，请在侧栏确认要删除的来源。")
        else:
            st.info("这条请求没有发送给模型。档案尚未改动，请在侧栏「记忆与关怀」确认或取消。")
        return

    choice = None
    this_turn = False
    with st.container(key="room"):
        markup('<div class="roomhead"><b>实时对话</b><span class="micro">CONVERSATION</span></div>')
        bubble("assistant", WELCOME)
        if not state.history and not state.pending:
            with st.container(key="choices", horizontal=True):
                for index, (label, prompt, icon) in enumerate(SHORTCUTS):
                    if st.button(label, key=f"topic_{index}", icon=f":material/{icon}:", disabled=model_config is None):
                        choice = prompt
        for index, message in enumerate(state.history):
            bubble(message.role, message.content)
            if index in state.private_messages and message.role == "user":
                st.caption("本轮隔离，不进入后续模型历史。")
            if index == state.player_message and state.selected_recording is not None:
                render_player(state.selected_recording)
        if (by_quote and state.get("quote_selection") and not state.pending and state.history
                and not paused and not use_reference and not armed):
            show_selected_quotes()
        if by_quote and state.get("latest_quote"):
            show_latest_permission()
        pending_slot, response_slot = st.empty(), st.empty()
        if state.pending:
            bubble("user", state.pending.user_input, pending_slot)
        if per_turn and not paused and not use_reference and not armed and model_config:
            this_turn = st.checkbox("仅这次发送允许读取和更新档案", value=False,
                                    key=f"authorize_{state.scope_epoch}_{state.get('approval_nonce', 0)}",
                                    help="可带入已授权历史并保存这条原话。发送后自动取消勾选。")
            if not this_turn:
                st.caption("本次只发送当前消息给本机模型，不读旧原话，不将聊天写入档案。"
                           "暂停引用和下一条免记等管理指令仍然生效。")
        retry = False
        if state.failure:
            st.warning(state.failure)
            if state.pending and not state.pending_private and not state.pending_reference:
                st.info("初次生成中断前可能已经更新档案。转为暂停后重试不会撤销已写入的设置或待办。"
                        + ("重试时会暂停引用首次写入的这条原话，原文仍保留。" if by_quote else "")
                        + "可在记忆管理中核对和删除。")
            same_context = state.pending_reference == bool(use_reference and state.reference_lines)
            if not same_context:
                st.info("参考记录开关已改变。请恢复原设置后重试，或直接发送一条新消息。")
            retry = st.button("重试本轮", key="retry", icon=":material/refresh:",
                              disabled=model_config is None or not same_context)
            retry = retry and same_context
    submitted = st.chat_input("写下你想说的话…", max_chars=4096, disabled=model_config is None)
    prompt = (submitted or choice or "").strip()
    if not model_config or not (prompt or retry):
        return
    if per_turn:
        state.approval_nonce = state.get("approval_nonce", 0) + 1
    candidate = prompt or state.pending.user_input
    if contains_code(candidate):
        st.warning("恢复码只能在侧栏使用，这条消息未发送给模型。")
        return
    if (not next_private.requested(candidate) and not model_pause.request(candidate)
            and (action := management.memory_action(candidate))):
        if action == "forget" and by_quote:
            try:
                with profile_lease():
                    book.hold(memory_path(), state.visitor, state.revision)
                    state.revision = management.get_revision(memory_path(), state.visitor)
                    new_chat()
                    state.profile_notice = book.PAUSED
            except (ValueError, *STORAGE_ERRORS):
                st.warning("未能暂停旧原话，消息没有发送。请重新打开档案再试。")
                return
        state.manage_action = action
        state.scope_epoch += 1
        state[f"inspect_{state.scope_epoch}"] = True
        st.rerun()
    try:
        with profile_lease():
            # A different page may have erased the current history since rendering.
            check_revision()
            answer_turn(prompt, retry, paused, use_reference, model_config, console, pending_slot, response_slot,
                        deep_audit, shown or armed, per_turn=per_turn, this_turn=this_turn)
    except ProfileBusy:
        st.warning("此档案正在另一页处理消息。本条未发送，请稍后重试。")
    except STORAGE_ERRORS:
        st.error("无法验证档案，本条未发送。请检查服务器存储。")


def channel_history(state, *, reference):
    """Keep chat and each imported conversation in separate model contexts.

    Indices refer to the visible session, including hidden and older reference
    turns. Filter before clipping, before creating a pending retry and before
    serializing either request. Never put an ordinary exchange in recent_chat.
    """
    kept = []
    for i, message in enumerate(state.history):
        if i in state.private_messages or (i in state.reference_messages) != reference:
            continue
        if not reference or i >= state.reference_start:
            kept.append(message)
    if reference:
        return graph_api.settings.visible_history(kept, graph_api.settings.moment())
    return kept


def answer_turn(prompt, retry, paused, use_reference, model_config, console, pending_slot, response_slot,
                deep_audit, shown=None, *, per_turn=False, this_turn=False):
    state = st.session_state
    state.pop("quote_selection", None)
    prior_quote = state.pop("latest_quote", None)
    previous = state.pop("adjacent_turn", None)
    if not prompt and retry:
        previous = getattr(state.pending, "adjacent_turn_id", None)
    # A failed reference-only question must never become a persistent personal fact.
    reference = bool(use_reference and state.reference_lines)
    if not prompt and retry and state.pending_reference != reference:
        return
    text = prompt or state.pending.user_input
    # Check again under the lease before model construction, even on retries
    # or a page that was rendered before a different tab withdrew permission.
    stopped = model_pause.current(memory_path(), state.visitor)
    isolated = model_pause.isolated(stopped)
    action = model_pause.request(text)
    by_quote = bool(state.profile and book.enrolled(memory_path(), state.visitor))
    restrict = not by_quote and model_pause.past_veto(text)
    blocked = stopped and not isolated
    if blocked or action or restrict:
        if blocked:
            notice = model_pause.STOPPED
        elif action == "hold" or restrict:
            history_only = action != "hold"
            model_pause.set_state(memory_path(), state.visitor, state.revision, history_only=history_only)
            notice = model_pause.ISOLATED if history_only else model_pause.HOLD
        else:
            notice = model_pause.SKIP
        if next_private.requested(text):
            next_private.arm(memory_path(), state.visitor)
            if not (blocked or action == "hold"):
                notice += next_private.ACK
        if blocked or action == "hold" or restrict:
            new_chat()
            state.scope_epoch += 1
            state.revision = management.get_revision(memory_path(), state.visitor)
        state.private_messages.update((len(state.history), len(state.history) + 1))
        state.history.extend([schema.ChatMessage(role="user", content="〔本地操作〕"),
                              schema.ChatMessage(role="assistant", content=notice)])
        state.pending, state.pending_private, state.pending_reference, state.failure = None, False, False, ""
        state.pop("pending_privacy_token", None)
        st.rerun()
        return
    if isolated:
        reference = False
        paused = True
    if next_private.requested(text):
        veto = (not reference and state.profile and book.previous_veto(text)
                and book.enrolled(memory_path(), state.visitor))
        next_private.arm(memory_path(), state.visitor, quote_veto_revision=state.revision if veto else None)
        ack = next_private.ACK
        if veto:
            new_chat()
            state.scope_epoch += 1
            state.revision = management.get_revision(memory_path(), state.visitor)
            ack = book.PAUSED + ack
        state.private_messages.update((len(state.history), len(state.history) + 1))
        state.history.extend([schema.ChatMessage(role="user", content=text),
                              schema.ChatMessage(role="assistant", content=ack)])
        state.pending, state.pending_private, state.pending_reference, state.failure = None, False, False, ""
        state.pop("pending_privacy_token", None)
        st.rerun()
        return
    # Honor both the last page's visible promise and the newest flag
    # under the profile lease, even if another tab consumed the former.
    token = (next_private.current(memory_path(), state.visitor) or shown) if prompt else state.get("pending_privacy_token")
    private = bool(token or paused or (per_turn and not this_turn) or management.private_turn(text)
                   or (not prompt and retry and state.pending_private))
    retry_id = state.pending.turn_id if not prompt and retry else None
    repeats = (state.pending and not state.pending_reference and not state.pending_private
               and (retry_id or book.repeats_failed(text, state.pending.user_input)))
    if (private and repeats and state.profile and not reference
            and book.suspend_failed_source(memory_path(), state.visitor, state.revision, state.pending.turn_id)):
        new_chat()
        state.revision = management.get_revision(memory_path(), state.visitor)
        state.scope_epoch += 1
        state.retry_notice = "首次写入的原话已暂停引用，仍可在记忆管理里删除。其他设置或待办请单独核对。"
    state.pending_privacy_token = token
    single = bool(state.profile and not reference and prior_quote and book.suspend_last(
        memory_path(), state.visitor, state.revision, text, prior_quote))
    if single or (private and state.profile and not reference and book.hold_privately(
            memory_path(), state.visitor, state.revision, text)):
        # Privacy refusals are local controls. Discard context, pending retries
        # and selected sources before displaying the receipt in this page.
        if token:
            next_private.finish(memory_path(), state.visitor, token)
        new_chat()
        state.scope_epoch += 1
        state.revision = management.get_revision(memory_path(), state.visitor)
        state.private_messages.update((0, 1))
        state.history.extend([schema.ChatMessage(role="user", content=text),
                              schema.ChatMessage(role="assistant", content=book.LAST_PAUSED if single else book.PAUSED)])
        st.rerun()
        return
    history = [] if private else channel_history(state, reference=reference)
    state.pending_private = private
    state.pending_reference = reference
    state.pending = schema.TurnInput(user_id=uuid4().hex if private else state.visitor,
                                     turn_id=uuid4().hex if prompt else retry_id,
                                     user_input=text, chat_history=history, off_record=private,
                                     adjacent_turn_id=None if private or reference else previous)
    state.failure = ""
    turn = state.pending
    bubble("user", turn.user_input, pending_slot)
    response_slot.caption("正在准备回复…")
    # Explicit media commands control the page. The model never supplies an audio URL.
    playback = player_reply(turn.user_input, state.selected_recording, choosing=state.choosing_song)
    try:
        # Local music and profile controls require no provider client. Keep client
        # startup inside the same error handling as the first actual request.
        if playback is None:
            ordinary = not private and not reference
            if ordinary and not prompt and retry:
                # A different tab may have written or withdrawn the evidence
                # while this page displayed the retry button. Do not add the
                # discarded input to future chat history, even as a safe reply.
                try:
                    graph_api.reserve_turn(memory_path(), turn)
                except schema.DataConflict:
                    state.pending, state.failure = None, ""
                    state.pending_private = state.pending_reference = False
                    state.retry_notice = "记忆已变化，旧请求已取消。需要继续时，请重新发送你现在想说的话。"
                    event("Graph", "旧请求已失效 · 未重试")
                    st.rerun()
                    return
            try:
                model = web_model(model_config)
            except Exception:
                # The planner normally reserves the ID before its first call.
                # A client-construction failure precedes the planner.
                if ordinary and prompt:
                    graph_api.reserve_turn(memory_path(), turn)
                raise
        if playback is not None:
            reply = playback.text
            event("Player", f"已提供《{playback.recording.title}》播放器" if playback.recording
                  else "等待选择可播放的录音")
            terminal(console)
        elif reference:
            event("Reference", f"参考 {len(state.reference_lines)} 条外部发言")
            terminal(console)
            history = graph_api._recent_history(turn.chat_history, 4096)
            reply = answer_with_transcript(model, state.reference_lines, turn.user_input, history)
            state.reference_messages.update((len(state.history), len(state.history) + 1))
        elif private:
            # This also isolates mock-tool receipts and failed attempts.
            with closing(TransientDatabase(Path("."))) as scratch:
                reply = run_graph(turn, model, console, scratch, deep_audit)
        else:
            reply = run_graph(turn, model, console, memory_path(), deep_audit,
                              approved_turn=turn.turn_id if this_turn else None)
        check_revision(turn)
    except Exception as error:
        # Memory may already be committed when generation fails. Keep only a
        # matching local receipt, never a request revoked by another page.
        check_revision(turn)
        state.failure = "本轮未完成。可以用原消息重试，或直接发送新消息。"
        if isinstance(error, APIStatusError):
            state.failure = {
                401: "模型服务未接受 API 密钥。请应用管理员核对 Secrets 中的密钥与服务地址。",
                402: "模型服务报告可用余额不足。请应用管理员查看服务账号的余额。",
                429: "请求已达到模型服务的限额。请稍后重试。",
            }.get(error.status_code, state.failure)
        # Log only the error category; provider responses can contain private turn data.
        category = f"HTTP {error.status_code}" if isinstance(error, APIStatusError) else type(error).__name__
        event("Graph", f"执行中断 · {category} · 可重试")
        st.rerun()
    if reply is None:
        state.failure = "本轮草稿均未通过审查。可以重试，或换一种说法。"
        event("Graph", "稿次耗尽 · 未发布")
        st.rerun()
    if token:
        next_private.finish(memory_path(), state.visitor, token)
        state.pop("privacy_offer", None)
    state.pop("pending_privacy_token", None)
    if (private or graph_api.explicit_scope.isolate(turn.user_input) or
            (state.profile and book.enrolled(memory_path(), state.visitor)
             and book.expose_current_only(turn.user_input))):
        # Show this exchange once. Do not reintroduce an obsolete name or a
        # retracted value through context after a later correction.
        state.private_messages.update((len(state.history), len(state.history) + 1))
    elif not reference:
        state.adjacent_turn = turn.turn_id
    state.history.extend([schema.ChatMessage(role="user", content=turn.user_input),
                          schema.ChatMessage(role="assistant", content=reply)])
    if playback is not None:
        if playback.recording is not None:
            state.selected_recording = playback.recording
        state.player_message = len(state.history) - 1 if playback.recording else None
    state.choosing_song = playback is not None and playback.recording is None
    state.pending, state.pending_private = None, False
    state.pending_reference = False
    publish(reply, response_slot)
    st.rerun()


if __name__ == "__main__":
    main()
