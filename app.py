"""Echo Studio — Streamlit front end for the V4 emotional companion graph."""
from __future__ import annotations

import base64
import io
import math
import os
import sqlite3
import time
from contextlib import contextmanager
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
from account_memory import panel as accounts
from account_memory import profile, session as resume
from account_memory.identity import AccessError
from web_music import Recording, player_reply
from web_transcript import MAX_BYTES, Line, answer_with_transcript, parse_transcript

# The root CLI has a different core package. Resolve the V4 implementation explicitly.
PACKAGE = "examples.emotional-companion.core"
graph_api = import_module(f"{PACKAGE}.graph")
schema = import_module(f"{PACKAGE}.schema")
model_api = import_module(f"{PACKAGE}.model")
name_control = import_module(f"{PACKAGE}.name_control")
address_objection = import_module(f"{PACKAGE}.memory").address_objection
fact_panel = import_module(f"{PACKAGE}.fact_panel")
fact_control = import_module(f"{PACKAGE}.fact_control")
send_control = import_module(f"{PACKAGE}.send_control")
SAFE_REPLY = import_module(f"{PACKAGE}.grounding").SAFE_REPLY
withdrawn_reminder_reply = import_module(f"{PACKAGE}.local_tools").withdrawn_reminder_reply
WELCOME = "我在。你可以说说今天的心情，也可以从一件想记住的小事聊起。"
SHORTCUTS = [
    # Label, prompt, icon, needs a personal tool receipt.
    ("聊聊心情", "今天有点累，想找个人聊聊。", "graphic_eq", False),
    ("听首歌", "放首歌吧。", "music_note", False),
    ("记个提醒", "请帮我设置一个明天早上九点散步的提醒。", "notifications", True),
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
    if "inactive_players" not in state:
        state.inactive_players = {}
    if "inactive_retries" not in state:
        state.inactive_retries = {}
    if "reference_epoch" not in state:
        state.reference_epoch, state.reference_lines, state.reference_start = 0, (), 0
        state.reference_messages = set()


def set_send_pause(paused: bool) -> None:
    state = st.session_state
    state.sending_paused = paused
    resume.mark()
    # Resuming must never replay a failed request.
    state.pending, state.failure = None, ""


def replace_reference(lines: tuple[Line, ...]) -> None:
    state = st.session_state
    if state.reference_epoch:
        state.inactive_players.pop(state.reference_epoch, None)
        state.inactive_retries.pop(state.reference_epoch, None)
    state.reference_lines, state.reference_start = lines, len(state.history)
    state.reference_epoch += 1


def new_chat() -> None:
    state = st.session_state
    state.history, state.events, state.pending, state.failure = [], [], None, ""
    state.player_message, state.selected_recording, state.choosing_song = None, None, False
    state.reference_messages = set()
    state.inactive_players.clear()
    state.inactive_retries.clear()
    state.chat_scope = 0
    if resume.active():
        resume.mark(clear=True)
        state.pop("name_seen", None)
        state.reset_name_form = True
        fact_panel.clear()
    replace_reference(())


def reference_panel() -> bool:
    state = st.session_state
    isolated = st.checkbox("逐条独立对话", key="current_only", on_change=new_chat)
    st.caption("切换会清空本页聊天、附件和待重试消息，保留已有个人记忆。只想独立处理一条，可用「这条不要保存。」开头。")
    if isolated:
        return False
    epoch = state.reference_epoch
    if state.reference_lines:
        enabled = st.toggle(f"参考已导入的 {len(state.reference_lines)} 条消息", value=True,
                            key=f"use_reference_{epoch}")
        if st.button("移除记录", key="remove_reference"):
            replace_reference(())
            st.rerun()
        return enabled
    with st.expander("导入聊天记录"):
        st.caption("可粘贴与朋友或其他 AI 的对话。提问时，记录会交给当前配置的模型。仅在本次会话使用。")
        with st.form(f"reference_form_{state.visitor}_{epoch}"):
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
                lines = (parse_transcript(upload.getvalue(), json_file=upload.name.lower().endswith(".json"))
                         if upload is not None else parse_transcript(pasted))
            except ValueError as error:
                st.error(str(error))
            else:
                replace_reference(lines)
                st.rerun()
    return False


def select_chat_scope(scope: int) -> None:
    """Keep the player and unfinished turn with the chat that owns them."""
    state = st.session_state
    if state.get("sending_paused", False):
        state.inactive_retries.clear()
    old = state.get("chat_scope", 0)
    if old == scope:
        return
    # Zero is the personal chat. Never park state for an attachment that
    # was removed or replaced, even when a different chat has a retry too.
    if old in (0, state.reference_epoch):
        state.inactive_players[old] = (state.player_message, state.selected_recording, state.choosing_song)
        if state.pending and state.failure:
            state.inactive_retries[old] = (state.pending, state.failure)
    state.player_message, state.selected_recording, state.choosing_song = state.inactive_players.pop(
        scope, (None, None, False))
    state.pending, state.failure = state.inactive_retries.pop(scope, (None, ""))
    state.chat_scope = scope


def update_name(remove: bool) -> None:
    """Run before rendering any widgets so a successful edit closes the old form."""
    state = st.session_state
    if state.current_only or state.reference_lines or not state.get("manage_memory") or "name_seen" not in state:
        return
    if remove and not state.get("confirm_name_remove"):
        return
    path = Path(state.storage.name) / "memory.sqlite3"
    try:
        value = None if remove else state.get("preferred_name_input", "")
        name_control.change(path, state.visitor, state.name_seen, value)
    except schema.DataConflict:
        state.name_error = "记录已变化，未提交本次更改。请关闭后重新查看。"
    except ValueError:
        state.name_error = "请填写与当前记录不同的称呼，限 1 至 48 个字符。"
    except (OSError, sqlite3.Error):
        state.name_error = "无法核对称呼记录。请稍后重新查看，确认后再操作。"
    else:
        state.pop("address_wait", None)
        new_chat()
        state.name_notice = "已移除称呼。" if remove else "已保存称呼。"


def review_address(use_reference: bool) -> None:
    """Check a standalone refusal before rendering any previous form or retry."""
    state = st.session_state
    if (not resume.active() or state.current_only or use_reference or state.get("sending_paused") or state.get("address_wait")
            or state.get("fact_inline")):
        return
    prompt = (state.get(f"chat_message_{state.visitor}") or "").strip()
    if profile.temporary_request(prompt) or send_control.request(prompt) or not (targets := address_objection(prompt)):
        return
    path = Path(state.storage.name) / "memory.sqlite3"
    try:
        current = name_control.read(path, state.visitor)
    except (OSError, sqlite3.Error, ValueError):
        state.address_problem = "暂时无法核对称呼。本条未发给模型，也没有修改记录，请稍后在称呼面板核对。"
        return
    if not current.value or current.value not in targets:
        return
    # Store a decision flag, not the command or a second copy of the rejected name.
    state.address_wait = True
    resume.mark()
    state.pending, state.failure = None, ""
    state.pop("name_seen", None)
    state.reset_name_form = True


def keep_address() -> None:
    st.session_state.pop("address_wait", None)
    resume.mark()
    st.session_state.reset_name_form = True


def name_panel() -> None:
    state = st.session_state
    if note := state.pop("name_notice", ""):
        st.success(note)
    if update := state.pop("name_update", ""):
        st.info(update)
    if error := state.pop("name_error", ""):
        st.warning(error)
    if state.current_only or state.reference_lines or not st.checkbox("查看或更改称呼", key="manage_memory"):
        state.pop("name_seen", None)
        return
    path = Path(state.storage.name) / "memory.sqlite3"
    if "name_seen" not in state:
        try:
            state.name_seen = name_control.read(path, state.visitor)
        except (OSError, sqlite3.Error, ValueError):
            st.warning("无法读取称呼记录，请稍后重试。")
            return
    seen = state.name_seen
    if seen.value:
        st.caption("打开时保存的称呼")
        st.text(seen.value)
    else:
        st.caption("还没有保存称呼。你希望我怎么称呼你？")
    st.caption("此处管理当前称呼，不调用模型。改动会清空本页聊天、续聊片段、选曲和重试。"
               "其他事实、模拟工具记录、已发出的请求和备份不受影响。")
    st.text_input("新称呼", max_chars=48, key="preferred_name_input")
    st.button("保存称呼", key="apply_name", on_click=update_name, args=(False,))
    if seen.value:
        approved = st.checkbox("确认移除这个称呼", key="confirm_name_remove")
        st.button("移除称呼", key="remove_name", disabled=not approved, on_click=update_name, args=(True,))


def settings() -> dict[str, str]:
    keys = ("OPENAI_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE")
    result = {key: os.environ[key] for key in keys if key in os.environ}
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


def bubble(role: str, text: str, slot=None, *, restored_day: str | None = None) -> None:
    user = role == "user"
    avatar = "" if user else '<span class="avatar" aria-hidden="true">∿</span>'
    speaker = "你" if user else "ECHO"
    if restored_day:
        speaker += f" · 续聊片段 · {escape(restored_day)}"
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
    return model_api.configured_model(config, defer=True)


@contextmanager
def chat_client(model, access):
    if isinstance(model, model_api.PreparedChat):
        with access.model(model) as client:
            yield client
    else:
        yield model


def run_graph(turn, model, console, observation=None, used=None) -> str | None:
    state = st.session_state
    record = getattr(state, "resume_record", None) if observation else None
    isolated = turn.temporary or getattr(state, "current_only", False)
    if not isolated and getattr(state, "resume_record", None):
        isolated = profile.temporary_request(turn.user_input)
    context = graph_api.PlannerContext(
        model, Path(state.storage.name) / "memory.sqlite3", current_only=isolated,
        observation=observation, today=profile.today() if record else None,
        reported_on={f.pair: f.day.isoformat() for f in record.facts} if record else None,
        personal_pairs=tuple((p.day, p.user) for p in record.recent) if record else (),
        confirmed_only=bool(record and record.confirmed_only),
        allow_checkins=state.get("allow_checkins", False) if record else True,
    )
    if context.current_only:
        turn = turn.model_copy(update={"chat_history": []})
    draft, final, reviewed = None, None, False
    event("Graph", "开始本轮")
    terminal(console)
    try:
        for update in graph().stream(turn, context=context, stream_mode="updates"):
            for node, data in update.items():
                if node == "planner":
                    event("Planner", f"规划完成 · {len(data['plan'].steps)} 个步骤")
                elif node == "memory":
                    if used is not None:
                        for fact in (*data["retrieved_memories"], *data["extracted_memories"]):
                            used.add((fact.key, fact.value))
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
                    event("Critic", f"{feedback.score}/100 · 事实 {feedback.Fact_Accuracy}/10 · {decision}")
                terminal(console)
        if not reviewed:
            raise schema.DataConflict("missing review")
    except schema.InvalidReminder:
        event("Tool", "提醒输入需要确认 · 未执行")
        terminal(console)
        return schema.InvalidReminder.reply
    except (schema.DataConflict, sqlite3.IntegrityError):
        event("Graph", "数据冲突 · 使用安全回复")
        terminal(console)
        return SAFE_REPLY
    return final


def main() -> None:
    st.set_page_config(page_title="Echo Studio · 回声", page_icon="🎧", layout="wide")
    if "account_blocked" in st.session_state:
        accounts.blocked()
    initialize()
    markup(STYLE)
    # Clear both surfaces even if a rerun stops during identity/version checks.
    room, sidebar = st.empty(), st.sidebar.empty()
    try:
        with resume.enter() as access:
            if access.enabled:
                with room.container():
                    render_room(access, sidebar)
            else:
                render_room(access, st.sidebar)
    except AccessError as error:
        room.empty()
        sidebar.empty()
        accounts.blocked(error)


def render_room(access, sidebar_slot) -> None:
    state = st.session_state
    paused = state.get("sending_paused", False)
    try:
        model = None if paused else web_model(settings())
    except ValueError:
        model = None

    with sidebar_slot.container():
        markup('<div class="brand"><span class="mark"><i></i><i></i><i></i><i></i><i></i></span>'
               '<div><strong>Echo Studio</strong><small>COMPANION CONSOLE</small></div></div>')
        accounts.panel(access)
        st.button("新对话", icon=":material/add:", key="new_chat", width="stretch", on_click=new_chat)
        if paused:
            st.button("恢复向模型发送", key="resume_sending", width="stretch", on_click=set_send_pause, args=(False,))
        else:
            st.button("暂停向模型发送", key="pause_sending", width="stretch", on_click=set_send_pause, args=(True,),
                      help="清除待重试消息，保留现有记录。账号续聊会同步暂停状态，访客只限本次连接。网页输入仍会到达应用服务器。")
        use_reference = reference_panel()
        # A retry belongs to the same attachment (or personal chat) as its first attempt.
        scope = state.reference_epoch if use_reference else 0
        select_chat_scope(scope)
        deciding = editing = False
        if resume.active():
            if state.pop("reset_name_form", False):
                state.manage_memory = False
                state.pop("preferred_name_input", None)
                state.pop("confirm_name_remove", None)
            st.checkbox("允许本页追加待办关怀", key="allow_checkins",
                        disabled=paused or state.current_only or use_reference,
                        help="仅在本次连接中追加待办跟进，不创建通知。")
            deciding = state.get("address_wait", False) and not state.current_only and not use_reference
            if not deciding:
                name_panel()
            editing = fact_panel.inline_open()
            with st.empty().container():
                if not editing:
                    fact_panel.panel(new_chat, retention=accounts.retention)
                    accounts.add_preference(access)
        markup('<div class="side-label">极客终端 / HACKER TERMINAL</div>')
        console = st.empty()
        terminal(console)
        if resume.active():
            if state.resume_record.confirmed_only:
                st.caption("仅同步称呼和已确认的事实。其他记录可在「查看或更改其他记忆」中确认。")
            else:
                st.caption("新对话清空续聊片段，保留个人事实。临时内容请用「这条不要保存。」开头。")
        else:
            markup('<div class="session-note"><div><b>会话记忆 · SQLite</b><br>新对话保留本次连接的记忆；刷新页面会开启独立会话。</div></div>')

    status = "对话就绪" if model else "待配置模型"
    if paused:
        status = "已暂停发送"
    elif isinstance(model, model_api.DeepSeekChat) or (
            isinstance(model, model_api.PreparedChat) and model.backend is model_api.DeepSeekChat):
        status = "DeepSeek · 对话就绪"
    dot = "dot" if model else "dot off"
    markup(f'<div class="topbar"><div>工作台<span class="slash">/</span><b>对话空间</b></div>'
           f'<span class="status"><i class="{dot}"></i>{status}</span></div>')
    markup('<section class="hero"><img alt="" src="data:image/png;base64,' + signal_art() + '">'
           '<div class="kicker">ECHO / COMPANION</div><h1>回声空间</h1><p>此刻，想从哪里聊起？</p></section>')
    if paused:
        st.warning(send_control.PAUSED + "本次连接内新对话仍暂停。侧栏恢复后，已有记忆和已启用的参考记录可再次使用。")
    elif model is None:
        st.info("模型尚未配置。请在部署设置的 Secrets 中填写 OPENAI_MODEL 和 OPENAI_API_KEY。")

    if resume.active():
        fact_panel.display_result()
    if state.current_only and model is not None:
        st.info("逐条独立对话已开启。消息仍在本页显示，模型只收到当前一条。不会读写个人记忆、参考附件或创建提醒。")
    choice = None
    with st.container(key="room"):
        markup('<div class="roomhead"><b>实时对话</b><span class="micro">CONVERSATION</span></div>')
        bubble("assistant", WELCOME)
        if not editing and not deciding and not state.history and not state.pending:
            with st.container(key="choices", horizontal=True):
                for index, (label, prompt, icon, needs_receipt) in enumerate(SHORTCUTS):
                    if needs_receipt and (state.current_only or use_reference):
                        continue
                    if st.button(label, key=f"topic_{index}", icon=f":material/{icon}:", disabled=model is None):
                        choice = prompt
        for index, message in enumerate(state.history):
            bubble(message.role, message.content, restored_day=message.prior_day if message.from_handoff else None)
            if index == state.player_message and state.selected_recording is not None:
                render_player(state.selected_recording)
        pending_slot, response_slot = st.empty(), st.empty()
        if state.pending:
            bubble("user", state.pending.user_input, pending_slot)
        retry = False
        if state.failure:
            st.warning(state.failure)
            retry = st.button("重试本轮", key="retry", icon=":material/refresh:",
                              disabled=model is None or editing or deciding)
        elif state.inactive_retries:
            st.warning("另一个对话有未完成的消息，切回原来的参考开关状态后可以重试。")
    if editing:
        with st.empty().container():
            fact_panel.panel(new_chat, retention=accounts.retention)
    if deciding:
        st.info("这条没有发给模型，也没有移除称呼。你可以更改或移除称呼，或者保留记录。")
        if state.reference_lines:
            st.caption("请先移除参考记录，再更改或移除称呼。")
        else:
            name_panel()
        st.button("保留现有称呼", key="keep_address", on_click=keep_address)
    submitted = st.chat_input("写下你想说的话…", max_chars=4096, key=f"chat_message_{state.visitor}",
                              disabled=model is None or editing or deciding,
                              on_submit=review_address, args=(use_reference,))
    if problem := state.pop("address_problem", ""):
        st.warning(problem)
        return
    if editing or deciding:
        return
    prompt = (submitted or choice or "").strip()
    veto = send_control.request(prompt)
    if veto == "pause":
        set_send_pause(True)
        st.rerun()
    if veto == "skip":
        st.info(send_control.SKIPPED)
        return
    if resume.active() and fact_control.request(prompt):
        fact_panel.offer()
        return
    if not model or not (prompt or retry):
        return
    if prompt:
        history = [message for i, message in enumerate(state.history)
                   if (i in state.reference_messages) == use_reference
                   and (not use_reference or i >= state.reference_start)]
        state.pending = schema.TurnInput(user_id=state.visitor, turn_id=uuid4().hex,
                                         user_input=prompt, chat_history=history)
    state.failure = ""
    turn = state.pending
    if turn.temporary or (resume.active() and profile.temporary_request(turn.user_input)):
        # Clear before any model I/O. Never retain either side for replay.
        state.pending = None
        bubble("user", turn.user_input, pending_slot)
        st.info("本条仍发送给模型。跳过历史、个人记忆和附件，问答只显示到下次页面更新。服务商可能留存请求。")
        try:
            with chat_client(model, access) as client:
                reply = run_graph(turn, client, console)
        except AccessError:
            raise
        except Exception:
            reply = None
        if reply is None:
            st.warning("本条未能完成，未保留重试内容。")
        else:
            publish(reply, response_slot)
        return
    bubble("user", turn.user_input, pending_slot)
    response_slot.caption("正在准备回复…")
    # Explicit media commands control the page. The model never supplies an audio URL.
    playback = player_reply(turn.user_input, state.selected_recording, choosing=state.choosing_song)
    try:
        if playback is not None:
            reply = playback.text
            event("Player", f"已提供《{playback.recording.title}》播放器" if playback.recording
                  else "等待选择可播放的录音")
            terminal(console)
        elif not use_reference and (withdrawn := withdrawn_reminder_reply(turn.user_input)):
            reply = withdrawn
            event("Tool", "本条提醒已撤回 · 未执行")
            terminal(console)
        elif use_reference and state.reference_lines:
            event("Reference", f"参考 {len(state.reference_lines)} 条外部发言")
            terminal(console)
            history = graph_api._recent_history(turn.chat_history, 4096)
            with chat_client(model, access) as client:
                reply = answer_with_transcript(client, state.reference_lines, turn.user_input, history)
        else:
            observation = None if state.current_only else name_control.Observation(turn, retire_lookups=True)
            used = set()
            with resume.reviewed_turn() as approve:
                with chat_client(model, access) as client:
                    reply = run_graph(turn, client, console, observation, used)
                if reply not in (None, SAFE_REPLY, schema.InvalidReminder.reply):
                    if observation:
                        notice = observation.finish(Path(state.storage.name) / "memory.sqlite3")
                        if resume.active():
                            access.complete(turn, reply, used=used,
                                            ordinary=not graph_api.requested_tools(turn.user_input))
                            if notice:
                                state.pop("name_seen", None)
                                state.reset_name_form = True
                                state.name_update = notice
                    approve()
        access.check()
    except AccessError:
        raise
    except resume.ReviewRequired as error:
        response_slot.empty()
        state.pending = None
        if isinstance(error, resume.UnsupportedProposal):
            st.warning("本轮包含无法同步的记录或已达到记忆上限，未保存。请在侧栏核对记忆，或使用临时消息。")
        else:
            st.warning("这条与已确认的记忆有出入，本轮没有保存。请在侧栏「查看或更改其他记忆」中核对后手动修改。")
        return
    except Exception as error:
        response_slot.empty()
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
        response_slot.empty()
        state.failure = "本轮草稿均未通过审查。可以重试，或换一种说法。"
        event("Graph", "稿次耗尽 · 未发布")
        st.rerun()
    if use_reference:
        # This includes local player commands. Neither side of the exchange
        # should become personal history after the attachment is removed.
        state.reference_messages.update((len(state.history), len(state.history) + 1))
    day = profile.today().isoformat() if resume.active() and not use_reference and not state.current_only else None
    state.history.extend(
        schema.ChatMessage(role=role, content=text, name_version=turn.history_version or 0,
                           memory_id=turn.turn_id, prior_day=day)
        for role, text in (("user", turn.user_input), ("assistant", reply))
    )
    if playback is not None:
        if playback.recording is not None:
            state.selected_recording = playback.recording
        state.player_message = len(state.history) - 1 if playback.recording else None
    state.choosing_song = playback is not None and playback.recording is None
    state.pending = None
    publish(reply, response_slot)
    st.rerun()


if __name__ == "__main__":
    main()
