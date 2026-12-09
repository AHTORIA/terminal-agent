"""Chat transport controls for recordings shipped with the web app."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Recording:
    title: str
    aliases: tuple[str, ...]
    path: Path
    credit: str
    source: str
    license_url: str


PASSACAGLIA = Recording(
    title="帕萨卡利亚",
    aliases=("帕萨卡利亚", "帕萨卡里亚", "帕薩卡利亞", "帕薩卡里亞", "Passacaglia"),
    path=Path(__file__).resolve().parent / "assets" / "audio" / "passacaglia.ogg",
    credit="小提琴 Roxana Pavel Goldstein · 中提琴 Elias Goldstein",
    source="https://commons.wikimedia.org/wiki/File:Johan_Halvorsen_-_Passacaglia_on_a_theme_by_Handel.ogg",
    license_url="https://creativecommons.org/licenses/by-sa/2.0/",
)
CATALOG = (PASSACAGLIA,)


@dataclass(frozen=True)
class PlayerReply:
    text: str
    recording: Recording | None = None


# Match whole transport commands so a quotation, negation, or request to discuss a
# piece stays in the conversation graph. Track names are resolved against the catalog.
_REQUEST = re.compile(
    r"(?:我)?(?:今天|现在)?(?:我)?(?:请|麻烦)?(?:帮我|给我)?(?:想要|想|要)?"
    r"(?:直接)?(?:听听|听一下|听|播放|放一首|放首|放|播)(?P<title>.+?)"
)
_FOLLOWUP = re.compile(r"(?:那就|那|就|请)?(?:直接听|直接播放|就听这首|听这首|播放吧|再听一遍|重播)")
_GENERIC = {"音乐", "点音乐", "首歌", "一首歌", "歌", "曲子", "首曲子"}


def player_reply(user_input: str, previous: Recording | None) -> PlayerReply | None:
    text = unicodedata.normalize("NFKC", user_input).strip().rstrip("。.!！").strip()
    if _FOLLOWUP.fullmatch(text):
        if previous is None:
            return PlayerReply("你想听哪一首？可以试试说「想听帕萨卡利亚」。")
        return PlayerReply(f"点下面的 ▶，就能在这里听《{previous.title}》。", previous)
    match = _REQUEST.fullmatch(text)
    if not match:
        return None
    title = match["title"].removesuffix("吧").strip()
    quoted = title.startswith("《") and title.endswith("》")
    if quoted:
        title = title[1:-1].strip()
    for recording in CATALOG:
        if title.casefold() in {alias.casefold() for alias in recording.aliases}:
            return PlayerReply(f"给你选了《{recording.title}》，点下面的 ▶ 就能听。", recording)
    if title in _GENERIC and not quoted:
        return PlayerReply(f"一起听首《{PASSACAGLIA.title}》吧。点下面的 ▶ 开始播放。", PASSACAGLIA)
    if quoted and not re.search(r"[《》。，,！？!?]", title):
        return PlayerReply(f"曲库里暂时没有《{title}》的录音。现在可以在这里听《{PASSACAGLIA.title}》。")
    return None
