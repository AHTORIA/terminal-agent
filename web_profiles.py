"""Opt-in single-server profiles. A recovery code is a bearer credential."""
from __future__ import annotations

import hashlib
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

_CODE = re.compile(r"echo1_[A-Za-z0-9_-]{43}")


@dataclass(frozen=True)
class Profile:
    database: Path
    user_id: str


def profile_root(config: Mapping[str, str]) -> Path | None:
    """Configuration is server-side only. Never create a directory on page load."""
    if config.get("ECHO_PROFILES", "1").strip().lower() not in {"1", "yes", "true", "on"}:
        return None
    base = config.get("ECHO_PROFILE_DIR", "").strip()
    return (Path(base) if base else Path(__file__).parent / "data") / "echo-profiles"


def contains_code(text: str) -> bool:
    return bool(_CODE.search(text))


def _profile(root: Path, code: str) -> Profile:
    def digest(purpose: str) -> str:
        return hashlib.sha256(f"{purpose}/{code}".encode("ascii")).hexdigest()

    return Profile(root / (digest("db") + ".sqlite3"), digest("user"))


def create_profile(root: Path) -> tuple[Profile, str]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Keep SQLite journals and future sidecars out of git in custom directories too.
    try:
        with (root / ".gitignore").open("x", encoding="utf-8") as guard:
            guard.write("*\n")
    except FileExistsError:
        pass
    code = "echo1_" + secrets.token_urlsafe(32)
    profile = _profile(root, code)
    profile.database.touch(mode=0o600, exist_ok=False)
    return profile, code


def restore_profile(root: Path, code: str) -> Profile | None:
    code = code.strip()
    if not _CODE.fullmatch(code):
        return None
    profile = _profile(root, code)
    if profile.database.is_symlink() or not profile.database.is_file():
        return None
    return profile
