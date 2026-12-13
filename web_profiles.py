"""Opt-in single-server profiles. A recovery code is a bearer credential."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from contextlib import closing
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Mapping

from profile_vault import STORAGE_ERRORS, VaultDatabase, VaultError

_CODE = re.compile(r"echo[12]_[A-Za-z0-9_-]{43}")
contains_code = import_module("examples.emotional-companion.core.management").contains_code


@dataclass(frozen=True, repr=False)
class Profile:
    database: VaultDatabase
    user_id: str
    legacy: Path | None

    @property
    def plaintext_remains(self) -> bool:
        return self.legacy is not None and self.legacy.is_file()


def profile_root(config: Mapping[str, str]) -> Path | None:
    """Configuration is server-side only. Never create a directory on page load."""
    if config.get("ECHO_PROFILES", "1").strip().lower() not in {"1", "yes", "true", "on"}:
        return None
    base = config.get("ECHO_PROFILE_DIR", "").strip()
    return (Path(base) if base else Path(__file__).parent / "data") / "echo-profiles"


def _profile(root: Path, code: str) -> Profile:
    if not _CODE.fullmatch(code) or root.is_symlink():
        raise VaultError("Invalid profile location or credential")

    def digest(purpose: str) -> str:
        return hashlib.sha256(f"{purpose}/{code}".encode("ascii")).hexdigest()

    # Legacy users retain their row identifiers. The file locator and key
    # have separate domains and neither can be used as a recovery code.
    user_id = digest("user")
    destination = root / ("vault2-" + digest("vault2") + ".sqlite3")
    key = hmac.digest(code.encode("ascii"), b"echo/v2/sqlcipher", "sha256")
    legacy = root / (digest("db") + ".sqlite3") if code.startswith("echo1_") else None
    return Profile(VaultDatabase(destination, user_id, key), user_id, legacy)


def create_profile(root: Path) -> tuple[Profile, str]:
    if root.is_symlink():
        raise VaultError("Profile directory must not be a symbolic link")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Keep SQLite journals and future sidecars out of git in custom directories too.
    try:
        with (root / ".gitignore").open("x", encoding="utf-8") as guard:
            guard.write("*\n")
    except FileExistsError:
        pass
    code = "echo2_" + secrets.token_urlsafe(32)
    profile = _profile(root, code)
    profile.database.initialize()
    return profile, code


def restore_profile(root: Path, code: str, *, migrate_plaintext: bool = False) -> Profile | None:
    code = code.strip()
    if not _CODE.fullmatch(code):
        return None
    try:
        profile = _profile(root, code)
        if not os.path.lexists(profile.database.path):
            if not (migrate_plaintext and profile.plaintext_remains):
                return None
            profile.database.initialize(profile.legacy)
        with closing(profile.database.connect(full=True)):
            return profile
    except STORAGE_ERRORS:
        # A damaged encrypted file must never fall back to the legacy copy.
        return None
