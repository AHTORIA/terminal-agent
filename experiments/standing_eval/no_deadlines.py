"""Single change: a deadline instruction can affect only its immediate reply. Run in isolation."""
from dataclasses import replace
from candidate import Profile, settings

_original = settings.changes


def one_reply(state, now):
    return [replace(op, scope="turn", until=None) if op.scope == "timed" else op
            for op in _original(state, now)]


settings.changes = one_reply


def factory():
    return Profile()
