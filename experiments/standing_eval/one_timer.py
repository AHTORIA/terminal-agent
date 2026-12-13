"""Single change: replace the previous deadline for a slot, discarding any overlap."""
from candidate import Profile, settings

_original = settings.commit


def replace_timer(db, state, ops, now, extracted):
    outcome = _original(db, state, ops, now, extracted)
    for slot in {c.slot for c in ops if c.scope == "timed"}:
        db.execute("""DELETE FROM companion_settings WHERE user_id=? AND slot=? AND until_at IS NOT NULL
            AND id<>(SELECT max(id) FROM companion_settings WHERE user_id=? AND slot=? AND until_at IS NOT NULL)""",
                   (state.user_id, slot, state.user_id, slot))
    return outcome


settings.commit = replace_timer


def factory():
    return Profile()
