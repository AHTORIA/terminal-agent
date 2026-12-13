"""R21 synthetic conversations. Public API: users(split). See PROTOCOL.md.

The design below is for independent inspection *after* predictor freeze.
No rows, including development rows, are sampled at import time.
"""

from collections.abc import Iterator
from hashlib import sha256
from random import Random
from typing import NamedTuple

__all__ = ["users"]

Move = tuple[int, int]
Cue = tuple[bool, tuple[int, ...], int | None]
Truth = tuple[int | None, int | None]
Day = tuple[tuple[Move, ...], tuple[Cue, ...], Truth]
Row = tuple[str, str, tuple[Day, ...]]


class _Story(NamedTuple):
    kind: str
    same: float = .5           # P(two initial directions coincide)
    lo: int = 0                # zero-based change day, inclusive bounds
    hi: int = 0
    width: int = 0             # half width of a gradual crossing
    hazard: float = 0.         # change probability per context and day


class _Routine(NamedTuple):
    skip: float              # empty day
    density: float           # otherwise 1 + Binomial(4, density) actions
    focus: float             # probability of the person's frequent context
    stay: float              # extra probability of repeating a context
    habit: float             # base probability of a habitual logged action
    swing: float             # shift for the first two versus later positions
    react: float             # adapt from delivered evidence in one context
    silence: tuple[int, int] = (0, 0)  # zero-based interval [start, end)


class _Voice(NamedTuple):
    respond: float
    direction: float         # mixture weight of the actual preference
    tone: float              # shared day-level sign
    order: float             # first two turns positive, later turns negative
    affinity: float          # probability a fresh mood follows personal style
    persist: float           # probability of retaining the previous day's mood
    repeat: float            # probability of adding a cluster of 1 to 3 echoes
    extra: float             # extra repetition for the person's habitual sign
    fidelity: float          # echo agrees with the initiating sign


class _Record(NamedTuple):
    lag: float               # defer initial response by 1 or 2 turns
    broad: float             # include distractors if possible
    point: float             # supply a hint
    right: float             # accuracy conditional on ambiguity and a hint


class _Cell(NamedTuple):
    code: str
    story: _Story
    routine: _Routine
    voice: _Voice
    record: _Record


class _Panel(NamedTuple):
    root: str
    per_cell: int
    horizon: int
    cells: tuple[_Cell, ...]


_NO = _Story("none")
_EXACT = _Record(0., 0., 0., 0.)

# Each negative control mirrors the observation law of one blind positive
# stratum, but the subjects and every random stream are separate.
_D_BLIND = _Cell("D06", _Story("fixed"),
                 _Routine(.14, .52, .57, .58, .58, .24, .34),
                 _Voice(.62, 0., .45, .28, .88, .82, .17, .53, .96),
                 _Record(.64, .59, .70, .45))
_X_BLIND = _Cell("X08", _Story("fixed"),
                 _Routine(.19, .68, .63, .45, .53, .34, .57),
                 _Voice(.68, 0., .51, .37, .79, .74, .23, .49, .97),
                 _Record(.47, .73, .58, .39))

_PANELS = {
    "dev": _Panel("70a6937f370f612e31e71c373cf14764b899e4177d8a48a9", 8, 48, (
        _Cell("D01", _Story("fixed"),
              _Routine(.08, .50, .50, .05, .50, 0., 0.),
              _Voice(.72, .58, 0., 0., .5, 0., 0., 0., 1.), _EXACT),
        _Cell("D02", _Story("fixed", 1.),
              _Routine(.12, .65, .68, .30, .70, 0., .18, (26, 40)),
              _Voice(.57, .36, .40, 0., .86, .65, .28, .45, .98),
              _Record(.40, .62, .45, .74)),
        _Cell("D03", _Story("single", 0., 19, 31),
              _Routine(.09, .63, .66, .14, .62, .10, .48),
              _Voice(.68, .53, .20, .10, .63, .49, .20, .15, .95),
              _Record(.32, .44, .67, .80)),
        _Cell("D04", _Story("glide", .5, 16, 32, 9),
              _Routine(.16, .59, .55, .34, .53, .11, .25),
              _Voice(.63, .61, .19, .05, .74, .58, .11, .28, .94),
              _Record(.53, .68, .51, .66)),
        _Cell("D05", _Story("fixed", 0.),
              _Routine(.10, .73, .79, .38, .53, .36, .31),
              _Voice(.71, .32, .11, .39, .77, .42, .26, .34, .97),
              _Record(.41, .75, .47, .57)),
        _D_BLIND,
    )),
    "dev-null": _Panel("58dd4dfeeb52324c7b3a15897469c3cff7562aa1747dcdd5", 10, 48, (
        _Cell("V01", _NO,
              _Routine(.15, .44, .52, .1, .5, 0., 0.),
              _Voice(.62, 0., 0., 0., .5, 0., 0., 0., 1.), _EXACT),
        _Cell("V02", _NO,
              _Routine(.11, .57, .68, .43, .72, .10, .22),
              _Voice(.67, 0., .85, 0., .91, .72, .23, .65, .98),
              _Record(.38, .55, .41, .76)),
        _Cell("V03", _NO,
              _Routine(.08, .75, .55, .20, .50, .38, 0.),
              _Voice(.76, 0., 0., .77, .5, 0., 0., 0., 1.),
              _Record(.04, .15, 0., 0.)),
        _D_BLIND._replace(code="V04", story=_NO),
    )),
    "test": _Panel("f684970840a9a51658d5b2ef67008c16261d3a0ec12c1ee7", 24, 80, (
        _Cell("X01", _Story("fixed"),
              _Routine(.14, .57, .5, 0., .5, 0., 0.),
              _Voice(.63, .48, 0., 0., .5, 0., 0., 0., 1.), _EXACT),
        _Cell("X02", _Story("fixed", 1.),
              _Routine(.09, .55, .71, .33, .66, .06, .26, (31, 59)),
              _Voice(.49, .43, .31, .03, .73, .74, .21, .39, .97),
              _Record(.46, .58, .44, .65)),
        _Cell("X03", _Story("fixed", 0.),
              _Routine(.15, .60, .84, .51, .76, .06, .44),
              _Voice(.58, .41, .37, .09, .93, .69, .32, .48, .96),
              _Record(.65, .82, .61, .52)),
        _Cell("X04", _Story("both", .35, 32, 53),
              _Routine(.13, .71, .54, .47, .62, .08, .70),
              _Voice(.67, .48, .29, .06, .74, .61, .14, .46, .95),
              _Record(.38, .61, .72, .73)),
        _Cell("X05", _Story("glide", .69, 22, 57, 14),
              _Routine(.07, .67, .61, .15, .64, .18, .19),
              _Voice(.71, .55, .24, .11, .63, .57, .26, .21, .93),
              _Record(.56, .54, .54, .83)),
        _Cell("X06", _Story("renew", .5, hazard=.035),
              _Routine(.24, .46, .66, .29, .71, .11, .52),
              _Voice(.51, .39, .47, .04, .82, .84, .33, .44, .99),
              _Record(.43, .71, .34, .61)),
        _Cell("X07", _Story("fixed", 0.),
              _Routine(.08, .81, .59, .27, .52, .37, .22),
              _Voice(.72, .30, .13, .50, .69, .56, .13, .33, .95),
              _Record(.27, .49, .50, .68)),
        _X_BLIND,
    )),
    "null": _Panel("09a1916eb0202de4072034be8c72b2b24ce6a8ad7d91b376", 32, 80, (
        _Cell("Z01", _NO,
              _Routine(.13, .53, .55, .17, .54, 0., 0.),
              _Voice(.70, 0., 0., 0., .5, 0., 0., 0., 1.),
              _Record(.14, .32, .54, .63)),
        _Cell("Z02", _NO,
              _Routine(.14, .64, .65, .28, .78, .02, .32),
              _Voice(.75, 0., .89, 0., .93, .67, .24, .69, .99),
              _Record(.44, .67, .43, .77)),
        _Cell("Z03", _NO,
              _Routine(.17, .58, .73, .54, .63, .17, .41),
              _Voice(.67, 0., .82, .04, .5, .95, .38, .32, .94),
              _Record(.36, .71, .33, .64)),
        _Cell("Z04", _NO,
              _Routine(.05, .84, .56, .11, .50, .43, 0.),
              _Voice(.81, 0., 0., .71, .5, 0., .07, 0., .99),
              _Record(.12, .26, .37, .83)),
        _Cell("Z05", _NO,
              _Routine(.12, .72, .58, .66, .55, .08, .90),
              _Voice(.73, 0., .76, .06, .72, .84, .26, .48, .97),
              _Record(.52, .77, .59, .43)),
        _X_BLIND._replace(code="Z06", story=_NO),
    )),
}


def _key(root: bytes, *path: str | int) -> bytes:
    # Length-prefixed, typed fields. No dependence on process hash randomization.
    h = sha256(root)
    for field in path:
        chunk = (("s" if isinstance(field, str) else "i") + str(field)).encode("ascii")
        h.update(len(chunk).to_bytes(2, "big"))
        h.update(chunk)
    return h.digest()


def _rng(root: bytes, *path: str | int) -> Random:
    return Random(int.from_bytes(_key(root, *path), "big"))


def _preferences(story: _Story, key: bytes, count: int):
    """Yield current direction and strength. A separate stream owns all truth."""
    if story.kind == "none":
        for _ in range(count):
            yield (None, None), (0., 0.)
        return

    rng = _rng(key, "truth")
    first = rng.randrange(2)
    original = (first, first if rng.random() < story.same else 1 - first)
    singled = rng.randrange(2)
    dates = (rng.randint(story.lo, story.hi), rng.randint(story.lo, story.hi))
    current = list(original)
    for day in range(count):
        strength = (1., 1.)
        if story.kind in ("single", "both"):
            if day == dates[0]:
                for c in range(2):
                    if story.kind == "both" or c == singled:
                        current[c] ^= 1
        elif story.kind == "glide":
            # The zero crossing lies between adjacent days, never on a tie.
            current = [original[c] ^ int(day >= dates[c]) for c in range(2)]
            strength = tuple(min(1., abs(day + .5 - k) / story.width) for k in dates)
        elif story.kind == "renew":
            if day:
                for c in range(2):
                    if rng.random() < story.hazard:
                        current[c] ^= 1
        elif story.kind != "fixed":
            raise ValueError(story.kind)
        yield tuple(current), strength


class _Person(NamedTuple):
    focus: int
    habit: tuple[int, int]
    reactive: int
    agreeable: bool


def _person(key: bytes) -> _Person:
    r = _rng(key, "traits")
    return _Person(r.randrange(2), (r.randrange(2), r.randrange(2)),
                   r.randrange(2), bool(r.randrange(2)))


def _bit(bit: int, p: float, rng: Random) -> int:
    return bit if rng.random() < p else 1 - bit


def _phase(turn: int) -> int:
    return 1 if turn < 2 else -1


def _action(context: int, moves: list[Move], cues: list[Cue],
            person: _Person, routine: _Routine, rng: Random) -> int:
    # Policy sees neither truth nor the private source or pending deliveries.
    if context == person.reactive and cues and rng.random() < routine.react:
        sign, sources, hint = cues[-1]
        source = hint if hint is not None else sources[-1]
        if moves[source][0] == context:
            a = moves[source][1]
            return a if sign else 1 - a
    p = routine.habit + _phase(len(moves)) * routine.swing
    return _bit(person.habit[context], p, rng)


def _positive(voice: _Voice, mood: bool, turn: int, move: Move,
              truth: Truth, strength: tuple[float, float]) -> float:
    signed = voice.tone * (1 if mood else -1) + voice.order * _phase(turn)
    if voice.direction:
        c, a = move
        signed += voice.direction * strength[c] * (1 if a == truth[c] else -1)
    return .5 * (1. + signed)


class _Parcel(NamedTuple):
    due: int
    origin: int
    copy: int
    sign: bool


def _wording(item: _Parcel, n_seen: int, rec: _Record, rng: Random) -> Cue:
    linked = [item.origin]
    if n_seen > 1 and rng.random() < rec.broad:
        other = [i for i in range(n_seen) if i != item.origin]
        linked.extend(rng.sample(other, rng.randint(1, len(other))))
    sources = tuple(sorted(linked))
    hint = None
    if rng.random() < rec.point:
        if len(sources) == 1 or rng.random() < rec.right:
            hint = item.origin
        else:
            hint = max(i for i in sources if i != item.origin)
    return item.sign, sources, hint


_CHANNELS = ("calendar", "topic", "action", "reply", "sign",
             "echo", "delay", "wording")


def _conversation(cell: _Cell, key: bytes, day: int, person: _Person, mood: bool,
                  truth: Truth, strength: tuple[float, float],
                  trace: list[tuple[_Parcel, int, Cue]] | None = None) -> Day:
    routine, voice, rec = cell.routine, cell.voice, cell.record
    day_key = _key(key, "day", day)
    calendar, topic, action, reply, sign, echo, delay, wording = (
        _rng(day_key, name) for name in _CHANNELS
    )
    if calendar.random() < routine.skip:
        return (), (), truth
    turns = 1 + sum(calendar.random() < routine.density for _ in range(4))
    muted = routine.silence[0] <= day < routine.silence[1]
    moves, cues, pending = [], [], []

    def deliver(flush: bool = False) -> None:
        pending.sort()
        while pending and len(cues) < 8 and (flush or pending[0].due < len(moves)):
            parcel = pending.pop(0)
            cue = _wording(parcel, len(moves), rec, wording)
            cues.append(cue)
            if trace is not None:
                trace.append((parcel, len(moves), cue))

    for j in range(turns):
        if moves and topic.random() < routine.stay:
            c = moves[-1][0]
        else:
            c = _bit(person.focus, routine.focus, topic)
        a = _action(c, moves, cues, person, routine, action)
        moves.append((c, a))
        if not muted and reply.random() < voice.respond:
            positive = sign.random() < _positive(voice, mood, j, (c, a), truth, strength)
            p = voice.repeat + voice.extra * (positive == person.agreeable)
            copies = echo.randint(1, 3) if echo.random() < p else 0
            due = j + (delay.randint(1, 2) if delay.random() < rec.lag else 0)
            pending.append(_Parcel(due, j, 0, positive))
            for k in range(1, copies + 1):
                due += delay.randrange(2)
                same = echo.random() < voice.fidelity
                pending.append(_Parcel(due, j, k, positive if same else not positive))
        deliver()
    deliver(flush=True)
    return tuple(moves), tuple(cues), truth


def _days(cell: _Cell, key: bytes, count: int) -> Iterator[Day]:
    person = _person(key)
    mood_rng = _rng(key, "mood")
    v = cell.voice
    mood = False
    for day, (truth, strength) in enumerate(_preferences(cell.story, key, count)):
        if day == 0 or mood_rng.random() >= v.persist:
            mood = person.agreeable if mood_rng.random() < v.affinity else not person.agreeable
        yield _conversation(cell, key, day, person, mood, truth, strength)


def _roster(panel: _Panel):
    root = bytes.fromhex(panel.root)
    records = []
    for cell in panel.cells:
        for serial in range(panel.per_cell):
            subject = _key(root, "subject", cell.code, serial)
            uid = "u" + _key(subject, "id").hex()[:24]
            records.append((uid, cell, subject))
    return sorted(records, key=lambda entry: entry[0])


def users(split: str) -> Iterator[Row]:
    """Yield (opaque_id, scene_code, days) in deterministic opaque-ID order.

    Only past (moves, cues) belong to the predictor. Labels and identifying
    fields are for evaluation. No I/O, network, or global PRNG state is used.
    """
    if split not in _PANELS:
        raise ValueError("expected one of dev, dev-null, test, null")
    panel = _PANELS[split]
    for uid, cell, key in _roster(panel):
        yield uid, cell.code, tuple(_days(cell, key, panel.horizon))
