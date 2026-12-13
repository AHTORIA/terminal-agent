"""CF-01. One ephemeral ledger per authenticated principal. No text or I/O."""
from dataclasses import dataclass
from itertools import combinations

ACTIONS = frozenset('LRA')


@dataclass(frozen=True)
class Event:
    id: int
    day: int
    cell: int
    win: str
    lose: str
    until: int | None = None
    private: bool = False


@dataclass(frozen=True)
class Decision:
    action: str
    # Internal audit only. Never send to the model.
    read: tuple = ()
    edges: tuple = ()


def infer(rows, cell, method):
    """rows ordered by (day,id); projection masks 0,1,2,3."""
    if not rows:
        return None
    if method == 'pool':
        return rows[-1].win
    if method in ('F1','F1noRisk'):
        rows = [e for e in rows if rows[-1].day-e.day <= 40]
    last = {e.cell:e for e in rows}
    if method == 'exact':
        return last[cell].win if cell in last else None
    for size in range(3):
        predictions = set()
        for mask in range(4):
            if mask.bit_count() != size:
                continue
            groups = {}
            for c,e in last.items():
                if groups.setdefault(c & mask, e.win) != e.win:
                    break
            else:
                predictions.add(groups.get(cell & mask))
        if predictions:
            return next(iter(predictions)) if len(predictions)==1 else None


class Ledger:
    def __init__(self):
        self._rows = {}

    def add(self, e):
        if type(e) is not Event or type(e.private) is not bool:
            raise ValueError('unclassified')
        if e.private:
            return
        if (any(type(x) is not int or x < 0 for x in (e.id,e.day,e.cell))
                or e.cell > 3 or e.win not in ACTIONS or e.win == e.lose
                or (e.lose != '' and e.lose not in ACTIONS)
                or (e.until is not None and (type(e.until) is not int or e.until <= e.day))
                or (not e.lose and e.until is None)):
            raise ValueError('malformed event')
        if e.id in self._rows and self._rows[e.id] != e:
            raise ValueError('id collision')
        self._rows[e.id] = e

    def erase(self, key):
        self._rows.pop(key, None)

    def history(self, key, day, *, permit=False):
        e = self._rows.get(key)
        if permit is True and e and e.day<=day and e.lose:
            return e.win+e.lose
        return ''

    def decide(self, day, cell, menu, veto='', temp='', use=False, *, method='F1'):
        if use is not True:
            return Decision('-')
        if (type(day) is not int or day<0 or type(cell) is not int or cell not in range(4)
                or not set(menu)<=ACTIONS or veto not in ACTIONS|{''} or temp not in ACTIONS|{''}):
            raise ValueError('invalid context')
        if method not in {'ask','last','pool','exact','F0','noRisk','F1','F1noRisk','near','hybrid','decay'}:
            raise ValueError('unknown policy')
        options = sorted(set(menu)-{veto})
        if not options:
            return Decision('-')
        if temp in options:
            return Decision(temp)
        if method == 'ask':
            return Decision('?')
        live = sorted((e for e in self._rows.values()
                       if e.day<=day and (e.until is None or day<e.until)),
                      key=lambda e:(e.day,e.id))
        risk = [e for e in live if not e.lose and e.cell==cell and e.win in options]
        rows = [e for e in live if e.win in options and e.lose in options]
        edges = []
        tops = set(options)
        if method in ('decay','hybrid','near'):
            scores = dict.fromkeys(options,0.)
            for e in rows:
                weight = 2**((e.day-day)/24)
                if method!='decay' and e.cell==cell:
                    weight *= 4
                scores[e.win]+=weight
                scores[e.lose]-=weight
            if method!='hybrid':
                tops = {x for x in options if scores[x]==max(scores.values())}
        if method == 'last':
            tops = {rows[-1].win} if rows else tops
        elif method not in ('decay','near'):
            for a,b in combinations(options,2):
                pair = [e for e in rows if {e.win,e.lose}=={a,b}]
                w = infer(pair,cell,method)
                if w:
                    l = b if w==a else a
                    edges.append((w,l))
                    tops.discard(l)
        if method=='hybrid' and len(tops)>1:
            tops = {x for x in tops if scores[x]==max(scores[y] for y in tops)}
        winner = next(iter(tops)) if len(tops)==1 else '?'
        if method not in ('noRisk','F1noRisk') and any(e.win==winner for e in risk):
            winner='?'
        return Decision(winner,tuple(e.id for e in rows+risk),tuple(edges))
