"""Optional host boundary. Ephemeral, single writer, public IDs opaque and never reused."""
from .echo_f import Ledger, Decision


class Session:
    def __init__(self):
        self._db = Ledger()
        self._removed = set()
        self._denied = False
        self._banned = set()

    def ingest(self, event):
        if event.id not in self._removed:
            self._db.add(event)

    def erase(self, key):
        if type(key) is not int or key < 0:
            raise ValueError('invalid opaque id')
        self._db.erase(key)
        self._removed.add(key)

    def deny(self):
        self._denied = True

    def permit(self):
        self._denied = False

    def ban(self, action):
        if action not in ('L','R','A'):
            raise ValueError('unknown action')
        self._banned.add(action)

    def unban(self, action):
        self._banned.discard(action)

    def history(self, key, day, *, permit=False):
        return '' if self._denied else self._db.history(key,day,permit=permit)

    def decide(self, day, cell, menu, veto='', temp='', use=False):
        if self._denied:
            return Decision('-')
        return self._db.decide(day,cell,set(menu)-self._banned,veto,temp,use)

    def mention(self, key, day, cell, *, requested=False, consent=False, past=False):
        """Opt-in audit surface. Never automatically included in generation.
        'current' means directly supported comparison, not an inferred top action.
        """
        if requested is not True or consent is not True or type(past) is not bool:
            return None
        pair = self.history(key,day,permit=True)
        if not pair:
            return None
        e = self._db._rows[key]
        if past:
            return ('past',key,e.day,e.cell,pair)
        if cell != e.cell or set(pair) & self._banned:
            return None
        rows = [r for r in self._db._rows.values() if r.cell==cell
                and r.day<=day and (r.until is None or day<r.until)
                and r.lose and {r.win,r.lose}==set(pair)]
        if not rows or max(rows,key=lambda r:(r.day,r.id)).id!=key:
            return None
        if self.decide(day,cell,pair,use=True).action!=e.win:
            return None
        return ('current',key,e.day,e.cell,pair)
