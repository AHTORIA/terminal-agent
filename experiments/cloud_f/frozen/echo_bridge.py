"""Opt-in, one authenticated invocation. Host owns consent, revocation and locking."""
from dataclasses import dataclass
from .echo_f import Ledger
from .echo_session import Session


@dataclass(frozen=True)
class TurnPolicy:
    user_id: str
    turn_id: str
    ledger: Ledger | Session
    day: int
    cell: int
    use: bool = False
    veto: str = ''
    temp: str = ''

    def choose(self, user_id, turn_id):
        if (user_id,turn_id)!=(self.user_id,self.turn_id):
            raise ValueError('wrong principal or turn')
        # No history IDs, quotations, scores or arbitrary instructions.
        a=self.ledger.decide(self.day,self.cell,'LRA',self.veto,self.temp,self.use).action
        return {'-':'','L':'listen','A':'action','R':'reflect','?':'ask'}[a]
