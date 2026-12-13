"""Do not roll back. Keep explicit clears and all other operations."""
from experiments.standing_eval.candidate import factory, settings

settings._undo = lambda db, uid, op, now: ""
