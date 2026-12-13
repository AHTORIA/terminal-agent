"""Only remove cross-turn references. Run in a fresh interpreter."""
from experiments.standing_eval.candidate import factory, settings

settings._previous = lambda state: ""
