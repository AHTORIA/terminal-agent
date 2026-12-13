"""Remove backward scope attachment while keeping preposed qualifiers."""
from experiments.standing_eval.candidate import factory
from core import setting_language

setting_language._qualifier = lambda part: False
