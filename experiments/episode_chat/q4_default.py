"""Registered trajectory adapter for q4 and default."""
from runtime import assigned


def factory():
    return assigned("q4", "default")
