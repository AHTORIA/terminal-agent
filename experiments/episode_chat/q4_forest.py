"""Registered trajectory adapter for q4 and forest."""
from runtime import assigned


def factory():
    return assigned("q4", "forest")
