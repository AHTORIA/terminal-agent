"""Registered trajectory adapter for q4 and short."""
from runtime import assigned


def factory():
    return assigned("q4", "short")
