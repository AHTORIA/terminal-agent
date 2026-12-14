"""Registered trajectory adapter for q4 and full."""
from runtime import assigned


def factory():
    return assigned("q4", "full")
