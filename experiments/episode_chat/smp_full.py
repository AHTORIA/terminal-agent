"""Registered trajectory adapter for smp and full."""
from runtime import assigned


def factory():
    return assigned("smp", "full")
