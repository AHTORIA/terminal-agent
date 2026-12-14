"""Registered trajectory adapter for smp and short."""
from runtime import assigned


def factory():
    return assigned("smp", "short")
