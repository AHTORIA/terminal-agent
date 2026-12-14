"""Registered trajectory adapter for smp and forest."""
from runtime import assigned


def factory():
    return assigned("smp", "forest")
