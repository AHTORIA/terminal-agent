"""Registered trajectory adapter for smp and default."""
from runtime import assigned


def factory():
    return assigned("smp", "default")
