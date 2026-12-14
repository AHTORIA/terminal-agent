"""R34 independent trajectory adapter."""
from runtime import Application


def factory():
    return Application(arm="default")
