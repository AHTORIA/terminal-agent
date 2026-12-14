"""Synthetic transport only. No settings, accounts, network or model."""
import os
from time import sleep


class Fiction:
    def __init__(self):
        self.count=0

    def step(self, *, text, now, new_session):
        self.count+=1
        if self.count==1 and not new_session:
            raise ValueError("first turn")
        if os.getenv("R34_FIXTURE")=="crash" and self.count==2:
            raise ValueError("synthetic stop")
        if os.getenv("R34_FIXTURE")=="wait":
            sleep(90)
        if os.getenv("R34_FIXTURE")=="blank":
            return "   "
        return "我在听。"


def factory():
    return Fiction()
