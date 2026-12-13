"""Post-release intervention only. Gold instructions enter the graph here and nowhere in evaluation."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent),str(ROOT/"benchmarks/standing")]
from candidate import Profile, settings
from core import memory
from _sealed import stories
import api


def translate(story, entry):
    _, text, _, authored = entry
    result = []
    for kind, slot, value, until in authored:
        scope = {"correct":"base", "once":"turn", "lease":"timed", "cancel":"undo"}.get(kind, kind)
        end = datetime.fromisoformat(story.stamp(until)) if until is not None else None
        result.append(settings.Change(slot, value or "", scope, text, end, kind in ("correct","cancel","undo","clear"),
                                      target={"cancel":"timed","undo":"base"}.get(kind, "")))
    return result


def run(mode, output):
    cases = list(stories())
    waiting = iter(cases)
    raw = []
    class WithReference(Profile):
        def __init__(self):
            super().__init__()
            self.story = next(waiting)
            self.n = 0

        def step(self, **kw):
            current = self.story.events[self.n]
            if current[1] != kw["text"]:
                raise ValueError("Trace mismatch")
            override = mode != "first" or self.n == 0
            self.n += 1
            if override:
                with patch.object(settings, "changes", return_value=translate(self.story,current)):
                    if mode == "storage":
                        # Diagnostic: keep the transactional settings updater alone. No legacy facts.
                        with patch.object(memory, "_extract", return_value=([],[],[])), patch.object(
                                settings, "admit", return_value=[]):
                            result = super().step(**kw)
                    else:
                        result = super().step(**kw)
            else:
                result = super().step(**kw)
            raw.append([self.story.key, self.n, result])
            return result
    score = api._score([s.render() for s in cases], WithReference, details=False)
    print(mode,score["strict"],score["turns"],score["joint"])
    with output.open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(dict(status="oracle_diagnostic", mode=mode,score=score,raw=raw),ensure_ascii=False),file=stream)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--mode",choices=("first","every","storage"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    run(a.mode, a.out)
