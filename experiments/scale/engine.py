"""R07 single-worker load generator. All paths are private scratch directories."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
from shutil import copyfile
import sqlite3
import sys
from time import perf_counter_ns, process_time_ns
from types import ModuleType

from workload import POSTS, PROTOCOL, ProposalStub, marker, sample, turn_id


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def elapsed(start):
    return (perf_counter_ns() - start + 500) // 1000


@dataclass
class Handle:
    mode: str
    slot: str
    database: object
    uid: str
    code: str | None

    @property
    def file(self):
        return self.database.path if self.mode == "vault" else self.database

    def connect(self):
        return self.database.connect() if self.mode == "vault" else sqlite3.connect(self.file)

    def lease(self):
        return self.database.lease() if self.mode == "vault" else nullcontext()


class Engine:
    def __init__(self, mode, source):
        # Import one pinned revision in a fresh interpreter. No Streamlit, provider or app config.
        self.mode = mode
        sys.path.insert(0, str(source))
        # The two older trees use namespace packages. Never let the current
        # checkout finish resolving a partially populated archived package.
        for alias in ("examples", "examples.emotional-companion"):
            require(alias not in sys.modules, "worker reused an application package")
            module = ModuleType(alias)
            module.__path__ = [str(source.joinpath(*alias.split(".")))]
            sys.modules[alias] = module
        core = "examples.emotional-companion.core."
        self.graph = import_module(core + "graph")
        self.memory = import_module(core + "memory")
        self.manage = None if mode == "session" else import_module(core + "management")
        self.profiles = import_module("web_profiles") if mode in ("profile", "vault") else None
        for module in (self.graph, self.memory, self.manage, self.profiles):
            if module:
                require(Path(module.__file__).resolve().is_relative_to(source), "source shadowed")

    def handle(self, root, slot, *, create=False, code=None, migrate=False):
        if self.profiles:
            if create:
                p, code = self.profiles.create_profile(root)
            elif migrate:
                p = self.profiles.restore_profile(root, code, migrate_plaintext=True)
            else:
                p = self.profiles.restore_profile(root, code)
            require(p is not None, "profile open failed")
            return Handle(self.mode, slot, p.database, p.user_id, code)
        file = root / (slot + ".sqlite3")
        if create:
            root.mkdir(parents=True, exist_ok=True)
        else:
            require(file.is_file(), "missing session file")
        return Handle(self.mode, slot, file, slot * 64, None)

    def prepare(self, handle, turn):
        g = self.graph
        plan = g.ResponsePlan(intent="核对记录" if turn.target else "回应近况", tone="自然",
                              steps=["回应用户"], personal_fact_query=bool(turn.target))
        state = g.AgentState(user_id=handle.uid, turn_id=turn_id(turn.i), user_input=turn.text, plan=plan)
        stub = ProposalStub(turn)
        runtime = g.Runtime(context=g.PlannerContext(model=stub, memory_db=handle.database, today=turn.day))
        return state, runtime, stub

    def timed_turn(self, h, t):
        state, runtime, stub = self.prepare(h, t)
        start = perf_counter_ns()
        with h.lease():
            if self.profiles:
                self.manage.get_revision(h.database, h.uid)
            begin_cpu = process_time_ns()
            begin = perf_counter_ns()
            result = self.graph.memory_node(state, runtime)
            cost = elapsed(begin)
            cpu = (process_time_ns() - begin_cpu + 500) // 1000
        total = elapsed(start)
        facts = result["extracted_memories"]
        hits = result["retrieved_memories"]
        require(len(facts) == int(t.kind in POSTS), "unexpected admitted write count")
        require(stub.payload is not None, "missing extraction call")
        other = "b" if h.slot == "a" else "a"
        require(all(marker(other, 1)[:-4] not in f.value for f in [*facts, *hits]), "cross-account marker")
        match = int(bool(hits and hits[0].source_turn_id == t.target)) if t.target else None
        return [h.slot, t.i, t.kind, cost, cpu, total, len(json.loads(stub.payload)["known_keys"]),
                len(stub.payload.encode("utf8")), len(facts), len(hits), match]

    def populate(self, base, scales):
        handles = [self.handle(base / "live", p, create=True) for p in PROTOCOL["profiles"]]
        cycles, totals, checkpoints, first = Counter(), Counter(), {}, []
        rows = []
        for i in range(1, max(scales) + 1):
            # Alternate which file is touched first. Both files always receive the same number of turns.
            for h in handles[::1 if i % 2 else -1]:
                t = sample(h.slot, i)
                obs = self.timed_turn(h, t)
                cycles[t.kind] += 1
                totals.update(node_wall_us=obs[3], node_cpu_us=obs[4], guarded_wall_us=obs[5],
                              extract_input_bytes=obs[7], extracted=obs[8], retrieved=obs[9])
                if t.target:
                    totals[t.kind + "_first_source_match"] += obs[10]
                if i == 1:
                    first.append(obs)
                if any(n - PROTOCOL["hot_turns_per_profile"] < i <= n for n in scales):
                    rows.append(obs)
            if i in scales:
                root = base / str(i)
                root.mkdir()
                for h in handles:
                    require(not any(h.file.parent.glob(h.file.name + "-*")), "uncheckpointed sidecar")
                    copyfile(h.file, root / h.file.name)
                checkpoints[str(i)] = dict(last_day=t.day.isoformat(), rows=rows, types=dict(cycles),
                                           totals=dict(totals))
                rows = []
                print(f"R07 {self.mode} {i} turns per file", file=sys.stderr, flush=True)
        # The driver retains ephemeral credentials in RAM until the serial probe workers finish.
        return dict(first=first, checkpoints=checkpoints), {h.slot: h.code for h in handles}
