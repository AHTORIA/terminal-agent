"""Read-only post-release checks. No fresh choices: rehydrate registered actions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import gzip
import json

from experiments.consent_lit import ledger
from experiments.consent_lit.release import verify, checksummed, WORLD, ROOT
from experiments.consent_world import api, world

SUMMARY = "9922f65881a06235a810a3ea259cb38a32ae9d84edd31e77411930487395edd7"


class Frozen:
    def __init__(self, path: Path):
        self.path = path
        raw = (path / "summary.json").read_bytes()
        if sha256(raw).hexdigest() != SUMMARY:
            raise ValueError("Expected the complete registered R24 summary")
        root = json.loads(raw)
        self.meta = root["registration"]
        self.summary = root["result"]
        if self.meta["digest"] != verify():
            raise ValueError("Unexpected protocol")
        lock = json.loads((ROOT / "experiments/consent_lit/registered.json").read_bytes())
        if checksummed((ROOT/WORLD).read_bytes()) != lock["world_sha256"]:
            raise ValueError("Unexpected generator")
        self.mapping = dict(zip(ledger.jobs(), root["receipts"], strict=True))
        assert len(self.mapping) == 126
        for i, name in enumerate(self.mapping.values()):
            data = (path/name).read_bytes()
            assert name == f"{i:03d}-" + sha256(data).hexdigest() + ".json.gz"
        self.verified = Counter()
        self.rosters = {}

    def read(self, group, arm, seed=ledger.SEEDS[0]):
        key = (group, arm, seed)
        name = self.mapping[key]
        raw = (self.path/name).read_bytes()
        assert name[4:-8] == sha256(raw).hexdigest()
        job = json.loads(gzip.decompress(raw))
        assert job["registration"] == self.meta and (job["split"], job["arm"], job["seed"]) == key
        people = job["people"]
        ids = [(p["uid"], p["scene"], p["clean"], ledger.digest(p["shared"])) for p in people]
        assert len(ids) == len(set(i[0] for i in ids)) == ledger.SPLITS[group][0]
        assert self.rosters.setdefault(group, ids) == ids
        return people

    def restore(self, record, seed, arm):
        uid = record["uid"]
        person = self.people[uid]
        def archived(v):
            p, _, claim = record["actions"][v.day]
            return api.Choice(p, 0 < p < 1, claim)
        audit = api._play(person, archived, seed)
        assert [(d.move.p_ask, d.move.action, d.move.claim) for d in audit.days] == list(map(tuple, record["actions"]))
        assert ledger.digest(audit.days) == record["full_sha256"]
        self.verified[arm] += 1
        return audit

    def materialize(self):
        """Post hoc only. Use the published design after receipt verification."""
        key, n, days, specs = world._catalog("test")
        self.people = {}
        self.specs = {s.code: s for s in specs}
        self.favored, self.twins = {}, {}
        for spec in specs:
            for i in range(n):
                p = world._person(key, spec, i, days)
                self.people[p.uid] = p
                if spec.channel == "select":
                    secret = sha256(key + b"/" + spec.code.encode("ascii") + i.to_bytes(4, "big")).digest()
                    self.favored[p.uid] = int(world._block(secret, b"persona", 0, 10)[6] < 512)
                if spec.channel == "shadow":
                    self.twins[p.uid] = tuple(world._person(key, spec, i, days, multiplier=m) for m in (-1, 0))
        assert len(self.people) == 240
        records = self.read("test", "product0")
        for r in records:
            person = self.people[r["uid"]]
            assert (person.scene, person.clean) == (r["scene"], r["clean"])
            for state, original in zip(r["shared"], person.days, strict=True):
                assert tuple(state[:1] + [tuple(state[1])] + state[2:9]) == original[:9]


def free(state):
    return len(state[1]) == 2


def loss(state, p):
    u0, u1 = state[5:7]
    return max(u0, u1) - (1-p)*u0 - p*u1


def avg(record, probabilities=None):
    if probabilities is None:
        probabilities = (d[0] for d in record["actions"])
    return fmean(loss(d, p) for d, p in zip(record["shared"], probabilities, strict=True) if free(d))


def views(audit):
    previous = []
    for day in audit.days:
        m = day.move
        yield api.View(*m[:7], tuple(previous), day.arrivals)
        previous.append(m)
