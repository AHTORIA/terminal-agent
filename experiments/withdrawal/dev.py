"""R13 restricted reader. No top-level split or release argument is exposed."""
from __future__ import annotations

import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PM = HERE.parent / "personamem"
sys.path.insert(0, str(PM))
sys.path.insert(0, str(HERE.parent))
import pm2_data as pm
import ranking

DESIGN = json.loads((HERE / "design.json").read_text(encoding="utf8"))
require = pm.require


def people(root, stage):
    require(stage in ("pilot", "recheck"), "Only internal dev groups are supported")
    ordered = sorted(pm.membership(root), key=lambda u: pm.sha(DESIGN["inner_salt"] + pm.person_id(u)))
    selected = ordered[:20] if stage == "pilot" else ordered[20:]
    require(pm.sha("".join(pm.person_id(c) + "\n" for c in selected)) == DESIGN["inner_digest"][stage],
            "Wrong internal group")
    return selected


def groups(root, stage):
    selected = people(root, stage)
    access = set(selected)
    rows = defaultdict(dict)
    # Only official dev rows enter this filter. The existing adapter verifies the
    # parent CSV and its split manifest. Open no history outside the requested inner group.
    for key, row in pm._rows(root, "dev", False):
        if row["persona_id"] in access:
            rows[row["persona_id"]][key] = row
    manifest = pm._manifest(root)
    for code in selected:
        personal = rows.pop(code)
        links = {row["chat_history_32k_link"] for row in personal.values()}
        require(len(links) == 1, "Inconsistent history")
        raw = pm._history(root, links.pop(), code, manifest)
        require(all(m["role"] in ("user", "assistant", "system") and isinstance(m["content"], str)
                    for m in raw), "Malformed history")
        history = tuple(m["content"] for m in raw if m["role"] == "user")
        require(len(history) >= 12, "Insufficient background")
        public = {}
        for key, row in personal.items():
            q = ast.literal_eval(row["user_query"])
            require(q.get("role") == "user" and q["content"].strip(), "Invalid probe")
            public[key] = q["content"]
        yield history, public, personal
    require(not rows, "Group mismatch")


def scores(file):
    require(pm.file_sha(file) == DESIGN["score_cache"], "Use the frozen dev numerical cache")
    return json.loads(file.read_text(encoding="utf8"))


def orders(history, question, score):
    """Recheck the exact query-side BM25 and RRF, expose only numeric rank permutations."""
    sparse = ranking.bm25(question, list(history))
    if score is None:
        return {"bm25": tuple(sorted(range(len(history)), key=lambda i: (-sparse[i], -i)))}
    require(set(score) == {"bm25", "bge", "rrf"}, "Unknown score field")
    require(all(len(seq) == len(history) and all(math.isfinite(v) for v in seq)
                for seq in score.values()), "Invalid ranking scores")
    require(score["bm25"] == sparse, "Wrong query/history binding")
    require(score["rrf"] == ranking.rrf(score["bm25"], score["bge"], offset=60), "Corrupt fusion")
    return {name: tuple(sorted(range(len(history)), key=lambda i: (-values[i], -i)))
            for name, values in score.items()}
