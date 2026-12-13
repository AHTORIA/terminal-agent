"""Independently validate R07 artifacts and summarize measured samples. Standard library only."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from workload import POSTS, PROTOCOL, QUERIES, sample

HERE = Path(__file__).resolve().parent
FILES = {"run.py", "probe.py", "engine.py", "protocol.json", "workload.py"}
MODES = tuple(PROTOCOL["sources"])


def check(test, reason):
    if not test:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    raw = path.read_bytes()
    check(not any(word in raw for word in (b"echo1_", b"echo2_", b".sqlite3")), "credential or path")
    return json.loads(raw)


def expected_inputs(n):
    h = sha256()
    for p in PROTOCOL["profiles"]:
        for i in range(1, n + 1):
            t = sample(p, i)
            row = [p, i, t.kind, t.day.isoformat(), t.text, t.proposal, t.target]
            h.update((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
    return h.hexdigest()


def stats(values):
    x = sorted(values)
    if not x:
        return None
    return dict(n=len(x), p50=x[ceil(len(x) / 2) - 1], p95=x[ceil(len(x) * .95) - 1],
                mean=round(sum(x) / len(x), 2), low=x[0], high=x[-1])


def page_size(info):
    # sqlcipher3 may expose the numeric PRAGMA page_size as text.
    value = info["page_size"]
    check(type(value) is int or (isinstance(value, str) and value.isascii() and value.isdigit()),
          "invalid page size")
    size = int(value)
    check(size > 0 and size * info["pages"] == info["db_bytes"], "file length")
    check(0 <= info["free_pages"] <= info["pages"], "free page count")
    return size


def validate_rows(mode, n, block):
    rows = block["rows"]
    expected = {(p, i) for p in PROTOCOL["profiles"]
                for i in range(n - PROTOCOL["hot_turns_per_profile"] + 1, n + 1)}
    check(len(rows) == len(expected) and {(r[0], r[1]) for r in rows} == expected, "hot sample coverage")
    for row in rows:
        check(len(row) == len(PROTOCOL["raw_columns"]), "sample width")
        p, i, kind, us, cpu, guard, keys, payload, extracted, retrieved, first = row
        check(sample(p, i).kind == kind and 0 < us <= guard and cpu >= 0, "type or timing")
        expected_keys = min(i - 1, 4) + (i - 1) // 10
        if mode != "session":
            expected_keys = min(expected_keys, 80)
        check(keys == expected_keys and payload > 0, "extract input")
        check(extracted == int(kind in POSTS) and 0 <= retrieved <= 5, "memory count")
        check((first in (0, 1) if kind in QUERIES else first is None), "first hit")
        check(not first or retrieved > 0, "matched an absent row")
    check(block["last_day"] == sample("a", n).day.isoformat(), "checkpoint date")
    check(Counter(block["types"]) == Counter(PROTOCOL["cycle"] * (n // 5)), "cumulative turn counts")
    total = block["totals"]
    check(total["extracted"] == n and total["node_wall_us"] >= sum(r[3] for r in rows)
          and total["extract_input_bytes"] >= sum(r[7] for r in rows), "cumulative totals")
    check(all(0 <= total[k + "_first_source_match"] <= n // 5 for k in QUERIES), "hit counts")
    return rows


def validate_checks(mode, n, block):
    checks = block["checks"]
    controls = {"distinct_files_and_user_ids"}
    if mode != "session":
        controls |= {"foreign_list_empty", "peer_unchanged_after_clear"}
    if mode in ("profile", "vault"):
        controls.add("rejected_unknown_code")
    if mode == "vault":
        controls |= {"same_blocked_other_allowed", "lease_released", "rejected_swapped_file",
                     "corrupt_file_rejected_unchanged"}
    check(checks["controls"] == dict.fromkeys(controls, True), "missing or failed controls")
    files = checks["files"]
    check(set(files) == set(PROTOCOL["profiles"]), "missing profile")
    for p, rpt in files.items():
        before = rpt["before"]
        rows = before["rows"]
        page_size(before)
        check(rows["memory_turns"] == n and rows["memory_facts"] == n // 10 + 3
              and rows["memory_title_facts"] == n // 10, "database counts")
        check(rpt["visible_marker"] == rpt["sqlite_header"] == (mode != "vault"), "storage marker")
        check(rpt["journal"]["rollback"] and (mode != "vault" or not rpt["journal"]["visible_marker"]),
              "journal safety")
        check(rpt["first_open_and_point_read_us"] > 0, "missing cold open")
        for name in ("verify_us", "replay_us", "manage_list_us", "restore_us"):
            expected = (0 if ((name == "manage_list_us" and mode == "session")
                              or (name == "restore_us" and mode in ("session", "path")))
                        else PROTOCOL["warm_repeats_per_profile"])
            series = rpt["warm"][name]
            check(len(series) == expected and all(value > 0 for value in series), "warm sample count")
        if mode == "session":
            continue
        check(rows["memory_events"] == n // 2 and rows["memory_topics"] > 0, "event counts")
        action = "delete" if p == "a" else "edit"
        if p == "b" and mode == "profile":
            continue
        details = rpt[action]
        check(all(details[k] for k in ("rejected_stale_snapshot", "rejected_stale_replay",
                                      "fresh_recall_ok", "old_token_absent")), "invalidation checks")
        page_size(details["post_change"])
        after = details["post_change"]["rows"]
        check(after["memory_events"] == n // 2 - int(action == "delete")
              and after["memory_turns"] == 0 and after["retired_turns"] == n, "source change")
        if action == "delete":
            page_size(details["post_clear"])
            cleared = details["post_clear"]["rows"]
            check(cleared["retired_turns"] == n + 1 and not any(
                value for table, value in cleared.items() if table not in ("retired_turns", "companion_controls")
            ), "clear checks")
    if mode == "profile":
        check(len(block["migration"]) == 2 and all(
            test["source_bytes"] > 0 and test["ciphertext_bytes"] > 0 and
            all(test[k] for k in ("intact_source", "valid_content", "no_fallback", "explicit_consent"))
            for test in block["migration"]), "migration checks")
    return files


def summarize(mode, n, data):
    rows = validate_rows(mode, n, data)
    files = validate_checks(mode, n, data)
    a, b = files["a"], files["b"]
    fn = {"all": [r[3] for r in rows], "write": [r[3] for r in rows if r[2] in POSTS],
          "query": [r[3] for r in rows if r[2] in QUERIES],
          "chat": [r[3] for r in rows if r[2] == "chat"],
          "guarded": [r[5] for r in rows], "guard_delta": [r[5] - r[3] for r in rows]}
    fn.update({q: [r[3] for r in rows if r[2] == q] for q in QUERIES})
    hot = {k: stats(v) for k, v in fn.items()}
    warm = {k: stats(a["warm"][k] + b["warm"][k]) for k in a["warm"]}
    total = data["totals"]
    hits = {q: total[q + "_first_source_match"] for q in QUERIES}
    candidates = {q: sum(r[9] for r in rows if r[2] == q) for q in QUERIES}
    proxy = [f["vm_ticks"] for f in (a, b)]
    summary = dict(
        days=(sample("a", n).day - sample("a", 1).day).days + 1, hot_us=hot, warm=warm,
        combined_cumulative_turns=2 * n, cumulative_first_matches=hits, queries_per_type=n // 5,
        cumulative_retrieved_items=total["retrieved"], hot_retrieved_by_query=candidates,
        cumulative_mean_cpu_us=round(total["node_cpu_us"] / (2 * n), 2),
        cumulative_mean_wall_us=round(total["node_wall_us"] / (2 * n), 2),
        known_keys=stats(r[6] for r in rows), payload_bytes=stats(r[7] for r in rows),
        db_bytes=[r["before"]["db_bytes"] for r in (a, b)],
        sidecar_bytes=[r["before"]["sidecar_bytes"] + r["before"]["mutex_bytes"] for r in (a, b)],
        first_open_plus_point_us=[r["first_open_and_point_read_us"] for r in (a, b)],
        journal_probe=[r["journal"] for r in (a, b)], rows=a["before"]["rows"],
        vm_ticks_per_100=proxy, sqlite=a["before"]["sqlite"], cipher=a["before"]["cipher"])
    if "delete" in a:
        delete = a["delete"]
        cleared = delete["post_clear"]
        summary["deletion"] = dict(single_us=delete["change_us"], remaining_us=delete["clear_us"],
                                   clear_db_bytes=cleared["db_bytes"],
                                   clear_free_bytes=page_size(cleared) * cleared["free_pages"],
                                   clear_retired_ids=cleared["rows"]["retired_turns"],
                                   visible_marker_after_change=delete["visible_marker_after_change"],
                                   visible_marker_after_clear=delete["visible_marker_after_clear"])
    if "edit" in b:
        summary["edit_us"] = b["edit"]["change_us"]
    if "migration" in data:
        summary["migration"] = data["migration"]
    return summary


def report(root):
    manifest = load(root / "manifest.json")
    check(manifest["protocol"] == PROTOCOL["id"] and not manifest["smoke"]
          and manifest["scales"] == PROTOCOL["scales"], "only complete R07-v1 runs")
    check(manifest["script_sha256"] == {f: digest(HERE / f) for f in FILES}, "runner file hash")
    check(manifest["input_sha256"] == expected_inputs(max(PROTOCOL["scales"])), "input digest")
    check(set(manifest["outputs"]) == {f"raw-{m}.json" for m in MODES}, "condition set")
    tasks = manifest["workers"]
    expected_jobs = []
    for mode in MODES:
        expected_jobs.append(("populate", mode, PROTOCOL["scales"]))
        for n in PROTOCOL["scales"]:
            if mode == "profile":
                expected_jobs.append(("migrate", "vault", n))
            expected_jobs.append(("inspect", mode, n))
    check([(w["task"], w["mode"], w["n"]) for w in tasks] == expected_jobs, "worker schedule")
    peak = max(w["peak_rss"] for w in tasks)
    sampled = max(w["sampled_combined_rss"] for w in tasks)
    check(0 < max(peak, sampled) < PROTOCOL["peak_rss_bytes_limit"], "RSS budget")
    modes = {}
    for mode in MODES:
        path = root / f"raw-{mode}.json"
        check(digest(path) == manifest["outputs"][path.name], "raw data digest")
        raw = load(path)
        checkpoints = raw["checkpoints"]
        check(len(raw["first"]) == 2 and set(checkpoints) == {str(n) for n in PROTOCOL["scales"]},
              "missing checkpoints")
        modes[mode] = {key: summarize(mode, int(key), block) for key, block in checkpoints.items()}
    return dict(manifest_sha256=digest(root / "manifest.json"), protocol=manifest["protocol"],
                wall_us=manifest["wall_us"], worker_peak_rss=peak, sampled_combined_rss=sampled,
                workers=len(tasks), total_turns=len(MODES) * len(PROTOCOL["profiles"]) *
                max(PROTOCOL["scales"]), conditions=modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    summary = report(args.run)
    if args.save:
        with args.save.open("xb") as f:
            f.write((json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    if args.verify:
        check(summary == load(args.verify), "summary changed")
    print("mode N write_us_p50/p95 query_us_p50/p95 chat_us_p50/p95 db_bytes_a")
    for mode, parts in summary["conditions"].items():
        for n, block in parts.items():
            hot = block["hot_us"]
            print(mode, n, *(f"{hot[k]['p50']}/{hot[k]['p95']}" for k in ("write", "query", "chat")),
                  block["db_bytes"][0])
    print("Verified", summary["total_turns"], "turns", summary["workers"], "workers")


if __name__ == "__main__":
    main()
