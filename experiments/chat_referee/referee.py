"""R34 multi-run receipts, blind sharding, dual review and optional adjudication."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "benchmarks" / "longitudinal_chat"
sys.path[:0] = [str(HERE), str(BENCH)]
from review_core import AuditError, check, crosscheck, decisions, disagreements, name

WORLD = "92c20f3458927a7df86c31808ba6579d284957e6eb82aec658f47699f6c3116a"
DEFAULT = {f"{m}_{a}" for m in ("q4", "smp") for a in ("default", "short", "full", "forest")}
SOURCE = {
    "api": "ae89c6d1e12e85a4f219b541c00f7ce5f8493cf65390859554859f562335bc0a",
    "collect": "122e7bc024f187a1cc641b9e7d54b0c0c30de2e38de30f5529544ca03dea2d9d",
    "ratings": "2b0021ef6349db12dfd92945b25e11b55987e7d41942883fe6e2f1cfc92b31ac",
    "world": "16f0605ada36a61a6ef1ea545c7ae87a3cbfd365e38bbbdf44cdc0969076979c",
}
for module, expected in SOURCE.items():
    code = (BENCH / (module+".py")).read_bytes().replace(b"\r\n", b"\n")
    check(sha256(code).hexdigest() == expected, "locked interface changed")

# The pinned modules have no import-time calls to frozen() or to any models.
import api
import collect
import ratings
import world
from world import checksum, digest, read, write

for m in (api, collect, ratings, world):
    check(Path(m.__file__).resolve().parent == BENCH, "unexpected module source")


def hexstring(s, length=64):
    return type(s) is str and re.fullmatch("[a-f0-9]{"+str(length)+"}", s) is not None


def external(path):
    check(not path.resolve().is_relative_to(ROOT), "output must be outside repository")


def parse_runs(entries):
    roots = {}
    for entry in entries:
        label, sep, value = entry.partition("=")
        check(sep and value and label not in roots and re.fullmatch("[a-z][a-z0-9_]*", label),
              "unique label=path required")
        root = Path(value).resolve()
        check(root not in roots.values(), "same run root repeated")
        roots[label] = root
    return roots


def receipt(root, partial=False):
    """Read only run metadata. Never open a journal, stderr, prompt or answer."""
    launch = read(root/"launch.json")
    binding, order = launch["binding"], launch["order"]
    check(binding["world"] == WORLD and hexstring(binding["implementation"]), "unrecognized binding")
    check(type(binding["timeout"]) is int and binding["timeout"] > 0, "invalid timeout")
    check(len(order) == len(set(order)) == 60
          and order == sorted(order, key=lambda k: digest(["r34-run-order-v1", k])), "launch order")
    case_dir = root/"cases"
    present = {p.name for p in case_dir.iterdir()}
    check(present == set(order[:len(present)]), "non-prefix run")
    result = dict(binding=digest(binding), implementation=binding["implementation"], launch=digest(launch),
                  timeout=binding["timeout"], started=len(present), sealed=False)
    seal = root/"complete.json"
    if not seal.exists():
        check(partial, "run not sealed")
        return result
    details = read(seal)
    cases = details["cases"]
    check(set(cases) == present and details["launch"] == result["launch"]
          and details["attempted"] == len(present) == 60, "incomplete case set")
    for row in cases.values():
        check(type(row["complete"]) is bool and row["complete"] == (row["issue"] is None),
              "invalid completion state")
        check(3 <= row["expected"] <= 7 and len(row["step_ns"]) == row["responses"] <= row["expected"]
              and all(type(t) is int and t >= 0 for t in row["step_ns"]), "bad step metadata")
        if row["complete"]:
            check(row["responses"] == row["expected"] and hexstring(row["journal"]) and hexstring(row["stderr"]),
                  "incomplete successful run")
    check(details["successful"] == sum(c["complete"] for c in cases.values())
          and details["responses"] == sum(c["responses"] for c in cases.values()), "bad completion totals")
    result.update(sealed=True, complete_sha256=checksum(seal), record_digest=digest(details),
                  attempted=60, successful=details["successful"], responses=details["responses"],
                  failed=60-details["successful"], step_ns=sum(sum(c["step_ns"]) for c in cases.values()))
    return result


def packet_checks(packet):
    check(set(packet) == {"world", "items"} and packet["world"] == WORLD and packet["items"], "wrong packet")
    tokens = [r["token"] for r in packet["items"]]
    check(tokens == sorted(set(tokens)) and all(hexstring(t, 20) for t in tokens), "packet order or tokens")
    return tokens


def split(packet, out, size):
    packet_checks(packet)
    check(size > 0, "nonpositive shard size")
    out.mkdir(parents=True, exist_ok=False)
    counts = []
    for i in range(0, len(packet["items"]), size):
        part = dict(world=WORLD, items=packet["items"][i:i+size])
        path = out / f"{len(counts)+1:04d}"
        path.mkdir()
        write(path/"packet.json", part)
        write(path/"form.json", ratings.template(part))
        counts.append(len(part["items"]))
    return dict(packet=digest(packet), items=sum(counts), shards=len(counts))


def merge(packet, folder):
    """Reattach contiguous ratings to the full packet. Original chunk files stay intact."""
    tokens = packet_checks(packet)
    files = sorted(folder.iterdir())
    check(files and all(p.is_file() and p.name == f"{i:04d}.json"
                        for i, p in enumerate(files, 1)), "expected contiguous 0001.json etc.")
    header, rows = None, {}
    for i, file in enumerate(files, 1):
        form = read(file)
        n = len(form["judgments"])
        part = dict(world=WORLD, items=packet["items"][len(rows):len(rows)+n])
        try:
            decisions(part, form, digest)
        except AuditError as e:
            raise AuditError(f"shard {i}, {e}") from None
        identity = form["reviewer"], form["disclosure"]
        if header is None:
            header = identity
        check(identity == header, "reviewer or disclosure changed across shards")
        rows.update({r["token"]: r for r in form["judgments"]})
    check(len(rows) == len(tokens) and set(rows) == set(tokens), "missing or repeated shard")
    merged = dict(packet=digest(packet), reviewer=header[0], disclosure=header[1],
                  judgments=[rows[t] for t in tokens])
    decisions(packet, merged, digest)
    return merged


def validate_runs(roots, registry):
    check(DEFAULT <= set(roots), "expected eight standard runs, additional arms allowed")
    if registry is not None:
        check(set(registry) == set(roots), "registered runs do not match")
    receipts = {label: receipt(path) for label, path in roots.items()}
    check(len({row["record_digest"] for row in receipts.values()}) == len(roots), "duplicate sealed evidence")
    check(len({row["timeout"] for row in receipts.values()}) == 1, "unequal timeout")
    for label, root in roots.items():
        if registry is not None:
            b = read(root/"launch.json")["binding"]
            required = {"implementation", "adapter", "timeout"}
            check(required <= set(registry[label]) <= set(b)
                  and all(v == b[k] for k, v in registry[label].items()), "registered binding changed")
    return receipts


def verified_packet(pairs, roots, bundle, receipts):
    """Rebuild the exact blind packet with the custodian's original key."""
    blind = read(bundle/"private.json")
    check(set(blind) == {"keys", "nonce", "runs"} and hexstring(blind["nonce"]), "private key format")
    runs = {k: collect.verified(root, pairs, WORLD) for k, root in roots.items()}
    for k, (details, _) in runs.items():
        check(receipts[k]["record_digest"] == digest(details), "evidence changed during validation")
    packet, key = ratings.package(pairs, runs, WORLD, blind["nonce"])
    check(digest(packet) == digest(read(bundle/"packet.json")) and blind["keys"] == key
          and blind["runs"] == {k: v["record_digest"] for k, v in receipts.items()}, "packet mismatch")
    check(len(packet_checks(packet)) == 30*len(roots), "incomplete packet")
    return packet, key


def audit(pairs, roots, bundle, first_form, second_form, out, registry=None, ruling=None):
    receipts = validate_runs(roots, registry)
    packet, key = verified_packet(pairs, roots, bundle, receipts)
    report = dict(world=WORLD, packet=digest(packet), runs=receipts,
                  registry=digest(registry) if registry is not None else None)
    grades = []
    for label, form in (("first", first_form), ("second", second_form)):
        grade = ratings.grade(packet, key, form)
        public = crosscheck(packet, key, form, grade, digest)
        for run, group in public["summary"].items():
            check(group["failed_runs"] == receipts[run]["failed"], "failed run count")
        report[label] = public
        grades.append(grade)
    raw = ratings.disagreement(*grades)
    report["agreement"], pending = disagreements(*grades, raw, first_form, second_form)
    pending_packet = dict(world=WORLD, items=[r for r in packet["items"] if r["token"] in pending])
    report.update(review_pairs=len(pending), adjudicated=None)
    ruling_grade = None
    if ruling is not None:
        check(pending and name(ruling["reviewer"]) not in {name(g["reviewer"]) for g in grades},
              "empty queue or repeated adjudicator")
        decisions(pending_packet, ruling, digest)
        # Whole disputed pairs may be re-reviewed, never patched field by field.
        # On the remaining pairs the two complete grade records coincide.
        replace = {j["token"]: j for j in ruling["judgments"]}
        combined = dict(packet=digest(packet), reviewer="composite",
                        disclosure="Agreement records from first. All flagged pairs from independent adjudication.",
                        judgments=[replace.get(j["token"], j) for j in first_form["judgments"]])
        ruling_grade = ratings.grade(packet, key, combined)
        adjudicated = crosscheck(packet, key, combined, ruling_grade, digest)
        adjudicated.update(adjudicator_hash=digest(ruling["reviewer"]), ruling_digest=digest(ruling))
        report["adjudicated"] = adjudicated
    check(validate_runs(roots, registry) == receipts, "run metadata changed during audit")
    out.mkdir(parents=True, exist_ok=False)
    private = out/"private"
    private.mkdir()
    for label, data in zip(("first", "second", "differences"), [*grades, raw]):
        write(private/f"{label}.json", data)
    if ruling is not None:
        write(private/"composite-form.json", combined)
        write(private/"adjudicated.json", ruling_grade)
    elif pending:
        review = out/"review"
        review.mkdir()
        write(review/"packet.json", pending_packet)
        write(review/"form.json", ratings.template(pending_packet))
    write(out/"report.json", report)
    return dict(packet=digest(packet), arms=len(roots), report=digest(report), ruling_supplied=ruling is not None)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("receipt", "split", "check", "merge", "audit"):
        branch = sub.add_parser(cmd)
        branch.add_argument("--out", type=Path, required=cmd not in ("receipt", "check"))
        if cmd in ("split", "check", "merge"):
            branch.add_argument("--packet", type=Path, required=True)
        if cmd == "check":
            branch.add_argument("--form", type=Path, required=True)
        if cmd in ("receipt", "audit"):
            branch.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
        if cmd == "receipt":
            branch.add_argument("--partial", action="store_true")
        if cmd == "split":
            branch.add_argument("--size", type=int, default=12)
        if cmd == "merge":
            branch.add_argument("--forms", type=Path, required=True)
        if cmd == "audit":
            for attr in ("first", "second", "bundle"):
                branch.add_argument("--"+attr, type=Path, required=True)
            branch.add_argument("--registry", type=Path, help="Optional predeclared binding map")
            branch.add_argument("--registry-pin", help="LF SHA-256 of registry bytes")
            branch.add_argument("--ruling", type=Path, help="Separate review form for all disputed pairs")
    return p


def main(args):
    if args.out is not None:
        external(args.out)
        check(not args.out.exists(), "output must be new")
    if args.command == "receipt":
        result = {label: receipt(root, args.partial) for label, root in parse_runs(args.run).items()}
        if args.out is not None:
            write(args.out, result)
    elif args.command == "check":
        packet, form = read(args.packet), read(args.form)
        packet_checks(packet)
        judgments = decisions(packet, form, digest)
        result = dict(packet=digest(packet), form=digest(form), items=len(judgments))
        if args.out is not None:
            write(args.out, result)
    elif args.command == "split":
        result = split(read(args.packet), args.out, args.size)
    elif args.command == "merge":
        form = merge(read(args.packet), args.forms)
        write(args.out, form)
        result = dict(packet=form["packet"], form=digest(form), pairs=len(form["judgments"]))
    else:
        check(args.command == "audit", "unknown mode")
        registry = None
        check((args.registry is None) == (args.registry_pin is None), "use both registry arguments")
        if args.registry is not None:
            check(checksum(args.registry) == args.registry_pin, "registry hash mismatch")
            registry = read(args.registry)
        roots = parse_runs(args.run)
        validate_runs(roots, registry)
        result = audit(world.frozen(WORLD), roots, args.bundle, read(args.first), read(args.second), args.out,
                       registry, read(args.ruling) if args.ruling is not None else None)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main(parser().parse_args())
    except AuditError as exc:
        raise SystemExit(f"Rejected: {exc}") from None
    except Exception as exc:
        raise SystemExit(f"Rejected by locked interface or I/O: {type(exc).__name__}") from None
