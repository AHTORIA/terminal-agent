"""Optional metadata-only check of the exact Zenodo ES-MemEval v1.0.0 release.

No output file. Use only with the separate, explicit --inspect-release argument.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

URL = "https://zenodo.org/api/records/18338564/files/slptongji/ES-MemEval-v1.0.0.zip/content"
ARCHIVE = "9138b190e0468fa32a44982f6aeb880d78f8091d1ef1859c645679de819a52f4"
PAYLOAD = "f30698e87fddaeff51270a666c654da604f487a3456ec60d2b6ae08a6fecd420"


def count(cache):
    with urllib.request.urlopen(URL, timeout=25) as stream:
        data = stream.read(797_965)
    if hashlib.sha256(data).hexdigest() != ARCHIVE:
        raise ValueError("Unrecognized archive")
    with zipfile.ZipFile(io.BytesIO(data)) as release:
        item = release.getinfo("slptongji-ES-MemEval-6926242/data/evo_emo.json")
        if item.file_size != 4_482_088:
            raise ValueError("Different size")
        body = release.read(item)
    if hashlib.sha256(body).hexdigest() != PAYLOAD:
        raise ValueError("Unrecognized release")
    def project(obj):
        return {key: obj[key] for key in ("id", "questions", "capability", "dialog_history", "timestamp") if key in obj}

    people = json.loads(body, object_hook=project)
    result = Counter(people=len(people), malformed_conversation_questions=0,
                     mismatch_known_owner=0, numeric_alias=0, other_actor_malformed=0)
    # Recreate hashed positions directly from metadata. Emit only counts, no IDs.
    accepted = {}
    owner_ids = {p["id"] for p in people}
    origins = Counter(record["id"] for actor in people for record in actor["dialog_history"])
    question_ids = Counter(group["id"] for actor in people for group in actor["questions"])
    generated = lambda s: bool(re.fullmatch(r"p\d+_conv_\d+", s))
    result["generated_histories_repeated"] = sum(n-1 for code, n in origins.items() if generated(code))
    result["generated_group_id_repeated"] = sum(n-1 for code, n in question_ids.items() if generated(code))
    result["generated_session_without_group"] = sum(generated(code) and code not in question_ids for code in origins)
    result["generated_repeated_same_person"] = 0
    result["metadata_wrong_day_order"] = 0
    result["generated_tied_dates"] = 0
    for actor in people:
        available = {row["id"] for row in actor["dialog_history"]}
        dates = [x["timestamp"] for x in actor["dialog_history"] if generated(x["id"])]
        result["metadata_wrong_day_order"] += int(dates != sorted(dates))
        result["generated_tied_dates"] += len(dates)-len(set(dates))
        same = Counter(group["id"] for group in actor["questions"] if generated(group["id"]))
        result["generated_repeated_same_person"] += sum(n-1 for n in same.values())
        for outer, group in enumerate(actor["questions"]):
            identity = group["id"]
            if not re.fullmatch(r"p\d+_conv_\d+", identity):
                result["nonmatching_pattern"] += len(group["questions"])
                if re.search(r"conv", identity, flags=re.I):
                    result["malformed_conversation_questions"] += len(group["questions"])
                continue
            linked = identity.startswith(actor["id"] + "_conv_")
            exists = identity in available
            prefix = "same_actor" if linked else "other_actor"
            if not linked:
                owner = identity.split("_conv_")[0]
                result["mismatch_known_owner"] += int(owner in owner_ids)
                result["numeric_alias"] += int(int(owner[1:]) == int(actor["id"][1:]))
                result["other_actor_malformed"] += int(not generated(identity))
            result[prefix + "_groups"] += 1
            result[prefix + "_exists_in_any_history"] += int(identity in origins)
            result[prefix + "_repeated_group"] += int(question_ids[identity] > 1)
            for inner, task in enumerate(group["questions"]):
                if linked:
                    payload = f"emsem/query/v1/{actor['id']}/{outer}/{inner}".encode("utf8")
                    key = hashlib.sha256(payload).hexdigest()[:20]
                    if key in accepted:
                        raise ValueError("Duplicate query position")
                    accepted[key] = task["capability"]
                result[prefix + "_questions"] += 1
                result[prefix + "_linked_session"] += int(exists)
                result[prefix + "_abstain"] += int(task["capability"] == "abstention")
    merged = {}
    for split in ("dev", "holdout"):
        observed = json.loads((cache / split / "annotations.json").read_bytes())
        if merged.keys() & observed.keys():
            raise ValueError("Repeated derived positions")
        for key, row in observed.items():
            merged[key] = row["kind"]
    if accepted != merged:
        raise ValueError("Projected question metadata do not reproduce")
    result["matched_positions_and_types"] = len(accepted)
    result["generated_history_count"] = sum(generated(code) for code in origins)
    return dict(sorted(result.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-release", action="store_true", required=True)
    parser.add_argument("--data", required=True, type=Path, help="Local ESM1 released cache")
    args = parser.parse_args()
    print(json.dumps(count(args.data), sort_keys=True))
