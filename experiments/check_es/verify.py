"""Fast check of aggregate-only ES reanalysis and frozen receipts, using the standard library."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity_es import RESULTS, SHAPE, document, lock_check, require, r09

BUNDLE = RESULTS / "check_es"
REVIEW = "3c3a7205b2a8a774b764aec4a580ddb5ce2a6c1307188f4bbb2069f820754893"
STRUCTURE = "a3d048abc2b011d0e9963d62a5d1d822af588a9866db8c0b9e0d55a64be41fc6"


def validate():
    result = document(BUNDLE / "review.json", REVIEW)
    provenance = document(BUNDLE / "structure.json", STRUCTURE)
    require(result["receipts"] == lock_check(), "Changed freeze or test output")
    require(sum(s[1] for s in SHAPE.values()) == provenance["matched_positions_and_types"]
            == provenance["same_actor_questions"] == 1027, "Question inventory")
    require(provenance["other_actor_questions"] == 5 and provenance["other_actor_abstain"] == 1
            and provenance["other_actor_exists_in_any_history"] == 0, "Out-of-scope group")
    for key, (n, questions, _, _) in SHAPE.items():
        row = result[key]
        details = document(r09(key, "-audit"))
        main = document(r09(key))
        coverage = row["coverage"]
        require(coverage["positive"] + coverage["abstention"] == questions
                and coverage["positive"] == coverage["full"] + coverage["partial"] + coverage["no_visible"]
                and coverage["visible_slots"] + sum(coverage["unavailable"].values())
                == coverage["distinct_per_question_summed"], "Reference totals")
        require(row["reconstructed"] == questions == details["exact_hybrid_reconstruction"]
                and row["people"] == n, "People and ranks")
        require(row["retrieval"]["passed"]["transfer"] == details["passed"]
                and not any(main["passes"].values()) and not row["masking"]["passed"], "Decision mismatch")
        for name in ("hybrid", "bge", "ce", "ce_base", "weighted_turn", "ce_hybrid40"):
            observed = row["retrieval"]["rates"][name]
            known = details["methods"][name]["all_positive"]
            require(abs(observed["recall"] - known["recall_at_5"]) < 1e-8
                    and observed["any"] == known["any_hit"]["count"]
                    and observed["complete"] == known["all_hit"]["count"], "Recall mismatch")
        delta = row["retrieval"]["effects"]["hybrid_minus_bge"]
        require(sum(delta["person_wtl"]) == n and sum(delta["row_wtl"]) == coverage["positive"],
                "Comparison denominators")
        for method in ("Qtext", "QTG", "QTGP"):
            known = main["gates"][method]
            observed = row["action"]["gates"][method]
            require(abs(observed["within"] - known["within_auc"]) < 1e-8 and
                    observed["returned_on_abstention"] == known["returned_on_abstention"]["count"]
                    and observed["missed"] == known["empty_on_answerable"]["count"], "Gate mismatch")
    print("Verified 23 sources, 10 development outputs, nine test parents and aggregate checks.")


if __name__ == "__main__":
    validate()
