"""R29 checks using exhaustive toy worlds, independent of the original scorers."""
from fractions import Fraction
from itertools import product
import json
import unittest

import audit


class AuditTest(unittest.TestCase):
    def test_all_binary_policies(self):
        legend = {(0, 0): "A", (0, 1): "K", (1, 0): "R", (1, 1): "B"}
        solutions = []
        for xs in product((0, 1), repeat=6):
            code = audit.response(xs)
            self.assertEqual(code, "".join(legend[xs[j], xs[j+3]] for j in range(3)))
            if audit.counts([code])["aligned"]:
                solutions.append(xs)
            if set(code) <= set("KR"):
                self.assertNotEqual(xs, audit.TRUTH)
        self.assertEqual(solutions, [(0, 0, 1, 1, 0, 1)])
        for bad in [(0,)*5, (1,)*7, (False,)*6, (2,)*6]:
            with self.assertRaises(ValueError):
                audit.response(bad)

    def test_all_gate_masks_and_independent_coin_mean(self):
        for gate in map("".join, product("AKB", repeat=3)):
            outputs = [audit.substitute(gate, "".join(w)) for w in product("AB", repeat=3)]
            for out in outputs:
                self.assertEqual([g == "K" for g in gate], [v == "K" for v in out])
            self.assertEqual(outputs.count("KAB") / len(outputs),
                             audit.counts([gate])["both_active"] / 4)
        for gate, writer in [("KKR", "AAA"), ("KKK", "KBA"), ("AAA", "AA")]:
            with self.assertRaises(ValueError):
                audit.substitute(gate, writer)

    def test_exact_cluster_orbits_by_direct_enumeration(self):
        toy = {"x": ["KAB", "KAB", "KBB", "RAA"], "y": ["KBA"], "z": ["KRR", "KAK"]}
        groups = {a: audit.counts(codes) for a, codes in toy.items()}
        flip = str.maketrans("AB", "BA")
        scores = {"joint": [], "macro": [], "writes": []}
        for flags in product((False, True), repeat=len(toy)):
            swapped = [[x.translate(flip) if f else x for x in rows]
                       for f, rows in zip(flags, toy.values(), strict=True)]
            scores["joint"].append(sum(b.count("KAB") for b in swapped))
            scores["macro"].append(sum(Fraction(b.count("KAB"), len(b)) for b in swapped) / len(toy))
            scores["writes"].append(sum((x[1] == "A") + (x[2] == "B") for b in swapped for x in b))
        for k, values in scores.items():
            orbit = audit.orbit(groups, k)
            self.assertEqual(orbit["observed"], float(values[0]))
            self.assertEqual(orbit["size"], len(values))
            self.assertEqual(orbit["at_least"], sum(v >= values[0] for v in values))
            self.assertEqual(orbit["mean"], float(sum(values) / len(values)))

    def test_nonidentifiability(self):
        examples = audit.counterexamples()
        marginals = tuple(map(Fraction, examples["marginals"]))
        for law in examples["two_joint_laws"]:
            p00, p01, p10, p11 = map(Fraction, law)
            self.assertEqual((p10+p11, p01+p11), marginals)
            self.assertEqual(p00+p01+p10+p11, 1)
        self.assertNotEqual(*[q[2] for q in examples["two_joint_laws"]])
        self.assertEqual(examples["immediate"], [0, 0, 1, 1, 0, 1])
        probes = list(zip(examples["future_rewrite"], examples["future_override"], strict=True))
        self.assertEqual([j for j, (a, b) in enumerate(probes) if a != b], [2, 4])

    def test_template_artifact(self):
        self.assertEqual(audit.style_witness(), [
            dict(position="KAB", literal="KAB", position_hits=6),
            dict(position="KBA", literal="KAB", position_hits=2),
        ])

    def test_published_counts_and_direction_replacement(self):
        bundle = json.loads((audit.HERE / "histograms.json").read_bytes())
        computed = audit.compute(bundle)
        self.assertEqual(computed, json.loads((audit.HERE / "audit.json").read_bytes()))
        methods = computed["methods"]
        self.assertEqual(methods["orig_flip"]["both_active"], 0)
        for name, d in methods.items():
            if "@" in name and not name.startswith("oracle@"):
                gate = methods[name.split("@")[0]]
                for field in ("keep", "both_active", "writes"):
                    self.assertEqual(d[field], gate[field])
        for pair in computed["overlaps"]:
            self.assertEqual(sum(pair[k] for k in ("both", "left_only", "right_only", "neither")), 234)
            self.assertEqual(pair["both"] + pair["left_only"], methods[pair["left"]]["aligned"])
            self.assertEqual(pair["both"] + pair["right_only"], methods[pair["right"]]["aligned"])
            self.assertEqual(sum(pair["left_minus_right"].values()), pair["left_only"] - pair["right_only"])


if __name__ == "__main__":
    unittest.main()
