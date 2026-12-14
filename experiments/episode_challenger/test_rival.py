"""Contract and diagnostic replay on the public split only."""
from __future__ import annotations
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnose import pinned, public, report, REPORT
from rival import select
from stress import run


class TestRival(unittest.TestCase):
    def test_frozen_public_replay(self):
        self.assertEqual(report(), json.loads(REPORT.read_bytes()))

    def test_independent_feature_inputs(self):
        pinned()
        api,samples=public()
        for obs,cross in samples:
            n=len(cross)
            dense=[0.]*n
            matrix=[[float(i==j) for j in range(n)] for i in range(n)]
            original=deepcopy((obs,dense,cross,matrix))
            picked=select(obs,dense,cross,matrix)
            self.assertFalse(api.normalize(picked,n)["failed"])
            self.assertEqual((obs,dense,cross,matrix),original)
            self.assertEqual(picked,select(obs,None,cross,None))

    def test_internal_development_checks(self):
        with redirect_stdout(StringIO()):
            results=run(verbose=False)
        self.assertEqual(len(results),27)
        self.assertTrue(all(all(row.values()) for row in results.values()))

    def test_bad_logit_input_is_not_valid_abstention(self):
        _,samples=public()
        obs,cross=samples[0]
        for wrong in (cross[:-1],[float("nan")]+cross[1:]):
            with self.assertRaises(ValueError):
                select(obs,None,wrong,None)


if __name__=="__main__":
    unittest.main()
