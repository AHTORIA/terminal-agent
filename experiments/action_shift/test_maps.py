"""Synthetic invariances for monotone response estimation."""
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features
from maps import channels, paired_truth, ridge, linear, signals, tune, predictions
from event_data import load


class TestResponse(unittest.TestCase):
    def test_holdout_closed(self):
        with self.assertRaises(ValueError):
            load(Path("nonexistent"),"holdout")

    def test_swap(self):
        rng = np.random.default_rng(271)
        for n in (1,2,4,7,49):
            r=rng.normal(size=(n,9))
            e,o=channels(r)
            er,orr=channels(r[:,[0,2,1,4,3,6,5,8,7]])
            np.testing.assert_array_equal(e,er)
            np.testing.assert_array_equal(o,-orr)

    def test_monotone_labels(self):
        a,b=paired_truth([-1,-1,1,1,-1,1],[-1,-1,-1,1,1,1])
        np.testing.assert_array_equal(a,[0,-1,1]*2)
        np.testing.assert_array_equal(b,[1,0,0]*2)
        with self.assertRaises(ValueError):
            paired_truth([1,-1,1,-1,-1,1],[-1,-1,-1,1,1,1])

    def test_exchange_including_fit(self):
        r=np.random.default_rng(272)
        x=r.normal(size=(21,6))
        y=r.choice([-1,1],size=21)
        f=ridge(x,y,np.ones(21),intercept=False)
        np.testing.assert_allclose(linear(-x,f),-linear(x,f))
        self.assertEqual(f,ridge(-x,-y,np.ones(21),intercept=False))

    def test_cannot_learn_to_flip_both_starts(self):
        r=np.random.default_rng(273)
        e=r.normal(size=(8,1,3))
        o=r.normal(size=(8,1,3))
        d=dict(x=np.tile([-1,1],8),even=e.repeat(2,axis=0),odd=o.repeat(2,axis=0),lex=np.zeros(16))
        h=dict(model="all",gate=[1.,[1.]*4],write=[0.,[1.]*4],direct=[0.,[0.]*4+[-1.]+[0.]*4])
        obs=signals(d,h)
        y=(d["x"]<0).astype(int).tolist()
        t=tune(obs,d["x"],y,[True]*2+[False]*14)
        out=predictions(d,obs,t)
        self.assertEqual(out["direct/zero"].tolist(),y)
        for k in ("split","split/zero","split/free"):
            self.assertTrue(np.all(out[k][::2]<=out[k][1::2]))

    def test_prior_missing(self):
        x=np.array([0,0,1])
        obs={"s":np.array([.1,-.1,-10.])}
        t=tune(obs,x,[1,0,1],[False,False,True])
        self.assertEqual(predictions(dict(x=x),obs,t)["s"].tolist(),[1,0,1])


if __name__=="__main__":
    unittest.main()
