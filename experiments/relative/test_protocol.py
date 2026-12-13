import unittest
from predict import predict
import world
from players import ARMS, bayes
from null import exact


class ProtocolTest(unittest.TestCase):
    def test_prefixes_and_endpoints(self):
        seq = tuple((m,c) for m,c,_ in next(world.users("dev"))[2][:16])
        full, meta = predict(seq)
        self.assertAlmostEqual(sum(meta["lambda"]),1.)
        for i in (1,5,11):
            short, _ = predict(seq[:i]+((((0,0),),()),))
            for k,items in full.items():
                self.assertEqual(short[k],items[:i+1],k)
        ref = bayes(seq,ARMS[0])
        self.assertEqual(full["G"],ref["joint"])

    def test_empty_stream(self):
        s = (((0,0),),())
        result, meta = predict((s,)*6)
        self.assertEqual(result["mix"],[(0,0)]*6)
        self.assertEqual(meta["log_e"],0.)

    def test_null(self):
        self.assertLess(exact(),1e-12)


if __name__ == "__main__":
    unittest.main()
