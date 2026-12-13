"""Small arithmetic checks on artificial label sets for the position diagnostic."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from position import agreement, balanced, ABSENT


class PositionTest(unittest.TestCase):
    def test_pairs(self):
        r=agreement(["-","+",ABSENT,ABSENT,"?"],["-","-",ABSENT,"+","?"])
        self.assertEqual((r["n"],r["common"],r["same"]),(5,3,2))
        self.assertEqual(sum(v for _,_,v in r["transitions"]),5)
        with self.assertRaises(ValueError):
            agreement(["+"],[])

    def test_missing(self):
        r=balanced({"+":{"+":1,"?":1,ABSENT:2},"-":{"+":1,"-":1},"?":{"?":12}})
        self.assertAlmostEqual(r,.375)


if __name__=="__main__":
    unittest.main()
