"""Checks of exact arithmetic, physical dispatch, and the T x drift transition."""
from __future__ import annotations

from fractions import Fraction as Q
from itertools import product
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dispatch import Pending, kernel, corners, path_law, public_law
from radius import heights, bracket, attainable, energy_test, airy_sign, airy_constant


class TestRadius(unittest.TestCase):
    def test_energy(self):
        n=0
        for t,v,r in product(range(1,18),(Q(0),Q(1,3),Q(1,32),Q(1,99),Q(1,1024)),
                             (Q(i,64) for i in range(65))):
            self.assertEqual(attainable(t,v,r),energy_test(t,v,r))
            n+=1
        self.assertEqual(n,5525)

    def test_static(self):
        for t in range(1,65):
            r0 = 1/math.cos(math.pi/(2*t+1))-1
            lo,hi=bracket(t,0,52)
            self.assertLess(abs(float(lo)-r0),1.e-14)
            self.assertLessEqual(hi-lo,Q(1,1<<52))

    def test_short_or_fast(self):
        for t in (1,2,5,256):
            self.assertEqual(bracket(t,Q(1,2)),(1,1))
        self.assertEqual(bracket(1,0),(1,1))
        self.assertEqual(bracket(2,Q(1,5))[0]<1,True)
        # At r=1 the first height may be 1/2 and the next strictly smaller than 1.
        self.assertEqual(bracket(2,Q(1,4)),(1,1))

    def test_boundary(self):
        # h=(3/5,2/3) has M1=3/2, h2*M1=1. Equality is allowed only last.
        self.assertTrue(attainable(2,Q(1,15),Q(7,15)))
        self.assertFalse(attainable(2,Q(1,15),Q(7,15)+Q(1,10**12)))
        self.assertFalse(attainable(3,Q(1,15),Q(9,15)))
        self.assertEqual(corners((Q(3,5),Q(2,3))), (5,3))

    def test_airy(self):
        l,h=airy_constant(65)
        self.assertLess(h-l,Q(1,1<<65))
        self.assertGreater(airy_sign(l/2)[0],0)
        self.assertLess(airy_sign(h/2)[1],0)
        self.assertAlmostEqual(float(l),2.502647588607325,13)
        # Numerical stability with horizon large enough for the stationary plateau.
        errors=[]
        for n in (8,16,32,64,128,256):
            a,b=bracket(2*n,Q(1,n**3),49)
            self.assertEqual((a,b),bracket(3*n,Q(1,n**3),49))
            errors.append(abs(float(a*n*n-l)))
        self.assertTrue(all(x>y for x,y in zip(errors,errors[1:])))
        self.assertLess(errors[-1],.006)

    def test_monotone(self):
        for v in (Q(0),Q(1,9),Q(1,64),Q(1,2048)):
            old=Q(1)
            for t in range(1,30):
                lo,hi=bracket(t,v,45)
                self.assertTrue(attainable(t,v,lo))
                self.assertTrue(hi==1 or not attainable(t,v,hi))
                self.assertLessEqual(lo,old)
                old=lo

    def test_guard(self):
        for bad in ((0,0,0),(True,0,0),(2,1.0,0),(3,0,True),(1,0,2),(3,-1,0)):
            with self.assertRaises(ValueError):
                attainable(*bad)


class TestWitness(unittest.TestCase):
    def test_corners(self):
        total=0
        for t in range(1,7):
            lo,_=bracket(t,0,12)
            checked,paths = corners(heights(t,0,lo))
            self.assertGreaterEqual(paths,1)
            total+=checked
        self.assertEqual(total,132)
        for t,v in ((4,Q(1,64)),(5,Q(1,64)),(6,Q(1,64)),(5,Q(1,400))):
            lo,_=bracket(t,v,11)
            corners(heights(t,v,lo))

    def test_interior(self):
        h=heights(6,Q(1,128),Q(1,16))
        self.assertEqual(public_law(h),path_law(h,[Q(1,2)]*len(h)))
        self.assertEqual(corners([Q(1)]),(3,1))

    def test_impossible(self):
        for bad in ([Q(1,3),Q(1,2)], [Q(5,4)], [0.7], [Q(1),Q(1,2)]):
            with self.assertRaises(ValueError):
                public_law(bad)
        with self.assertRaises(ValueError):
            kernel(None,0,Q(1),Q(1))
        with self.assertRaises(ValueError):
            kernel(Pending(1,Q(3,4),Q(1,4),Q(3,4)),0,Q(1,2),Q(3,4))
        with self.assertRaises(ValueError):
            kernel(Pending(1,Q(0),Q(0),Q(0)),1,Q(1,2),Q(1,2))


if __name__=="__main__":
    unittest.main()
