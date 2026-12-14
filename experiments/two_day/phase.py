"""Finite lattice correction for the long-history R37 radius. Standard library."""
from __future__ import annotations

from fractions import Fraction as Q
from math import ceil
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from radius import bracket, airy_constant


def data():
    lo,hi=airy_constant(92)
    L=(lo+hi)/4
    term=Q(1)
    fp=Q(0)
    for j in range(1,30):
        term *= -4*L**3/((3*j)*(3*j-1))
        fp += 3*j*term/L
    return L,fp


def correction(n,L,fp):
    phase=(L*n)%1
    return 2*L*L/3 - 4*phase*(1-phase)/(fp*fp)


def certificate(n,L,fp):
    v=Q(1,n**3)
    a,b=bracket(2*n,v,80)
    root=n**4*((a+b)/2-2*L/(n*n))
    k=correction(n,L,fp)
    return dict(inverse=n,phase=float((n*L)%1),
                numerical=float(root),predicted=float(k),
                residual_n=float((root-k)*n),
                scaled_bracket_width=float((b-a)*n**4))


def grid():
    L,fp=data()
    rows=[certificate(n,L,fp) for n in (5,8,16,32,64,100,128,255,256,511,512)]
    if not all(abs(r['residual_n'])<.7 and r['scaled_bracket_width']<1.e-12 for r in rows):
        raise ArithmeticError("Unexpected residual on the specified diagnostic grid")
    return dict(L=float(L), derivative=float(fp),rows=rows)


if __name__=="__main__":
    import json
    print(json.dumps(grid(),indent=2,sort_keys=True))
