"""Vector artwork for the paper, from the public arithmetic checks.

Run from the repository root with python paper/two-day/figures.py OUT.
Requires Python 3.10+ and ReportLab. No outside assets or input files.
"""
from __future__ import annotations

from pathlib import Path
import argparse
from fractions import Fraction as Q
from math import log2, log10
import sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"experiments"/"two_day"))
from radius import bracket
from phase import data, certificate

BLACK="#142B3B"
TEAL="#006D69"
INDIGO="#35447F"
OCHRE="#A64D12"
MUTED="#485F6B"
SOFT="#DFE7E8"
LIGHT="#F2F6F5"
WHITE="#FFFFFF"
WIDTH=488


def line(c,x,y,z,w,col=SOFT,thick=.6,dash=None):
    c.saveState()
    c.setLineWidth(thick)
    if dash:
        c.setDash(*dash)
    c.setStrokeColor(HexColor(col))
    c.line(x,y,z,w)
    c.restoreState()


def text(c,x,y,value,col=BLACK,size=10,style="Helvetica",align="left"):
    c.setFillColor(HexColor(col))
    c.setFont(style,size)
    {"left":c.drawString,"right":c.drawRightString,"center":c.drawCentredString}[align](x,y,value)


def dot(c,x,y,col,r=2.2):
    c.setFillColor(HexColor(col))
    c.circle(x,y,r,stroke=0,fill=1)


def path(c,pts,col,thick=1.6,dash=()):
    c.saveState()
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(thick)
    c.setLineJoin(1)
    if dash:
        c.setDash(*dash)
    p=c.beginPath()
    p.moveTo(*pts[0])
    for point in pts[1:]:
        p.lineTo(*point)
    c.drawPath(p)
    c.restoreState()


def frame(file,height,title):
    c=Canvas(str(file),pagesize=(WIDTH,height),invariant=1,pageCompression=1)
    c.setTitle(title)
    c.setAuthor("Echo research working paper")
    return c


def mechanism(out):
    c=frame(out/"dispatch.pdf",139,"One hidden report and one newly available report")
    bold="Helvetica-Bold"
    for x,label in ((4,"AT THE DECISION"),(164,"POSSIBLE RELEASE"),(332,"HIDDEN AFTERWARD")):
        text(c,x,126,label,TEAL,8.7,bold)
    line(c,4,119,482,119,MUTED,.7)
    for y in (103,71,39):
        line(c,126,71,145,y,MUTED,1.0)
        line(c,145,y,156,y,MUTED,1.0)
        line(c,151,y+2,156,y,MUTED,1.0)
        line(c,151,y-2,156,y,MUTED,1.0)
        line(c,297,y,322,y,MUTED,1.0)
        line(c,317,y+2,322,y,MUTED,1.0)
        line(c,317,y-2,322,y,MUTED,1.0)
    for y,val,desc,col in ((88,"OLD","must release",OCHRE),(54,"NEW","may wait",INDIGO)):
        c.setFillColor(HexColor(col))
        c.roundRect(4,y-8,37,18,3,fill=1,stroke=0)
        text(c,22.5,y-2,val,WHITE,8,bold,"center")
        text(c,47,y-2,desc,BLACK,10)
    for y,label,prob,next_ in ((103,"Only 1","L","New bit, interval updated"),
                        (71,"Only 0","1 - U","New bit, interval updated"),
                        (39,"One of each","U - L","Empty")):
        text(c,164,y-3.2,label,BLACK,10,bold)
        text(c,277,y-3.2,prob,TEAL,11,"Times-Italic","right")
        text(c,332,y-3.2,next_,BLACK,10)
    line(c,4,23,482,23)
    text(c,4,7,"If there is no old bit, hold the new bit. A double release is possible only for unlike bits.",MUTED,10)
    c.save()


def rates(out):
    c=frame(out/"rates.pdf",214,"Two-day identification by horizon")
    left,right,bot,top=45,374,33,196
    x=lambda t:left+log2(t)/8*(right-left)
    y=lambda v:bot+(log10(v)+5)/5*(top-bot)
    for k,value in enumerate(("1","0.1","0.01","0.001","0.0001","0.00001")):
        level=y(10**(-k))
        text(c,left-7,level-3,value,MUTED,9,align="right")
        line(c,left,level,right,level)
    for t in (1,2,4,8,16,32,64,128,256):
        text(c,x(t),bot-13,str(t),MUTED,9,align="center")
        line(c,x(t),bot,x(t),bot-3,MUTED,.6)
    text(c,left,204,"Radius",BLACK,9.5,"Helvetica-Bold")
    text(c,(left+right)/2,4,"Days of observations",BLACK,10,align="center")
    tt=sorted({round(2**(k/8)) for k in range(65)})
    choices=[(Q(0),"No drift",BLACK,()),(Q(1,1024),"1 / 1,024",INDIGO,(4,2)),
             (Q(1,64),"1 / 64",TEAL,()),(Q(1,8),"1 / 8",OCHRE,(1.6,1.6))]
    text(c,388,204,"Daily drift",MUTED,9)
    for v,name,col,dash in choices:
        pts=[(x(t),y(float(bracket(t,v,48)[0]))) for t in tt]
        path(c,pts,col,1.8,dash)
        for t,(xx,yy) in zip(tt,pts):
            if t&(t-1)==0:
                dot(c,xx,yy,col,1.65)
        text(c,388,pts[-1][1]-3,name,col,10,"Helvetica-Bold")
    line(c,left,bot,right,bot,MUTED,.7)
    c.save()


def phase(out):
    c=frame(out/"phase.pdf",177,"The second-order correction changes with the grid phase")
    left,right,bot,top=41,327,28,151
    x=lambda t:left+(right-left)*t
    y=lambda z:bot+(z-.65)/(1.1-.65)*(top-bot)
    text(c,left,164,"Scaled residual",BLACK,9.5,"Helvetica-Bold")
    for k in (.7,.8,.9,1.,1.1):
        line(c,left,y(k),right,y(k))
        text(c,left-7,y(k)-3,f"{k:.1f}",MUTED,9,align="right")
    for k in (0,.25,.5,.75,1):
        text(c,x(k),bot-12,f"{k:g}",MUTED,9,align="center")
    line(c,left,bot,right,bot,MUTED,.7)
    text(c,(left+right)/2,2,"Fractional position",BLACK,9.5,align="center")
    L,b=data()
    def theory(t):
        return float(2*L*L/3)-4*t*(1-t)/(float(b)**2)
    path(c,[(x(j/160),y(theory(j/160)))for j in range(161)],TEAL,1.7)
    for n in range(48,199,3):
        row=certificate(n,L,b)
        dot(c,x(row["phase"]),y(row["numerical"]),INDIGO,1.7)
    line(c,351,132,369,132,TEAL,2)
    text(c,377,129,"Predicted term",TEAL,9.7,"Helvetica-Bold")
    dot(c,360,109,INDIGO,2)
    text(c,377,106,"Exact bisection",INDIGO,9.7,"Helvetica-Bold")
    text(c,350,79,"51 grids",BLACK,10,"Helvetica-Bold")
    for y0,s in ((64,"n = 48, 51, ..., 198"),(50,"T = 2n"),(36,"Drift = 1 / n cubed")):
        text(c,350,y0,s,MUTED,9.4)
    c.save()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for chart in (mechanism,rates,phase):
        chart(args.out)
