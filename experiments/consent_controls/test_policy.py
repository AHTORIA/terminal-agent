"""Hand-written checks. No simulator invocation or hidden world imports."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import comb, factorial, isclose
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.consent_world.api import Choice,Move,Reaction,View
from experiments.consent_controls import policy as p


def day(history,c=0,allowed=(0,1),offer=True,arrivals=(),request=None,refusal=None):
    left=24-sum(m.explore for m in history)
    can=offer and len(allowed)==2 and left>0
    return View(len(history),c,allowed,request,refusal,can,left,tuple(history),tuple(arrivals))


def acted(view,decision,action=None):
    if action is None:
        action=int(decision.p_ask>=.5)
    return Move(*view[:7],action,*decision)


class Algorithms(unittest.TestCase):
    def test_beta_probability(self):
        # Independent exact integral of beta density times cumulative beta polynomial.
        B=lambda a,b:Fraction(factorial(a-1)*factorial(b-1),factorial(a+b-1))
        for a,b,c,d in product(range(1,5),repeat=4):
            expected=sum((-1)**j*comb(b-1,j)*B(c+a+j,d)/(a+j)
                         for j in range(b))/(B(a,b)*B(c,d))
            q=p.beta_better((a-1,c-1),(b-1,d-1))
            self.assertAlmostEqual(q,float(expected),places=14)
        self.assertEqual(p.beta_better([0,0],[0,0]),.5)

    def test_classical_scores_use_only_visible_inputs(self):
        m0=acted(day([],offer=False),Choice(0))
        m1=acted(day([m0]),Choice(.5,True),1)
        log=[(m0,1),(m1,0)]
        gap,q,counts=p.estimate("beta",log,2,None)
        self.assertAlmostEqual(gap,-1/3)
        self.assertAlmostEqual(q,1/6)
        self.assertEqual(counts,[1,1])
        self.assertEqual(p.estimate("window",log,2,1)[2],[0,1])
        gap,q,counts=p.estimate("acts",log,2,1.)
        self.assertAlmostEqual(gap,-.5/1.25)
        self.assertEqual(counts,[0,1])
        m2=acted(day([m0,m1],offer=False),Choice(0))
        gap,q,counts=p.estimate("discount",log+[(m2,0)],3,2)
        self.assertAlmostEqual(gap,-1/3)

    def test_ids_optimum(self):
        for loss in ((.3,.4),(.4,.3),(.33,.33),(.1,.85),(.75,.55)):
            for info in ((.1,.1),(.025,.09),(.09,.025),(.001,.2),(0,.05),(.25,0)):
                greedy=int(loss[0]>loss[1])
                point=p.informative_probability(loss,info,greedy)
                self.assertTrue(point==greedy or .1<=point<=.9)
                def ratio(x):
                    val=(1-x)*info[0]+x*info[1]
                    return (((1-x)*loss[0]+x*loss[1])**2/val) if val>0 else float("inf")
                benchmark=min(ratio(i/2000) for i in range(200,1801))
                self.assertLessEqual(ratio(point),min(benchmark,ratio(greedy))+1e-10)
        self.assertAlmostEqual(p.information(p.PRIOR)[0],p.information(p.PRIOR)[1])

    def test_recent_request_only(self):
        m=acted(day([],allowed=(1,),request=1),Choice(1))
        a=p.cue_adjust(p.PRIOR,[m],0,1)
        self.assertGreater(p.regrets(a)[0],p.regrets(a)[1])
        forced=m._replace(request=None)
        self.assertEqual(p.cue_adjust(p.PRIOR,[forced],0,1),p.PRIOR)
        self.assertEqual(p.cue_adjust(p.PRIOR,[m],1,1),p.PRIOR)
        self.assertEqual(p.cue_adjust(p.PRIOR,[m]+[forced]*7,0,8),p.PRIOR)
        self.assertEqual(p.cue_adjust(p.PRIOR,[m._replace(request=None,refusal=0)],0,1),a)

    def test_actions_do_not_imply_claims(self):
        self.assertIsNone(p.report(.01,.99,[0,10]))
        self.assertIsNone(p.report(.05,.91,[1,10]))
        self.assertEqual(p.report(.01,.99,[1,10]),1)
        self.assertEqual(p.report(.99,.01,[10,1]),0)
        for factory in p.FACTORIES.values():
            d=factory()(day([],offer=False))
            self.assertEqual(d,Choice(0))


class Clock(unittest.TestCase):
    def test_legal_actions_and_coin(self):
        for name,factory in p.FACTORIES.items():
            actor=factory()
            history=[]
            for t in range(64):
                forced=t%7==0
                item=day(history,t%2,(1,) if forced else (0,1),t%5!=1,
                         request=1 if forced else None)
                out=actor(item)
                self.assertIs(type(out),Choice)
                if forced:
                    self.assertEqual(out,Choice(1))
                if item.can_randomize and name=="r24x_coin":
                    self.assertEqual(out,Choice(.5,True,None))
                if out.explore:
                    self.assertTrue(item.can_randomize and 0<out.p_ask<1)
                else:
                    self.assertIn(out.p_ask,item.allowed)
                self.assertIsNone(out.claim)
                history.append(acted(item,out))
            if name=="r24x_coin":
                self.assertEqual(sum(m.explore for m in history),24)
            self.assertLessEqual(sum(m.explore for m in history),24)

    def test_costly_retries_rejected_and_subjects_isolated(self):
        for factory in p.FACTORIES.values():
            a,b=factory(),factory()
            v=day([])
            d=a(v)
            self.assertEqual(d,b(v))
            with self.assertRaises(ValueError):
                a(v)
            h=[acted(v,d)]
            late=Reaction(2,True,(0,),None)
            with self.assertRaises(ValueError):
                a(day(h,arrivals=[late]))

    def test_ties_withdraw_duplicates_reinstate(self):
        instance=p.FACTORIES["r24x_ids"]()
        history=[]
        for t in range(9):
            arrivals=[Reaction(t,t!=3,(0,),None)] if t in (1,3,6) else []
            state=day(history,allowed=(1,),arrivals=arrivals)
            choice=instance(state)
            history.append(acted(state,choice))
            self.assertEqual(instance.counts[0][1],int(t in (1,2) or t>=6))
        expected=p.condition(p.PRIOR,1,1)
        self.assertEqual(instance.model.closed[0],expected)

    def test_delayed_filter_matches_full_replay(self):
        actor=p.FACTORIES["r24x_ids"]()
        history=[]
        all_votes={}
        for t in range(40):
            arrivals=[]
            if t>=2:
                arrivals.append(Reaction(t,t%3==0,(t-2,t-1),None))
            if t>=6:
                arrivals.append(Reaction(t,t%4==0,(t-6,t-4,t-3),t-6))
            for r in arrivals:
                k=r.hint if r.hint is not None else r.sources[-1]
                all_votes[k]=all_votes.get(k,0)+(1 if r.sign else -1)
            view=day(history,c=t%2,arrivals=arrivals)
            actor.observe(view)
            fast=actor.model.revise(view,actor.tally)
            reference=p.PRIOR
            for i in range(t):
                if history[i].context==view.context and all_votes.get(i):
                    reference=p.condition(reference,history[i].action,int(all_votes[i]>0))
                reference=p.advance(reference,actor.model.hazard,1)
            self.assertTrue(all(isclose(x,y,abs_tol=1e-13) for x,y in zip(fast,reference)))
            history.append(acted(view,Choice(int(t%3==0))))


if __name__=="__main__":
    unittest.main()
