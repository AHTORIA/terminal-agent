"""Synthetic offline checks of the replay bridge and the original optimizer APIs."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay as rp
import interface as obs
from native import Meter
from test_langmem_contract import Contracts, improved
import httpx
from langchain_openai import ChatOpenAI

S = obs.Session(({"role":"user","content":"Talk to me about work."},
                 {"role":"assistant","content":"[action: verbosity=Detailed]\nLong answer."},
                 {"role":"user","content":"Too long for me."}))
P = obs.Probe(1,"dialogue","verbosity",("Terse","Detailed"),"New task")
INPUT = dict(domain="professional",attribute="verbosity",setting="Detailed",stance="reject",
             scope="unspecified",quote="Too long",fact="Talk to me about work.")
GOOD = obs.verify(S,INPUT)


class Bridge(unittest.TestCase):
    def test_view_and_namespace(self):
        s = obs.Session(tuple({"role":r["role"],"content":r["content"]+"\n"+"a"*2048} for r in S.messages))
        v = obs.compact(s)
        self.assertEqual(obs.actions(v),obs.actions(s))
        self.assertEqual(sum(len(x["content"]) for x in v.messages),1850)
        self.assertNotIn("cutoff",obs.reader_input(P,obs.BASE))
        self.assertEqual(obs.compact(S),S)
        self.assertLessEqual(len(obs.retrieval([s]*9,P)),obs.MAX_GUIDE)

    def test_strict_anchoring(self):
        self.assertTrue(GOOD.usable)
        self.assertEqual(obs.target(GOOD),"Terse")
        for update, reason in [
            (dict(scope="temporary"),"temporary"),
            (dict(quote="Long answer."),"unverified"),
            (dict(quote="Talk to me about work."),"unmatched"),
            (dict(setting="Terse"),"unmatched"),
            (dict(attribute="tone_formality"),"invalid_setting"),
            (dict(stance="unclear"),"unclear"),
        ]:
            self.assertEqual(obs.verify(S,{**INPUT,**update}).reason,reason)
        self.assertFalse(obs.verify(S,None).usable)
        self.assertEqual(obs.verify(S,{**INPUT,"quote":"TOO   long","fact":"long for me."}).fact,"")
        self.assertEqual(list(rp.schedule("signal_plain7",[S],[P],[obs.verify(S,None)])),[])
        with self.assertRaises(ValueError):
            obs.verify(S,{**INPUT,"force":True})

    def test_preference_dynamics(self):
        key = ("professional","verbosity")
        self.assertEqual(obs.typed([GOOD],"point")[key],"Terse")
        self.assertNotIn(key,obs.typed([GOOD],"delete"))
        self.assertEqual(obs.typed([GOOD,GOOD],"delete")[key],"Terse")
        neutral = obs.verify(S,None)
        for mode in rp.TYPED:
            self.assertEqual(obs.typed([neutral],mode),{})
            self.assertLessEqual(len(obs.guide(obs.typed([GOOD]*10,mode))),obs.MAX_GUIDE)

    def test_rejecting_one_of_three_does_not_choose_another(self):
        def r(stance):
            return obs.Reading("professional","tone_formality","Formal",stance,
                               "unspecified","eligible","")
        old=[r("request")]*2
        for mode in ("point","delete"):
            self.assertTrue(obs.typed(old,mode))
            earlier=obs.SETTINGS["tone_formality"]
            for pair in [earlier[:2],earlier[:2][::-1]]:
                with patch.dict(obs.SETTINGS,tone_formality=pair+("Formal",)):
                    self.assertFalse(obs.typed(old+[r("reject")]*4,mode))

    def test_no_future(self):
        future = obs.Session((dict(role="user",content="FUTURE"),))
        changed = obs.verify(S,{**INPUT,"stance":"accept"})
        for arm in rp.ARMS:
            states = {0:obs.BASE,1:"TODAY",2:"FUTURE"}
            a = rp.read_guide(arm,P,[S],[GOOD],states)
            b = rp.read_guide(arm,P,[S,future],[GOOD,changed],states)
            self.assertEqual(a,b)
            self.assertNotIn("FUTURE",a)
            plan = list(rp.schedule(arm,[S,future],[P],[GOOD,changed]))
            for end,_,data in plan:
                if end<=1:
                    self.assertNotIn("FUTURE",data)
        sizes = [i for i,_,_ in rp.schedule("gradient7",[S]*20,[P],[GOOD]*20)]
        self.assertEqual(sizes,[1,8,15,20])

    def test_official_string_protocol(self):
        for kind,answers in [
             ("gradient",[("think",{"thought":"fixture"}),("recommend",{"warrants_adjustment":False})]),
             ("metaprompt",[improved()]*5),
             ("metaprompt_one",[improved()]),
             ("metaprompt_two",[improved()]*2),
             ("metaprompt_three",[improved()]*3),
             ("prompt_memory",[dict(logic="fixture",update_prompt=False,new_prompt="")])]:
            # Inherit only the test transport. Use the official installed factory.
            fixture = Contracts("test_gradient_stops_without_replacement")
            fixture.setUp()
            self.addCleanup(fixture.doCleanups)
            fixture.answers = answers
            candidate = rp.optimize(fixture.model,obs.BASE,kind,obs.bundle([S]),512)
            self.assertEqual(len(fixture.answers),0)
            self.assertEqual(rp.accepted(candidate),kind!="prompt_memory")
            prompt = json.dumps(fixture.calls[0]["messages"])
            self.assertIn("Too long for me.",prompt)
            self.assertIn("professional",prompt)
            self.assertIn(obs.BASE,prompt)
            from first_message import expected
            self.assertEqual(expected(obs.BASE,kind,obs.bundle([S])),
                             rp.digest(fixture.calls[0]["messages"]))

    def test_more_space_is_shared_without_truncating_text(self):
        roomy = obs.retrieval([S]*100,P,capacity=6144)
        small = obs.retrieval([S]*100,P,capacity=2400)
        self.assertGreater(len(roomy),len(small))
        self.assertLessEqual(len(roomy),6144)
        self.assertFalse(obs.accepted("a"*2450))
        self.assertTrue(obs.accepted("a"*2450,6144))
        with self.assertRaises(ValueError):
            obs.optimizer_spec("metaprompt_typo")

    def test_resume_uses_recorded_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"item.json"
            def compute(_):
                return "done"
            chat = (None,Meter(),SimpleNamespace(poll=lambda:None))
            self.assertEqual(rp.frozen_call(path,"a",compute,chat,"edit",0)["error"],"exhausted")
            self.assertEqual(rp.frozen_call(path,"a",compute,chat,"edit",0)["error"],"exhausted")
            with self.assertRaises(ValueError):
                rp.frozen_call(path,"b",compute,chat,"edit",0)
            with self.assertRaises(ValueError):
                rp.frozen_call(path,"a",compute,chat,"edit",1)

    def test_prevent_reissuing_unknown_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            chat = (None,Meter(),SimpleNamespace(poll=lambda:None))
            calls=[]
            for suffix in (".writing",".pending",".interrupted"):
                p=Path(tmp)/(suffix[1:]+".json")
                p.with_suffix(suffix).write_text("interrupted")
                with self.assertRaisesRegex(RuntimeError,"Unresolved"):
                    rp.frozen_call(p,"x",lambda model:calls.append(1),chat,"edit",1)
            self.assertFalse(calls)

    def test_real_reader_transport_scripted_responses(self):
        meter = Meter()
        def exchange(request):
            body = json.loads(request.content)
            schema = body["response_format"]["json_schema"]["name"]
            if schema=="GeneralResponse":
                answer = dict(logic="fixture",update_prompt=False,new_prompt="")
            elif schema=="FeedbackRecord":
                answer = INPUT
            elif schema=="ActionChoice":
                answer = dict(domain="professional",choice="Terse")
            else:
                raise AssertionError(schema)
            msg = dict(role="assistant",content=json.dumps(answer))
            return httpx.Response(200,json={"id":"fixture","object":"chat.completion","created":1,
                 "model":"mock","choices":[{"index":0,"message":msg,"finish_reason":"stop"}],
                 "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}})
        client = httpx.Client(transport=httpx.MockTransport(exchange),trust_env=False,
                              event_hooks={"request":[meter.start],"response":[meter.finish]})
        self.addCleanup(client.close)
        model = ChatOpenAI(api_key="local-test-only",base_url="http://127.0.0.1:1/v1",model="lab-local",
                           use_responses_api=False,http_client=client,max_retries=0)
        chat = (model,meter,SimpleNamespace(poll=lambda:None))
        with tempfile.TemporaryDirectory() as path,redirect_stdout(io.StringIO()):
            args = SimpleNamespace(out=Path(path),budget="cap",orders=list(rp.ORDERS),output=512)
            readings, calls = rp.extract(chat,args.out,[S])
            rp.run_arm(args,chat,"facts",[S],[P],readings,calls)
            self.assertEqual(readings,(GOOD,))
            raw = rp.run_arm(args,chat,"prompt_memory7",[S],[P],readings,calls)
            self.assertEqual(raw["editor"]["attempts"],1)
            self.assertEqual(raw["updates"][0]["failure"],"empty")
            self.assertEqual(raw["shared_extraction"]["attempts"],0)
            for order in rp.ORDERS:
                result=raw["outcomes"][order]
                self.assertEqual(result["reader"]["prompt"],2)
                self.assertEqual(result["choices"][0]["choice"],"Terse")
            static=rp.run_arm(args,chat,"none",[S],[P],(),[])
            self.assertEqual(static["outcomes"],raw["outcomes"])
            self.assertEqual(len(list((args.out/"reads").glob("*.json"))),4)
            import score as inspect
            info = dict(archive=rp.mp.HASHES["user_a"],raw=rp.mp.REVISION,
                        visible=rp.digest([obs.render(S)]),probe_sha=rp.digest([rp.asdict(P)]),
                        cap="cap",orders=list(rp.ORDERS))
            rp.write_once(args.out/"config.json",info)
            with patch.object(rp.mp,"load",return_value=((S,),(P,))), patch.object(
                    rp.mp,"score",return_value=dict(mock=True,counts={})):
                with self.assertRaises(FileNotFoundError):
                    inspect.score(args.out,None,"user_a",["none","plain7"])
                rp.mp.score.assert_not_called()
                result = inspect.score(args.out,None,"user_a",["none","prompt_memory7"])
                self.assertEqual(result["distinct_http_for_selected"]["attempts"],3)
                self.assertEqual(result["algorithms"]["prompt_memory7"]["editor_errors"],{"empty":1})
                exported = json.dumps(result)
                selected=inspect.score(args.out,None,"user_a",["facts"])
                self.assertEqual(selected["distinct_http_for_selected"]["attempts"],3)
                signal=args.out/"signals/000.json"
                original=signal.read_bytes()
                signal.write_text(json.dumps({**json.loads(original),"cap":0}))
                with self.assertRaisesRegex(ValueError,"stage or cap"):
                    inspect.score(args.out,None,"user_a",["facts"])
                changed=json.loads(original)
                changed["http"][0]["prompt_digest"]="future"
                signal.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,"Wire prompt"):
                    inspect.score(args.out,None,"user_a",["facts"])
                signal.write_bytes(original)
                self.assertNotIn(INPUT["quote"],exported)
                self.assertNotIn(INPUT["fact"],exported)
                self.assertNotIn(obs.BASE,exported)
                static["updates"]=raw["updates"]
                (args.out/"none/predictions.json").write_text(json.dumps(static))
                with self.assertRaisesRegex(ValueError,"schedule"):
                    inspect.score(args.out,None,"user_a",["none"])
                event=args.out/"prompt_memory7/edits/001.json"
                correct=event.read_bytes()
                event.write_text(json.dumps({**json.loads(correct),"key":"other-history"}))
                with self.assertRaisesRegex(ValueError,"edit inputs"):
                    inspect.score(args.out,None,"user_a",["prompt_memory7"])
                modified=json.loads(correct)
                modified["http"][0]["prompt_digest"]="future"
                event.write_text(json.dumps(modified))
                with self.assertRaisesRegex(ValueError,"initial LangMem"):
                    inspect.score(args.out,None,"user_a",["prompt_memory7"])
                event.write_bytes(correct)
                raw["outcomes"]["forward"]["choices"][0]["guide_sha"]="changed"
                (args.out/"prompt_memory7/predictions.json").write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    inspect.score(args.out,None,"user_a",["prompt_memory7"])


if __name__=="__main__":
    unittest.main()
