"""Local synthetic development checks. Import only the named application's source."""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256
import sys
import json
import sqlite3

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent / 'examples' / 'emotional-companion'
sys.dont_write_bytecode = True
sys.path.insert(0,str(APP))
from langchain_core.messages import AIMessage
from core import adjacent_edit as a, episode_book as book, management, explicit_scope
from core.graph import PlannerContext, build_graph
from core.schema import TurnInput, ChatMessage, DataConflict

DAY = date(2026,2,15)
SRC = "我画了一只红色风筝。"
EDIT = "说错了，是紫色的。你还记得我画的是什么、什么颜色吗？"
QUERY = "我画的风筝是什么颜色？"
G = build_graph()

class Offline:
    def __init__(self, data=(), terms=(), answer='嗯，我在听。', personal=False):
        self.data, self.terms, self.answer, self.personal = data, terms, answer, personal
        self.calls = []

    def record(self, tag, msg):
        d = json.loads(msg[-1].content)
        self.calls.append((tag,d))
        return d

    def invoke(self, messages):
        self.record("writer",messages)
        return AIMessage(content=self.answer)

    def with_structured_output(self, schema):
        def invoke(msg):
            name = schema.__name__
            data = self.record(name,msg)
            if name=='ResponsePlan':
                return dict(intent='交谈',tone='自然',steps=['回应'],care_scope='skip',personal_fact_query=self.personal)
            if name=='MemoryProposal':
                return dict(facts=[dict(key=k,value=v) for k,v in self.data],lookup_terms=list(self.terms))
            if name=='DraftAssessment':
                return dict(base_score=87, Fact_Accuracy=10,comments='测试给定的基础分',max_characters=None,fact_claims=[])
            if name=='RecallSelection':
                return dict(index=0,quote=data["records"][0]["value"]) if data.get("records") else dict(index=None,quote="")
            raise AssertionError(name)
        return SimpleNamespace(invoke=invoke)


class Chat:
    def __init__(self):
        self.tmp = TemporaryDirectory(dir=HERE)
        self.db = Path(self.tmp.name)/'db.sqlite'
        self.history = []
        self.num = 0
        self.uid = 'sample'
        self.log = []
        self.day = DAY
        self.previous = None

    def close(self):
        self.tmp.cleanup()
    def fetch(self, sql, params=()):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql,params).fetchall()
    def current(self, uid=None):
        return self.fetch("SELECT value,source_turn_id,kind,recorded_on FROM memory_events WHERE user_id=? AND status='current' ORDER BY id", (uid or self.uid,))
    def msg(self, text, *, tid='', uid=None, history=None, day=None, private=False, revision='current', model=None, policy=None):
        self.num+=1
        uid=uid or self.uid
        tid=tid or f"t{self.num}"
        history=[] if private else self.history.copy() if history is None else history
        adjacent = self.previous if uid == self.uid and not private else None
        self.previous = None
        turn=TurnInput(user_id=uid,turn_id=tid,user_input=text,chat_history=history,off_record=private,
                       adjacent_turn_id=adjacent)
        path=self.db
        if private:
            path=Path(self.tmp.name)/'scratch.sqlite'
        if revision=='current':
            revision=management.get_revision(path,uid)
        model=model or Offline()
        self.last_model = model
        context=PlannerContext(model,path,today=day or self.day,session_revision=revision,book=policy)
        events = list(G.stream(turn,context=context,stream_mode="updates"))
        self.last_events=events
        result=events[-1]["critic"]["final_response"]
        if path==self.db and uid==self.uid and revision!=management.get_revision(path,uid):
            self.history.clear()
        if result and not private and not explicit_scope.isolate(text) and uid==self.uid:
            self.history.extend([ChatMessage(role="user",content=text),ChatMessage(role="assistant",content=result)])
            self.previous = tid
        self.log.append({"input":text, "answer":result,"calls":[t for t,_ in model.calls],"current":self.current() if self.db.is_file() else []})
        return result

def fingerprint():
    return {name:sha256((APP/'core'/name).read_bytes()).hexdigest() for name in ("adjacent_edit.py","graph.py","memory.py","settings.py")}

if __name__ == "__main__":
    print(fingerprint())
    c = Chat()
    for q in [SRC,"我画了一只绿色纸鹤。",EDIT,QUERY]:
        c.msg(q,private=('纸鹤' in q))
    print(json.dumps(c.log,ensure_ascii=False,indent=2))
    c.close()
