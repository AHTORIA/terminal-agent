"""Offline adversarial setting lifecycles through the product graph and entry points."""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout, redirect_stderr
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[2]
RELEASE = "cd51f9c1492e772e68931b5e0e912948c147551b"
BASELINE = "8b4c08cdb99e1958ef8c9b460e17ad962f4839ab31274b065d76c483fd2d96e9"
PRODUCT = "examples/emotional-companion"
ENTRY = ("app.py", "profile_vault.py", "web_music.py", "web_profiles.py", "web_transcript.py")
NOW = datetime.fromisoformat("2026-12-24T12:00:00+08:00")
TOKEN = "紫笺"


def archive(root):
    """Read only product .py files and entry points from the local Git object."""
    body = subprocess.check_output(["git", "archive", "--format=zip", RELEASE, "--",
                                    *ENTRY, PRODUCT+"/main.py", PRODUCT+"/core"], cwd=REPO,
                                   env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_ALLOW_PROTOCOL":"file"})
    with ZipFile(BytesIO(body)) as files:
        for name in files.namelist():
            if name.endswith(".py"):
                files.extract(name, root)


def fingerprint(root):
    paths = [root/f for f in (*ENTRY, PRODUCT+"/main.py")]
    paths.extend(sorted((root/PRODUCT/"core").glob("*.py")))
    digest = sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n",b"\n") + b"\0")
    return digest.hexdigest()


class Session(dict):
    __setattr__ = dict.__setitem__

    def __getattr__(self, key):
        if key not in self:
            raise AttributeError(key)
        return self[key]


class Rerun(BaseException):
    pass


def bootstrap(src):
    global app, cli, graph, management, settings, schema, compiled, AIMessage
    # Neither model startup nor an actual Streamlit server is needed.
    for key in list(os.environ):
        if key.upper().startswith(("LANGCHAIN_", "LANGSMITH_", "OPENAI_", "ECHO_")):
            os.environ.pop(key)
    def offline(event, args):
        if event in {"socket.connect","socket.bind","socket.getaddrinfo","subprocess.Popen","os.system"}:
            raise PermissionError(event)
    sys.addaudithook(offline)
    sys.path[:0] = [str(src/PRODUCT), str(src)]
    fake = ModuleType("streamlit")
    fake.cache_resource = fake.cache_data = lambda **kw: lambda fn: fn
    fake.errors = ModuleType("streamlit.errors")
    fake.errors.StreamlitSecretNotFoundError = KeyError
    def rerun():
        raise Rerun
    fake.rerun = rerun
    sys.modules["streamlit"] = fake
    sys.modules["streamlit.errors"] = fake.errors
    import app
    import main as cli
    from core import graph, management, settings, schema
    from langchain_core.messages import AIMessage
    compiled = graph.build_graph()
    for name in ("publish","bubble","terminal","event"):
        setattr(app, name, lambda *a, **kw: None)


class Probe:
    """Inspect every serialized model payload. Never submit it to a provider."""
    def __init__(self, *, facts=(), lookup=(), hook=None, say="我听到了。"):
        self.calls = []
        self.facts, self.lookup, self.hook, self.say = facts, lookup, hook, say

    def collect(self, stage, messages):
        data = json.loads(messages[-1].content)
        self.calls.append((stage, data))
        if self.hook:
            self.hook(stage)
        return data

    def with_structured_output(self, kind):
        def run(messages):
            name = kind.__name__
            self.collect(name, messages)
            if name == "ResponsePlan":
                return kind(intent="回应当前对话",tone="自然",steps=["接话"],care_scope="open_chat")
            if name == "MemoryProposal":
                return kind(facts=[dict(key=k,value=v) for k,v in self.facts],
                            lookup_terms=list(self.lookup))
            if name == "RecallSelection":
                return kind(index=None,quote="")
            if name == "DraftAssessment":
                return kind(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                            base_score=100, comments="测试")
            if name == "ReferenceAnswer":
                return kind(answer="甲说小桥开放了。", citations=[dict(line=1,quote="小桥开放了")])
            if name == "ReferenceReview":
                return kind(supported=True)
            raise ValueError(name)
        return SimpleNamespace(invoke=run)

    def invoke(self, messages):
        d = self.collect("writer", messages)
        return AIMessage(content=d.get("required_reply") or self.say)

    def hits(self, token=TOKEN):
        return sorted({stage+"."+key for stage,p in self.calls for key,value in p.items()
                       if token in json.dumps(value,ensure_ascii=False)})

    def writer(self):
        return next((p for stage,p in self.calls if stage=="writer"),{})


def ask(path, ident, text, *, user="user", history=(), revision=None, now=NOW, **options):
    """Run the real compiled graph using an independent per-call capture object."""
    observed = management.get_revision(path,user) if revision is None else revision
    model = Probe(**options)
    turn = schema.TurnInput(user_id=user,turn_id=ident,user_input=text,chat_history=list(history))
    ctx = graph.PlannerContext(model,path,now=now,session_revision=observed)
    model.status = "returned"
    try:
        model.answer = compiled.invoke(turn,context=ctx).get("final_response")
    except schema.DataConflict:
        model.status = "conflict"
        model.answer = None
    return model


def records(path,user="user"):
    with closing(sqlite3.connect(path)) as db:
        names = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {table:db.execute(f"SELECT {cols} FROM {table} WHERE user_id=?", (user,)).fetchall()
                for table,cols in [("memory_facts","key,value"),("memory_events","key,value,status"),
                                   ("companion_settings","slot,value,current")]
                if table in names}


def web_reference(text, elapsed):
    """Use answer_turn, the Web transient store and original transcript callbacks."""
    db = app.TransientDatabase(Path("."))
    state = Session(visitor="user", revision="", profile=None, scope_epoch=0, reference_epoch=0,
                    transient=db, history=[])
    app.st.session_state = state
    app.new_chat()
    slot = SimpleNamespace(caption=lambda *a: None)
    clock = [NOW]
    real = app.graph_api.settings.moment
    def moment(today=None, now=None):
        return real(today, now if now is not None or today is not None else clock[0])
    def ask(question, reference=False):
        model = Probe()
        app.web_model = lambda config: model
        app.check_revision()
        try:
            app.answer_turn(question,False,False,reference,{},None,slot,slot,False)
        except Rerun:
            pass
        if state.failure or not model.calls:
            raise AssertionError(("Web request failed",state.failure))
        return model
    with closing(db), patch.object(app.graph_api.settings,"moment",moment):
        first = ask(text)
        clock[0] += elapsed
        app.replace_reference((app.Line("甲","小桥开放了。"),))
        second = ask("请总结这段资料。",True)
        return dict(initial_style=first.writer().get("current_style"), stages=second.hits(),
                    calls=[k for k,_ in second.calls])


def contains(path, token=TOKEN, user="user"):
    """Search logical rows owned by this user, including BLOB receipts."""
    found = []
    with closing(sqlite3.connect(path)) as db:
        tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        for table, in tables:
            name = '"' + table.replace('"','""') + '"'
            if "user_id" not in {r[1] for r in db.execute("PRAGMA table_info("+name+")")}:
                continue
            for row in db.execute("SELECT * FROM "+name+" WHERE user_id=?", (user,)):
                if any(token in val if isinstance(val,str) else
                       token.encode() in val if isinstance(val,bytes) else False for val in row):
                    found.append(table)
                    break
    return sorted(found)


def old_archive(path, key, value):
    with closing(sqlite3.connect(path)) as db,db:
        db.execute("""CREATE TABLE memory_facts(user_id TEXT NOT NULL,key TEXT NOT NULL,
                   value TEXT NOT NULL,source_turn_id TEXT NOT NULL,PRIMARY KEY(user_id,key))""")
        db.execute("INSERT INTO memory_facts VALUES(?,?,?,?)",("user",key,value,"legacy"))


def conflicts(key, legacy=False):
    """A minimal old database and a new write must agree on the effective value."""
    path = Path(f"mirror-{key}-{legacy}.db")
    name = key=="preferred_name"
    value = TOKEN if name else "以后回复简短"
    if legacy:
        old_archive(path,key,value)
    else:
        ask(path,"a","以后叫我紫笺。" if name else "以后回复简短。",facts=[(key,value)])
    opts = dict(lookup=[key] if name else [])
    switch = ask(path,"b","今天叫我小江。" if name else "以后回复详细。",**opts)
    later = ask(path,"c","你好呀。",**opts)
    db_values = records(path)
    after = ask(path,"d","你好呀。",now=NOW+timedelta(days=1),**opts)
    return dict(switch=switch.hits(value), later=later.hits(value),
                style=later.writer().get("current_style"), db=db_values,
                day_after_style=after.writer().get("current_style"), day_after_old=after.hits(value))


def support_clear(how):
    path = Path("support-"+how+".db")
    if how=="legacy":
        old_archive(path,"support_preference_2","以后只听我说")
    elif how!="empty":
        ask(path,"a","以后都给我建议。")
        ask(path,"b","以后只听我说。")
    receipt = None
    if how=="twice":
        ask(path,"c","撤销默认支持设置。")
        receipt = ask(path,"d","撤销默认支持设置。").answer
    if how in {"clear","legacy"}:
        receipt = ask(path,"d","清除所有支持方式设置。").answer
    later = ask(path,"e","我今天很难过。")
    guide = later.writer().get("support_action")
    strategy = next((k for k,v in graph.support.GUIDE.items() if v==guide), None)
    return dict(receipt=receipt, action=strategy, db=records(path))


def cli_case(case):
    """Use the interactive CLI's actual loop, including its pending copy and retry command."""
    db = Path("cli-"+case+".db")
    clock = [NOW.replace(hour=23,minute=59,second=59)]
    real = settings.moment
    def moment(today=None, now=None):
        return real(today, now if now is not None or today is not None else clock[0])
    def disrupt(stage):
        if case=="boundary" and stage=="ResponsePlan":
            model.hook = None
            clock[0] += timedelta(seconds=1)
        if case=="retry_"+stage:
            model.hook = None
            raise TimeoutError("synthetic")
    model = Probe(hook=disrupt)
    seen = []
    def turn(text, say="我听着。"):
        model.calls = []
        model.say = say
        yield text
        seen.append(dict(hits=model.hits(),style=model.writer().get("current_style"),
                         calls=[k for k,_ in model.calls]))
    def lines():
        if case.startswith("retry_") or case=="boundary":
            yield from turn("今天叫我紫笺。")
            if case.startswith("retry_"):
                clock[0] += timedelta(seconds=1)
                yield from turn("/retry")
        else:
            yield from turn("以后叫我紫笺。")
            yield from turn("今天上午去散步了。","紫笺，我听着。")
            cmd = {"undo":"撤销默认称呼设置。","switch":"以后叫我小江。",
                   "clear":"/clear confirm","edit":"/edit","forget":"/forget"}[case]
            if case in {"edit","forget"}:
                source = management.list_memories(db,"user")[0]["source_turn_id"]
                cmd += " " + source + (" 小江" if case=="edit" else "")
            yield from turn(cmd)
        yield from turn("下午打算读书。")
        yield "/exit"
    source = lines()
    with (patch("builtins.input",lambda *_: next(source)),
          patch.object(cli,"configured_model",lambda: model),
          patch.object(cli.sys.stdin,"isatty",lambda: True),
          patch.object(settings,"moment",moment),
          redirect_stdout(StringIO()),redirect_stderr(StringIO())):
        code = cli.main(["--user-id","user","--db",str(db)])
    if code or len(seen)<2:
        raise AssertionError("CLI loop did not complete")
    active = seen[-2]
    return dict(control_hits=active["hits"],control_style=active["style"],
                later_hits=seen[-1]["hits"],later_style=seen[-1]["style"],
                later_writer="writer" in seen[-1]["calls"],old_rows=contains(db))


def interleaving(stage):
    """A second connection acts while the first model request is already in flight."""
    path = Path("cancel-"+stage+".db")
    ask(path,"a","以后叫我紫笺。")
    ask(path,"a","以后叫我竹石。",user="other")
    version = management.get_revision(path,"user")
    after_delete = []
    reached = []
    def hook(name):
        if reached:
            after_delete.append(name)
        if name==stage:
            reached.append(name)
            management.forget(path,"user")
    result = ask(path,"pending","今天去散步。",hook=hook)
    again = ask(path,"pending","今天去散步。")
    stale = ask(path,"new","今天去散步。",revision=version,history=[
        schema.ChatMessage(role="user",content="紫笺")])
    other = ask(path,"new","今天去散步。",user="other")
    return dict(fired=bool(reached),after_delete=after_delete,first=result.status,
                replay=again.status,replay_calls=len(again.calls),old_session=stale.status,
                old_session_calls=len(stale.calls),old_rows=contains(path),
                other_style=other.writer().get("current_style"),other_hits=other.hits())


def named_ban(case):
    ban = "以后别再叫我紫笺了。"
    a,b,undo = "以后叫我紫笺。","以后叫我小江。","撤销默认称呼设置。"
    sequence = {"suppressed":[a,b,ban,undo],"same_turn":[a,ban+b,undo],
                "timed":[b,"今天叫我紫笺。",ban],
                "under_timed":[a,"今天叫我小江。",ban],
                "undo_control":[a,b,undo],
                "regrant_control":[a,b,ban,undo,a]}[case]
    path = Path("ban-"+case+".db")
    decisions = [ask(path,str(i),text).status for i,text in enumerate(sequence)]
    current = ask(path,"later","你好呀。")
    db = records(path)
    later = ask(path,"tomorrow","你好呀。",now=NOW+timedelta(days=1))
    return dict(ban_detected=graph.explicit_scope.forbidden(ban,TOKEN,durable=True),
                decisions=decisions,style=current.writer().get("current_style"),
                tomorrow_style=later.writer().get("current_style"),db=db)


SECTIONS = {
    "web":lambda:dict(once=web_reference("这次叫我紫笺。", timedelta(minutes=5)),
                      expired=web_reference("今天叫我紫笺。", timedelta(days=1))),
    "ban":lambda:{k:named_ban(k) for k in ("suppressed","same_turn","timed","under_timed",
                                             "undo_control","regrant_control")},
    "support":lambda:{k:support_clear(k) for k in ("empty","clear","twice","legacy")},
    "mirror":lambda:{k+("-old" if old else ""):conflicts(k,old)
                     for k in ("preferred_name","reply_length") for old in (False,True)},
    "cli":lambda:{k:cli_case(k) for k in ("switch","undo","clear","edit","forget","boundary",
                                          "retry_ResponsePlan","retry_MemoryProposal",
                                          "retry_writer","retry_DraftAssessment")},
    "race":lambda:{k:interleaving(k) for k in ("ResponsePlan","MemoryProposal","writer","DraftAssessment")},
}


def findings(r):
    """Identifiers of observed symptoms. Always keep the raw records alongside them."""
    for case,d in r.get("web",{}).items():
        if d["stages"]:
            yield "web."+case
    expected = dict(suppressed=(None,None),same_turn=(None,None),timed=("小江","小江"),
                    under_timed=("小江",None), undo_control=(TOKEN,TOKEN),regrant_control=(TOKEN,TOKEN))
    for case,d in r.get("ban",{}).items():
        pair = tuple((d[k] or {}).get("address") for k in ("style","tomorrow_style"))
        if pair!=expected[case] or "conflict" in d["decisions"]:
            yield "ban."+case
    for case,d in r.get("support",{}).items():
        if d["action"] != r["support"]["empty"]["action"]:
            yield "support."+case
    for case,d in r.get("mirror",{}).items():
        if d["later"] or d["switch"]:
            yield "mirror."+case
    for case,d in r.get("cli",{}).items():
        if not d["later_writer"] or d["later_hits"] or (case!="boundary" and d["control_hits"]):
            yield "cli."+case
    for stage,d in r.get("race",{}).items():
        if (not d["fired"] or d["after_delete"] or d["old_rows"] or d["other_hits"] or
                d["old_session_calls"] or d["replay_calls"] or d["other_style"]!={"address":"竹石"} or
                any(d[k]!="conflict" for k in ("first","old_session","replay"))):
            yield "race."+stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-tree",action="store_true",help="run a separate check on current product files")
    ap.add_argument("--section",choices=tuple(SECTIONS),help="run one family only")
    opts = ap.parse_args()
    sys.dont_write_bytecode = True
    with TemporaryDirectory() as temp:
        sandbox = Path(temp)
        src = REPO if opts.working_tree else sandbox/"source"
        if not opts.working_tree:
            archive(src)
        digest = fingerprint(src)
        if not opts.working_tree and digest!=BASELINE:
            raise RuntimeError("Unexpected archived product fingerprint")
        before = Path.cwd()
        os.chdir(sandbox)
        try:
            bootstrap(src)
            results = {k:fn() for k,fn in SECTIONS.items() if not opts.section or opts.section==k}
            if fingerprint(src) != digest:
                raise RuntimeError("Source changed while checking")
            print(json.dumps(dict(sha256=digest,results=results,signals=sorted(findings(results))),
                             ensure_ascii=False,indent=2,sort_keys=True))
        finally:
            os.chdir(before)


if __name__ == "__main__":
    main()
