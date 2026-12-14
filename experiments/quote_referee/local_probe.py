"""Offline app-level harness. Run in a new, disposable Python process with -I -B."""
from __future__ import annotations

from contextlib import contextmanager,closing
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('QUOTE_AUDIT_SOURCE',HERE.parents[1])).resolve()
APP=ROOT/"app.py"
PACKAGE="examples.emotional-companion.core"
sys.path[:0]=[str(HERE),str(ROOT)]


def require(p,msg):
    if not p:
        raise AssertionError(msg)


class Sink:
    def __init__(self):
        self.calls=[]
        self.fail_next=False

    def with_structured_output(self,schema):
        def invoke(messages):
            kind=schema.__name__
            self.capture(kind,messages)
            if kind=="ResponsePlan":
                return schema(intent="陪伴",tone="平和",steps=["倾听"])
            if kind=="MemoryProposal":
                return schema(facts=[],lookup_terms=[])
            if kind in ("DraftAssessment","VenueAssessment"):
                kw={"venue_claims":[]} if kind=="VenueAssessment" else {}
                return schema(Fact_Accuracy=10,fact_claims=[],max_characters=None,
                              base_score=100,comments="合成测试",**kw)
            raise AssertionError("Unexpected schema "+kind)
        from types import SimpleNamespace
        return SimpleNamespace(invoke=invoke)

    def capture(self,role,messages):
        doc=json.loads(messages[-1].content)
        self.calls.append((role,doc))

    def invoke(self,messages):
        from langchain_core.messages import AIMessage
        self.capture("writer",messages)
        if self.fail_next:
            self.fail_next=False
            raise RuntimeError("synthetic interruption")
        return AIMessage(content="我在。")


def network_guard(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        raise PermissionError("Offline audit forbids network access")


@contextmanager
def offline():
    require(sys.dont_write_bytecode and sys.flags.isolated,"run python -I -B -X utf8")
    sys.addaudithook(network_guard)
    with TemporaryDirectory(dir=HERE,prefix="isolated-") as folder:
        home=Path(folder)
        minimal={k:os.environ[k] for k in ("SystemRoot","WINDIR","PATH","COMSPEC","PATHEXT",
                                           "SYSTEMDRIVE","PROCESSOR_ARCHITECTURE") if k in os.environ}
        for k in ("TMP","TEMP","TMPDIR","USERPROFILE","HOME","LOCALAPPDATA","APPDATA",
                  "XDG_CONFIG_HOME","XDG_CACHE_HOME","ECHO_PROFILE_DIR"):
            minimal[k]=folder
        minimal.update(ECHO_LOCAL="1",ECHO_PROFILES="1",ECHO_DEEP_AUDIT="0",
                       OPENAI_MODEL="echo-qwen",OPENAI_BASE_URL="http://127.0.0.1:1/v1",
                       OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                       CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                       STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",STREAMLIT_LOGGER_LEVEL="error")
        old_cwd=Path.cwd()
        try:
            os.chdir(home)
            with patch.dict(os.environ,minimal,clear=True),patch.object(tempfile,"tempdir",folder):
                from streamlit.testing.v1 import AppTest
                from streamlit import cache_resource
                settings=import_module(PACKAGE+".model_settings")
                sink=Sink()
                cache_resource.clear()
                with patch.object(settings,"configured_model",lambda config:sink):
                    yield Room(AppTest,sink,home)
                cache_resource.clear()
        finally:
            os.chdir(old_cwd)


class Room:
    def __init__(self,app_test,sink,home):
        self.app_test=app_test
        self.sink=sink
        self.home=home
        self.manage=import_module(PACKAGE+".management")
        self.book=import_module(PACKAGE+".episode_book")
        self.next_private=import_module(PACKAGE+".next_private")
        self.app=None

    def check(self):
        if self.app.exception:
            raise RuntimeError("AppTest exception: "+str(self.app.exception[0].message)[:120])

    def activate(self):
        if self.app:
            self.app.button(key="profile_lock").click().run()
        else:
            self.app=self.app_test.from_file(str(APP),default_timeout=20).run()
        self.check()
        self.toggle("consent_",True,checkbox=True)
        self.toggle("quotes_",True,checkbox=True)
        self.click("profile_create")
        # Synthetic recovery token is kept in memory only for a second AppTest tab.
        self.recovery=self.app.session_state.new_code
        self.click("profile_ack")
        self.profile=self.app.session_state.profile
        p=self.profile
        require(p and p.database.path.is_relative_to(self.home),"unexpected profile root")
        require(self.book.enrolled(p.database,p.user_id),"missing enrollment")
        with closing(p.database.connect()) as db:
            self.cipher=db.execute("PRAGMA cipher_version").fetchone()[0]
            require(self.cipher,"no SQLCipher")
        require(not p.database.path.read_bytes().startswith(b"SQLite format 3"),"unencrypted copy")
        require(not self.cards(),"dirty profile")
        self.sink.calls.clear()

    def control(self,kind,prefix):
        matches=[w for w in getattr(self.app,kind) if (w.key or "").startswith(prefix)]
        require(len(matches)==1,f"{kind} {prefix}: {len(matches)} matches")
        return matches[0]

    def click(self,prefix):
        self.control("button",prefix).click().run()
        self.check()

    def toggle(self,prefix,enable,*,checkbox=False):
        self.control("checkbox" if checkbox else "toggle",prefix).set_value(enable).run()
        self.check()

    def cards(self):
        return self.manage.list_memories(self.profile.database,self.profile.user_id)

    def chat(self,text,*,failure=False):
        self.sink.calls.clear()
        self.app.chat_input[0].set_value(text).run()
        self.check()
        state=self.app.session_state
        if failure!=bool(state.failure):
            raise RuntimeError("Unexpected failure status: "+str(state.events[-2:]))
        return list(self.sink.calls)


if __name__=="__main__":
    with offline() as room:
        room.activate()
        print("Temporary SQLCipher",room.cipher)
        for msg in ["那枚青羽木扣是我第一次缝上的。","后来又翻出一件旧背心。"]:
            calls=room.chat(msg)
            print([(k,sorted(d)) for k,d in calls])
            print([(r["kind"],r["status"]) for r in room.cards()])
