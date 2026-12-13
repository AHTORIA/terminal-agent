"""Exercise separately imported adapters on three ordinary, handwritten requests only."""
from __future__ import annotations
import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]


def child(name,path):
    sys.path[:0]=[str(path.parent),str(ROOT)]
    spec=importlib.util.spec_from_file_location("tested",path)
    adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    for index in (0,1):
        driver=adapter.factory()
        try:
            history=[]
            for n,user in enumerate(["今天有点困。","以后请叫我小禾。","我来啦。"] if not index else ["我来啦。"]):
                v=driver.step(text=user,now=f"2026-04-05T11:0{n}:00+08:00",new_session=n in (0,2))
                if type(v)!=dict or set(v)!={"active","base","timed","corrected"} or type(v["corrected"])!=bool:
                    raise RuntimeError("unexpected message contract")
                history.append(v)
            if index and any(history[0].values()):
                raise RuntimeError("previous profile carried over")
            if not index and name=="candidate" and history[-1]["active"]!={"name":"小禾"}:
                raise RuntimeError("candidate forgot")
        finally:
            if hasattr(driver,"close"):
                driver.close()
    print("clean",name)


def main():
    if len(sys.argv)==3:
        child(sys.argv[1],Path(sys.argv[2]))
        return
    if not os.environ.get("R32_PRIOR_HOME"):
        raise ValueError("export the pinned baseline first")
    manifest=json.loads((HOME/"registration.json").read_bytes())
    for k,v in manifest["adapters"].items():
        subprocess.run([sys.executable,"-I","-B","-X","utf8",str(Path(__file__).resolve()),
                        k,str(ROOT/"experiments"/(v+".py"))],timeout=120,check=True)


if __name__=="__main__":
    main()
