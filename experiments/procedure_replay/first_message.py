"""Verify the first LangMem wire message with a transport that cannot go online."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"procedure"))
from native import ChatOpenAI, fingerprint
import httpx
from langmem import create_prompt_optimizer
import interface as obs


class Captured(BaseException):
    """Bypass any SDK transport recovery without supplying synthetic completions."""


@lru_cache(maxsize=1)
def check_upstream():
    return fingerprint()


def expected(policy,kind,records,*,include_body=False,seed=1729,output=512):
    check_upstream()
    observed = []

    def capture(request):
        assert request.url.host=="127.0.0.1"
        body = json.loads(request.content)
        raw = json.dumps(body["messages"],ensure_ascii=False,separators=(",",":"))
        observed.append(body if include_body else sha256(raw.encode()).hexdigest())
        raise Captured()

    with httpx.Client(transport=httpx.MockTransport(capture),trust_env=False) as client:
        model = ChatOpenAI(model="lab-local",base_url="http://127.0.0.1:1/v1",api_key="no-transport",
                           use_responses_api=False,max_retries=0,http_client=client,
                           timeout=150,temperature=0.,seed=seed,max_tokens=output)
        try:
            create_prompt_optimizer(model,**obs.optimizer_spec(kind)).invoke({
                "trajectories":records,
                "prompt":{"prompt":policy,"update_instructions":obs.INSTRUCTIONS}})
        except Captured:
            if len(observed)==1:
                return observed[0]
    raise ValueError("No first message captured")
