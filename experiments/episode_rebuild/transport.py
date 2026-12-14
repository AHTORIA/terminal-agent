"""The R36 transport repair and blind accounting of the original call records."""
from __future__ import annotations

from collections import Counter
import inspect
import re

import proposals as q
from proposals import TIMEOUT, http, json, perf_counter_ns, sha256, successful, wire


class Panel(q.Panel):
    def ask(self, body):
        encoded = wire(body)
        meta = dict(failed=True, request_sha256=sha256(encoded).hexdigest(), reason="", usage={},
                    status=None, content="")
        client = http.client.HTTPConnection("127.0.0.1",self.port,timeout=TIMEOUT)
        start = perf_counter_ns()
        try:
            client.request("POST","/v1/chat/completions",body=encoded,headers={
                "Content-Type":"application/json", "Authorization":"Bearer "+self.key})
            reply = client.getresponse()
            meta["status"] = reply.status
            reply_bytes = reply.read()
            meta["reply_sha256"] = sha256(reply_bytes).hexdigest()
            if reply.status != 200:
                meta["reason"] = "http"
                return meta
            parsed = json.loads(reply_bytes)
            choice = parsed["choices"][0]
            meta["usage"] = {k:parsed["usage"][k] for k in ("prompt_tokens","completion_tokens")}
            meta["reason"] = choice["finish_reason"]
            meta["content"] = choice["message"]["content"]
            meta["failed"] = not successful(meta)
            return meta
        except Exception as ex:
            meta["reason"] = type(ex).__name__
            return meta
        finally:
            client.close()
            meta["ns"] = perf_counter_ns()-start


def check_repair():
    """Literal source delta against the pinned original, including imported globals."""
    old = inspect.getsource(q.Panel.ask)
    for before, after in (("wire = reply.read()", "reply_bytes = reply.read()"),
                          ("sha256(wire)", "sha256(reply_bytes)"),
                          ("json.loads(wire)", "json.loads(reply_bytes)")):
        if old.count(before) != 1:
            raise ValueError("Unexpected original transport")
        old = old.replace(before, after)
    if (old != inspect.getsource(Panel.ask) or Panel.__call__ is not q.Panel.__call__
            or Panel.__init__ is not q.Panel.__init__):
        raise ValueError("The only permitted change is renaming the response buffer")
    for name in ("TIMEOUT", "http", "json", "perf_counter_ns", "sha256", "successful", "wire"):
        if globals()[name] is not getattr(q, name):
            raise ValueError("Different transport dependency")


def audit(records):
    """Additional completeness checks. The original replay validates every decision."""
    counts = Counter(records=0, responses=0, http_errors=0, no_response=0,
                     response_failures=0, invalid_proposals=0, valid_proposals=0,
                     prompt_tokens=0, completion_tokens=0, metered=0)
    statuses = Counter()
    for row in records:
        trace = row["trace"]
        if set(trace) != {"calls", "certificate", "compute_ns"}:
            raise ValueError("Q4 panel error or missing transport evidence")
        calls = trace["calls"]
        q.check_calls(row["obs"], calls)
        for name, meta in zip(q.NAMES, calls, strict=True):
            counts["records"] += 1
            status = meta["status"]
            if status is not None and (type(status) is not int or not 100 <= status <= 599):
                raise ValueError("Invalid HTTP status")
            statuses[str(status) if status is not None else "none"] += 1
            usage = meta["usage"]
            if (type(usage) is dict and type(usage.get("prompt_tokens")) is int
                    and type(usage.get("completion_tokens")) is int
                    and usage["prompt_tokens"] > 0 and usage["completion_tokens"] >= 0):
                counts["metered"] += 1
                counts["prompt_tokens"] += usage["prompt_tokens"]
                counts["completion_tokens"] += usage["completion_tokens"]
            if "reply_sha256" not in meta:
                # Connection, timeout or read errors remain failed attempts.
                if (not meta["failed"] or not meta["reason"] or meta["reason"] in ("http", "stop")
                        or meta["content"] != "" or meta["usage"] != {}):
                    raise ValueError("Missing response bytes without an identified failure")
                counts["no_response"] += 1
                continue
            if status is None or not re.fullmatch("[0-9a-f]{64}", meta["reply_sha256"]):
                raise ValueError("Invalid HTTP receipt")
            counts["responses"] += 1
            if status != 200:
                if meta["reason"] != "http" or not meta["failed"]:
                    raise ValueError("HTTP error was not retained")
                counts["http_errors"] += 1
            elif meta["failed"]:
                counts["response_failures"] += 1
            elif row["predictions"][name]["failed"]:
                counts["invalid_proposals"] += 1
            else:
                counts["valid_proposals"] += 1
    return dict(counts, status=dict(statuses))
