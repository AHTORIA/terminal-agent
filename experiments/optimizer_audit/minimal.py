"""Small no-generation contract test, independent of all replay caches and server binaries."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract
from contract import audit


def check():
    audit.offline()
    audit.check(audit.fingerprint(audit.STAGE) == audit.STAGE_SHA, "Wrong V1 version pin")
    contract.verify(audit.read(audit.STAGE)["run"])
    from langchain_openai import ChatOpenAI
    from langmem import create_prompt_optimizer

    client = ChatOpenAI(model="lab-local", base_url="http://127.0.0.1:1/v1",
                        api_key="offline-contract-only", use_responses_api=False, max_retries=0)
    optimizer = create_prompt_optimizer(client, kind="metaprompt")
    audit.check(contract.branch_spec(optimizer) == ["any"]*4 + ["final"], "Unexpected schedule")
    final = optimizer._get_extractors(client, "")[1]
    audit.check(contract.binding_choice(contract.bindings(final)) == "forced", "Wrong final tool")
    return contract.case_contract(final)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
