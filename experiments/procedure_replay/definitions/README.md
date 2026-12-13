# Public interaction settings

The [original configuration](https://github.com/mempabench/mempabench/blob/45dea874cc5cf9dad4bec5646cd2456eaab5bc3a/configs/setting_definitions.yaml) is by The MemPABench Authors, © 2026, reproduced in part under the accompanying MIT license. Git blob f3fcd2d1d6e3083fb3520888f751d491819612a5. The study's projected JSON keeps the original attribute order and setting order and renames the two display fields to decision and instructions. It selects only the attribute ID, the decision description, the setting name, and the agent-facing pa_instruction. No user persona, evaluation key, judge criteria, or sessions are included. This is a shared interface description. It cannot identify a user's preferred setting.

To check against a local copy of the official file using PyYAML, from the repository root run the following command.

~~~text
python -I -B experiments/procedure_replay/definitions/check.py path/to/setting_definitions.yaml
~~~

The benchmark history and the software have different licenses. See [R14P](../../../research/R14P.md).
