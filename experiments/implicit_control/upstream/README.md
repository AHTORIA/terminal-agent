# MemRL subset

The upstream algorithm is Copyright (c) 2026 jiaqian. The [MIT license](LICENSE)
applies to the upstream code in this directory. See
[MemTensor/MemRL at c1b322c](https://github.com/MemTensor/MemRL/tree/c1b322ca43de36ddf64c6712f89d0095bfc35ce0)
and the [paper, v2](https://arxiv.org/abs/2601.03192v2).

The [local module](value_driven.py) retains original
[lines 25 through 220, inclusive](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py#L25-L220)
byte for byte on LF checkouts. They contain RLConfig, three helpers,
ValueAwareSelector and QValueUpdater. The introductory comment was replaced.
The MemOS type annotation now uses Any. A module-local Random(0) avoids
drawing from Python's shared generator. Exploration is disabled. The
unused MemoryCurator is omitted. No MemOS application, retrieval service,
training code, external data or credentials are included.

| Artifact | SHA-256 |
|---|---|
| Original value_driven.py, blob `19b865d1f05c712b3f663280c5d770b8575d7784` | `994a27154e78bdfdad07018b795c22c68e26ad30a41c67da7276c75cd85f563b` |
| Original lines 25–220, including final LF | `8988d655a83fd2f378c53d1aa6c074a86a75b5adad20835cb83240db1a6b1d9e` |
| [Original LICENSE](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/LICENSE), blob `e9cfe1f3ea6f1b8614db8c7edea235b7a905e27c` | `edb8d2d30665cbc9cf313a6194d6ff6e36fab43a47324ab59fbb3416df77ef55` |

Run `python -I -B -S experiments/implicit_control/parity.py` at the project
root to verify the local code block, license and numerical fingerprints.
An optional `--official-source PATH` checks the entire original LF file as
data. The script never executes the supplied file.

[reference.json](../reference.json) is the locked fingerprint from the
complete official source with a local in-memory backend. In the isolated
reference process the sole MemOS import was supplied as an annotation type.
The original module's logic, PRNG and timestamps were unchanged.
To recompute with an independently installed official module of that
revision, pass the imported module object as `upstream` in the following
Python code. The function uses only the in-memory mock.

```python
from experiments.implicit_control.parity import _Reference, fingerprint
result = fingerprint(lambda menu: _Reference(upstream, menu))
```

The [R14P comparison report](../../../research/R14_COMPETITOR.md) records
the method changes, evaluation scope and limitations.
