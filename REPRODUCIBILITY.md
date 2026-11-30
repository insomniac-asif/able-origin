# Origin reproducibility capsule

This is **source-only evidence**, pinned to public commit
[`d9b75bc5d7871717b8ced9309fe52fe79afdbd53`](https://github.com/insomniac-asif/able-origin/tree/d9b75bc5d7871717b8ced9309fe52fe79afdbd53).
It describes code and tokenizer files in this checkout. It does not reproduce or
independently verify the README's nine-hour run, loss, throughput, generated
sample, hardware, token counts, or claim of identical fp16/fp32 generation.
No dataset or weights were downloaded; no model was loaded, trained, or queried.

## Offline checks

From the repository root, using Python 3.10 or newer and only the standard library:

```console
python3 -B tokenizer/capsule.py
python3 -B -m unittest discover -s tests -p test_capsule.py
python3 -B tokenizer/capsule.py --require-replay
```

The first command returns 0 for a consistent source capsule. The last command
deliberately returns **2**: training replay is **BLOCKED**. Invalid/missing
metadata, source drift, or an inconsistent tokenizer returns 1. Validation never
imports `model`, `train`, PyTorch, NumPy, or `tokenizers`; it never writes files,
opens datasets/checkpoints, or accesses the network. Artifact presence is checked
without reading contents. A present file remains `UNKNOWN` / `PRESENT_UNVERIFIED`.
These exits describe capsule validation and cannot certify a training run.

Machine-readable lineage is in [tokenizer/capsule.json](tokenizer/capsule.json);
[tokenizer/capsule.py](tokenizer/capsule.py) implements the checks. Source-map
entries preserve origin/destination paths and SHA-256 hashes of the exact Git
blob bytes at the pinned commit (LF endings). The six source files are unchanged.
Cross-platform checkouts must preserve those bytes; newline conversion is drift.
The hashes detect disagreement with this manifest, not independent authorship
or authenticity. A coordinated change to source and manifest needs review.

## Architecture and tokenizer lineage

[model.py](model.py) defines an eight-layer causal decoder with 512-wide states,
eight 64-wide attention heads, 1,408-wide SwiGLU hidden layers, a 512-token context,
and an 8,192-token vocabulary. It uses RMSNorm before each sublayer, RoPE with
base 10,000, bias-free attention/MLP projections, and tied input/output embeddings.
The config's dropout default is 0.0; there is no dropout layer. Parameter shapes
give **29,893,120 unique parameters**, without constructing the model:

```text
8192*512 + 8*(4*512*512 + 3*512*1408 + 2*512) + 512
```

[prepare_data.py](prepare_data.py) uses `ByteLevelBPETokenizer`, trains only on
`data/TinyStories-train.txt`, requests vocabulary 8,192 and minimum frequency 2,
and declares `<|end|>` as its sole special token. The retained
[vocab.json](tokenizer/vocab.json) has unique contiguous IDs 0 through 8,191,
including `<|end|>` at 0. [merges.txt](tokenizer/merges.txt) has the version 0.2
header and 7,935 ordered merges, accounting for the 256 byte symbols plus the
special token. Checks verify each operand is already available, each product's
ID matches merge order, and every vocabulary token has lineage.

The tokenizer-training dataset revision, library version, training environment,
and retraining equivalence are **UNKNOWN**. Preparation skips tokenizer training
when `vocab.json` exists; that shortcut does not validate a matching merges file.
The capsule validates the retained pair's structure and hashes, without claiming
to reproduce tokenizer training or to test native-library encode/decode behavior.

## Data, licenses, and splits

The README identifies TinyStories and links
[Eldan & Li's paper](https://arxiv.org/abs/2305.07759). That reference is a source
claim; this capsule does not inspect the paper or retrieve a dataset. No download
URL, dataset revision, checksum, license terms, or dependency lock is recorded
in the pinned code. Dataset license and permission to redistribute are
**UNKNOWN**. The README's Apache-2.0 badge reports a code license, but the pinned
tree has no `LICENSE` file; verified code, tokenizer, and checkpoint licenses
are also **UNKNOWN**. A code badge does not establish the dataset's license.

| Input | Output | Source-defined treatment |
|---|---|---|
| `data/TinyStories-train.txt` | `data/train.bin` | Train tokenizer here; encode training stories |
| `data/TinyStories-valid.txt` | `data/val.bin` | Encode validation using the same tokenizer |

There is no random split, shuffle, deduplication, or overlap check in preparation.
The files are treated as predefined splits; their actual membership and overlap
are **UNKNOWN**. UTF-8 input is decoded with replacement errors. Lines whose
stripped content equals `<|endoftext|>` end a story. Joined story text is stripped;
empty stories are skipped; each encoded story receives `<|end|>`. A final story
without a delimiter is included. IDs are written as NumPy `uint16` in native byte
order, with no binary header. Corpus hashes, token counts and original endianness
are **UNKNOWN**. Existing binary files are skipped, without lineage validation.

`train.py` samples random contiguous windows with replacement from each binary,
with next-token targets. Windows can cross story boundaries. Validation samples
30 random batches per call; it is not a fixed exhaustive held-out pass.

## Training and checkpoint lineage

[train.py](train.py) constructs `AbleOrigin` with the default config and the
requested sequence length, using random initialization. No external base weights
are referenced by this code; the historical run's actual inputs remain
unverified. Defaults are batch 32, accumulation 2, sequence 512 (32,768 token
positions per optimizer step), learning rate 0.0006, 500 warmup steps, cosine
decay to 10% of that rate, a 200,000-step limit and a nine-hour wall-clock limit.
It uses CUDA bf16 autocast, fused AdamW (betas 0.9/0.95, weight decay 0.1 for
matrix parameters), gradient clipping at 1.0, and enables TF32.

| Referenced artifact | Fields written/reported by source | Verified lineage |
|---|---|---|
| `checkpoints/latest.pt` | `model`, `opt`, `step`, `cfg`, `val_loss`; every 500 steps and at exit | UNKNOWN; absent |
| `checkpoints/best.pt` | `model`, `step`, `cfg`, `val_loss`; on improved periodic validation | UNKNOWN; absent |
| `able-origin-fp16.pt` | README reports fp16 state plus config, step and validation loss at the [v1.0 release](https://github.com/insomniac-asif/able-origin/releases/tag/v1.0) | UNKNOWN; absent; release uninspected |

Raw and encoded corpora are also absent. Their absence is recorded separately
from lineage `UNKNOWN`; filenames and release links are not artifact evidence.
No checkpoint hash, run log, environment, license, RNG state, or dataset binding
is available here. No pickle/checkpoint is deserialized by capsule checks.

The trainer does not seed RNGs, save RNG states/arguments/data hashes/environment,
or enforce deterministic kernels. Evaluation and generation consume RNGs used by
training. Resume reloads model/optimizer and starts at the saved step index, even
though that index was already updated before saving; it does not restore exact
run state. Best-loss tracking and elapsed time also restart. Final validation
does not update `best.pt`. These source limitations mean the README's
"resume-safe" description is not evidence of exact interrupted-run replay.

## Fixed-seed replay contract

**Status: BLOCKED / NOT_IMPLEMENTED in the current trainer.** Seed **1337** is a
prospective contract value, not a recovered historical seed. The following is a
specification for a separately implemented and authorized replay; none of these
steps is executed by the offline capsule or enabled by setting a manifest value.

1. Bind all raw text, encoded split and tokenizer SHA-256 hashes to the source
   commit, dataset revision, verified license evidence, preprocessing settings,
   endianness, full CLI arguments, exact package versions, OS, Python, GPU,
   driver, CUDA/cuDNN and selected attention/optimizer kernels. Fail closed on
   missing artifacts, hash disagreement, unsupported kernels or unknown versions.
2. Before process startup set `PYTHONHASHSEED=1337` and
   `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Before initialization seed Python `random`,
   NumPy, PyTorch CPU and all CUDA generators to 1337. Require deterministic
   algorithms, disable cuDNN benchmarking and TF32, and record the backend flags.
   An unsupported deterministic operation must stop the run.
3. Use a fixed optimizer-step budget and a recorded schedule instead of a
   wall-clock stopping rule. Isolate evaluation/generation RNG streams or save
   and restore all training RNG states around those calls. Fix validation windows
   and generation prompts/parameters; a seed alone does not fix the experiment.
4. At a completed optimizer-step boundary save model, optimizer, next step,
   best validation state, all Python/NumPy/CPU/CUDA RNG states, resolved config,
   arguments and the artifact/environment bindings. Resume from the **next**
   step only after those bindings match. A fresh seeded run and an interrupted
   replay require distinct checks; current checkpoints cannot supply this state.
5. Compare two fresh runs and an interrupted/resumed run on that exact stack
   using fixed batches, losses and tensor-content digests. Record tolerances
   before comparison if bitwise equality is unavailable. Changing hardware,
   kernels, software or fp16/fp32 conversion requires new evidence. Offline
   metadata checks cannot establish numerical replay or the historical result.

## Review and rollback

This candidate adds only this document, the manifest, its validator, and
[offline tests](tests/test_capsule.py). Training/preparation/model code and the
retained tokenizer bytes are unchanged. Required review input is the exact
four-file candidate digest plus the pinned six-file source map and measured
test/CLI exits. Independent review and any future release remain separate;
source validation is not installed, deployed, served, or owner-accepted proof.
Rollback is to abandon the isolated candidate branch; preserve shared files.

## Measured offline validation

Measured on 2026-11-30 with CPython 3.12.10, MSC v.1943, AMD64, on Windows 11.
Both `python3` and `python` resolved to that same interpreter. This adds missing
offline coverage; it does not fix or validate the historical training behavior.

| Command/control | Measured result |
|---|---|
| `python3 -B -m unittest discover -s tests -p test_capsule.py` | Exit 0; 17 tests, 0 failures/errors, 0.468 seconds |
| `python3 -B tokenizer/capsule.py` | Exit 0; six source files match; 8,192 vocabulary entries; 7,935 merges; seven absent/UNKNOWN artifacts |
| `python3 -B tokenizer/capsule.py --require-replay` | Native process exit 2; source valid; replay BLOCKED |
| In-memory replacement of tokenizer validation with a no-op, followed by the invalid-merge refusal test | Seven expected subtest failures; mutant detected; zero files written |
| AST syntax and local-link checks | Five Python files parsed without training imports/execution; eight local links and the replay-contract anchor resolve |

No dependency installation, dataset retrieval, checkpoint load, training,
inference, numerical replay, independent review, or release was performed.
External paper/release references were not fetched. Public source branch identity
was checked with `git ls-remote --heads` against the named repository; it matched
the pinned commit. Review must bind these results to the exact candidate bytes.
