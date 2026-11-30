# Origin reproducibility capsule

This is **source-only evidence**, pinned to public commit
[`d9b75bc5d7871717b8ced9309fe52fe79afdbd53`](https://github.com/insomniac-asif/able-origin/tree/d9b75bc5d7871717b8ced9309fe52fe79afdbd53).
It describes code and tokenizer files in this checkout. It does not reproduce or
independently verify the README's nine-hour run, loss, throughput, generated
sample, hardware, token counts, or claim of identical fp16/fp32 generation.
No dataset or weights were downloaded; no model was loaded, trained, or queried.

## Offline checks

From the repository root, using Python 3.10 or newer. The validator uses only the
standard library; the test suite also requires Git with `--no-lazy-fetch` support
and the pinned source commit in the local object database. It never fetches
missing objects.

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
The manifest and CLI report include an enforced `verification_scope`: source
bytes/static metadata and tokenizer structure are checked; external artifact
contents are `NOT_CHECKED`, provenance is `UNKNOWN`, historical training is
`UNVERIFIED`, and numerical replay is `NOT_RUN`. Every manifest object has an
explicit, closed set of required fields, including the top level, source-map
entries, architecture/config, tokenizer, data/license/split/encoding, licenses,
checkpoint, artifacts, verification scope, and replay. Missing or additional
fields are rejected. Artifact records accept only `status` and `sha256`, both
`UNKNOWN`. Added claims such as `content_verified: true` or `owner_accepted: true`
are rejected anywhere in the manifest. License evidence must be nonempty text;
replay blockers must be a nonempty list of nonempty text, so these fields cannot
carry nested claim objects.

Machine-readable lineage is in [tokenizer/capsule.json](tokenizer/capsule.json);
[tokenizer/capsule.py](tokenizer/capsule.py) implements the checks. Source-map
entries preserve origin/destination paths and SHA-256 hashes of the exact Git
blob bytes at the pinned commit (LF endings). The six source files are unchanged.
Cross-platform checkouts must preserve those bytes; newline conversion is drift.
The validator also compares manifest digests to separately pinned hash anchors,
so changing source and manifest together cannot silently repin the baseline.
The tests independently read all six blobs with
`git --no-lazy-fetch --no-replace-objects -C <repo> cat-file blob <commit>:<origin>` and compare
their bytes/hashes to the checkout, manifest and anchors. Missing Git history is
a failed independent check, not permission to skip or fetch. The validator can
still check an archive without Git; that alone does not perform the Git check.
Git object agreement does not establish authorship or provenance of a training
run. Changes to the pin, anchors, validator or tests still need independent
review of the exact candidate digest.

The following source map was independently measured from local Git blobs at
`d9b75bc5d7871717b8ced9309fe52fe79afdbd53`. Each origin maps to the same
destination path; origin blob, checkout bytes, manifest and validator anchor
all have the SHA-256 shown. No remote state was queried for this measurement.

| Origin = destination | SHA-256 |
|---|---|
| `model.py` | `87cfd5f1b447b502637775e352259305b3ebd49c64f20ff448aa198196f2279f` |
| `prepare_data.py` | `265bb4d02bb2d58148740b24964325822754ed420460b6acc9146e876d65674e` |
| `train.py` | `b4cebe2ee226ff6f2abca48577100eef791365c32dba9f123a635801648a3b1b` |
| `README.md` | `cebceafcbb01c093453f848da0e371807f54f4b775b8ab09098ed6397eee8181` |
| `tokenizer/vocab.json` | `5cc82871c38ed4cbb432539cb033253e44a56dfe6d4144854ef686197b1139dd` |
| `tokenizer/merges.txt` | `66784beb1516ba63b77c502c8902c69cdc5683fda966f822bbd291c0be977c3d` |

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
Even a present file or a matching content hash alone would not establish its
dataset revision, license, split membership, producing run, or conversion
history. Those require separately supplied, reviewable evidence. This capsule
does not implement external artifact content/provenance verification and cannot
resolve these missing-artifact review limitations from source alone.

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

This revision changes only this document, the validator, and
[offline tests](tests/test_capsule.py). The retained manifest,
training/preparation/model code, and tokenizer bytes are unchanged. Required
review input is the exact three-file diff and file digests plus the retained
manifest digest, pinned six-file source map, and measured test/CLI exits. This
revision rejects unknown fields in every manifest object and nested claim
objects in evidence text or replay blockers. Regression checks add verification
and acceptance claims to each of the manifest's 31 objects (62 refusal cases),
plus three nested-claim cases. The existing independent local Git blob and
coordinated source/manifest drift checks remain in place. It supplies no missing
dataset, checkpoint, license or runtime evidence. Independent review by a
different lane and any future release remain separate;
source validation is not installed, deployed, served, or owner-accepted proof.
Rollback is to abandon the isolated candidate branch; preserve shared files.

## Measured offline validation

Measured on 2026-11-30 with CPython 3.12.10, MSC v.1943, AMD64, on Windows 11.
The exact interpreter is the installed WindowsApps CPython 3.12 executable
reported by `python3 -B -c "import sys; print(sys.executable); print(sys.version)"`.
This fixes capsule validation gaps and adds offline coverage; it does not fix or
validate the historical training behavior.

| Command/control | Measured result |
|---|---|
| Baseline at `ec14e4282c98112dddbb6d3f678f5ac11efc5c26`: `python3 -B -m unittest discover -s tests -p test_capsule.py` | Exit 0; 21 tests, 0 failures/errors, 0.908 seconds |
| Old validator with new regression controls: same unittest command | Exit 1; 23 tests, 41 expected subtest failures, 1.666 seconds: 38 added verification/acceptance fields and three nested claim objects were accepted |
| Patched validator: same unittest command | Exit 0; 23 tests, 0 failures/errors, 1.316 seconds; includes 62 added-field and three nested-claim refusal cases, six independent Git blob comparisons, and refusal to open external artifacts despite reported presence |
| `python3 -B tokenizer/capsule.py` | Exit 0; six pinned sources, 8,192 vocabulary entries, 7,935 merges; all seven artifacts ABSENT/UNKNOWN; explicit verification scope reported |
| `python3 -B tokenizer/capsule.py --require-replay` | Exit 2; source valid; replay BLOCKED |
| Standard-library AST/local-link check | Exit 0; five Python files parsed without execution, eight local links and the replay-contract anchor resolve |

No dependency installation, dataset retrieval, checkpoint load, training,
inference, numerical replay, independent review, or release was performed.
External paper/release references and current remote branch identity were not
fetched. The source pin was verified using the existing local Git object database.
Review must bind these results to the exact candidate bytes.
