# kv-cache-reuse-after-context-edit

When a model edits a line in the middle of its own context, the server can recompute the KV cache for everything after the edit, or it can keep the old entries even though they were computed against text that no longer exists. This repository measures what keeping them costs in answers and what it saves in prefill. It tests Suffix Cache Reuse (SCR) from Context Language Models (Shao et al., [arXiv 2609.37725](https://arxiv.org/abs/2609.37725)) on small Qwen2.5 models running locally in MLX. The short answer: SCR cut the tokens prefilled after an edit from 1,018 to 60. With re-rotated keys, the 1.5B model gave the same answer as a full re-prefill in 83 of 90 questions, but the 0.5B model agreed in only 148 of 225.

## What I found

- SCR saved about 94% of the prefill after an edit. Rebuilding the cache took 60 tokens instead of 1,018 (6%), compared with 51% for a standard prefix cache. Nominal FLOPs follow the same shares.
- Whether SCR changed answers depended on model size. With Qwen 1.5B, SCR with re-rotated keys gave the same answer as a full re-prefill in 83 of 90 questions (92%, interval 85-96%), and accuracy stayed the same at 82 of 90. With Qwen 0.5B it agreed in only 148 of 225 (66%, 59-72%) and turned 22 of the 101 answers the exact cache got right into wrong ones.
- The fact right after the edit is the one at risk. Questions about the edited fact itself rarely changed: on updates the 0.5B model agreed in 89 to 100% of questions at every position. Questions about the next, untouched fact, whose cache entry had seen the old text, disagreed far more often (see [results/RESULTS.md](results/RESULTS.md)). For the 0.5B model, updates were the safest edit, inserts were worse, and deletes were worst (19 of 45 agreed).
- Re-rotating the reused keys matters whenever lengths change. Without it, deletes broke almost every answer: 4 of 45 agreed for 0.5B and 1 of 18 for 1.5B. Same-length updates need no rotation, so both variants tie there. In the agent loop, scripted edits with deletions left a stale cache that answered 11 of 60 questions without re-rotation and 57 of 60 with it.
- Staleness built up slowly over 40 edits. With scripted edits, the SCR cache answered 57 of 60 questions correctly at the end of an episode, against 60 of 60 for the exact cache, while prefilling 573 tokens per episode instead of 3,683.
- Appending the change at the end instead of editing in place costs about the same tokens (8%) and did worse. The 1.5B model then gave the old, overwritten code in 10 of 18 update questions, and its accuracy fell to 66 of 90. SCR never returned an old code.
- Self-editing did much better than both memory baselines. The 1.5B model kept its own file with `SET` and `DELETE` and answered 58 of 60 questions on an exact cache and 57 of 60 on its SCR cache. A sliding window of the last 20 events answered 20 of 60, and a log the model summarized answered 23 of 60.
- A prefix cache is not bit-exact either. On 4-bit weights, prefilling in two pieces instead of one changed 4 of 225 answers for 0.5B and 1 of 90 for 1.5B, so part of the SCR disagreement comes from this noise and not from staleness.

<!-- sweep:begin -->
Single edit, then a question (local MLX models)

Coverage: qwen-0.5b: 135 of 135 planned cases (complete)

| Policy after the edit | Correct answers (95% interval) | Same answer as exact (95% interval) | KL to exact, mean / median (nats) | Tokens prefilled to rebuild (share of full) | Nominal prefill FLOPs (share of full) |
| --- | --- | --- | --- | --- | --- |
| Full re-prefill (exact) | 101 of 225 (45%, 39-51%) | - | - | 1018 (100%) | 100% |
| Prefix-only reuse | 100 of 225 (44%, 38-51%) | 221 of 225 (98%, 96-99%) | 0.0001 / 0.0000 | 517 (51%) | 52% |
| SCR, keys re-rotated | 93 of 225 (41%, 35-48%) | 148 of 225 (66%, 59-72%) | 0.2759 / 0.0174 | 60 (6%) | 6% |
| SCR, keys not re-rotated | 74 of 225 (33%, 27-39%) | 121 of 225 (54%, 47-60%) | 0.7913 / 0.0580 | 60 (6%) | 6% |
| Append the edit instead | 91 of 225 (40%, 34-47%) | - | 1.0051 / 0.3500 | 85 (8%) | 9% |

Paired with the exact cache: Prefix-only reuse kept 100 of 101 answers the exact cache got right and fixed 0 of 124 it got wrong; SCR, keys re-rotated kept 79 of 101 answers the exact cache got right and fixed 14 of 124 it got wrong; SCR, keys not re-rotated kept 65 of 101 answers the exact cache got right and fixed 9 of 124 it got wrong.

Answers that gave the old, overwritten code: Full re-prefill (exact): 0 of 45; SCR, keys re-rotated: 0 of 45; Append the edit instead: 3 of 45.

Coverage: qwen-1.5b: 54 of 54 planned cases (complete)

| Policy after the edit | Correct answers (95% interval) | Same answer as exact (95% interval) | KL to exact, mean / median (nats) | Tokens prefilled to rebuild (share of full) | Nominal prefill FLOPs (share of full) |
| --- | --- | --- | --- | --- | --- |
| Full re-prefill (exact) | 82 of 90 (91%, 83-95%) | - | - | 1018 (100%) | 100% |
| Prefix-only reuse | 82 of 90 (91%, 83-95%) | 89 of 90 (99%, 94-100%) | 0.0001 / 0.0000 | 515 (51%) | 51% |
| SCR, keys re-rotated | 82 of 90 (91%, 83-95%) | 83 of 90 (92%, 85-96%) | 0.3166 / 0.0015 | 60 (6%) | 6% |
| SCR, keys not re-rotated | 67 of 90 (74%, 65-82%) | 67 of 90 (74%, 65-82%) | 1.1663 / 0.0055 | 60 (6%) | 6% |
| Append the edit instead | 66 of 90 (73%, 63-81%) | - | 1.0358 / 0.0158 | 85 (8%) | 9% |

Paired with the exact cache: Prefix-only reuse kept 82 of 82 answers the exact cache got right and fixed 0 of 8 it got wrong; SCR, keys re-rotated kept 79 of 82 answers the exact cache got right and fixed 3 of 8 it got wrong; SCR, keys not re-rotated kept 64 of 82 answers the exact cache got right and fixed 3 of 8 it got wrong.

Answers that gave the old, overwritten code: Full re-prefill (exact): 0 of 18; SCR, keys re-rotated: 0 of 18; Append the edit instead: 10 of 18.
<!-- sweep:end -->

<!-- agent:begin -->
qwen-1.5b: 6 of 6 planned episodes (complete)

| Memory policy | Correct answers (95% interval) | Correct on lockers whose code changed | Model tokens per episode to keep memory current |
| --- | --- | --- | --- |
| Scripted edits, exact cache | 60 of 60 (100%, 94-100%) | 100% (32) | 3683 (3683 on edits) |
| Scripted edits, SCR cache (re-rotated) | 57 of 60 (95%, 86-98%) | 94% (32) | 573 (573 on edits) |
| Scripted edits, SCR cache (not re-rotated) | 11 of 60 (18%, 11-30%) | 19% (32) | 573 (573 on edits) |
| Model edits its file, exact cache | 58 of 60 (97%, 89-99%) | 97% (32) | 7366 (3891 on edits) |
| Model edits its file, SCR cache (re-rotated) | 57 of 60 (95%, 86-98%) | 94% (32) | 4112 (637 on edits) |
| Model edits its file, SCR cache (not re-rotated) | 57 of 60 (95%, 86-98%) | 94% (32) | 4112 (637 on edits) |
| Sliding window of the last 20 events | 20 of 60 (33%, 23-46%) | 62% (32) | 11890 |
| Event log, model summarizes past 30 lines | 23 of 60 (38%, 27-51%) | 41% (32) | 2106 |
<!-- agent:end -->

<!-- colab:begin -->
Same sweep on a 7B model (Colab GPU)

not yet run
<!-- colab:end -->

All runs used Qwen2.5 0.5B and 1.5B Instruct in 4-bit MLX builds with greedy decoding, on an Apple M3 with 16 GB that was running other builds at the same time. The memory file has 60 synthetic locker codes (about 1,000 tokens). Intervals are 95% Wilson intervals over questions, treating questions as independent. Token counts are what the engine actually pushed through the model. FLOPs are nominal dense counts from the model config. Per-position and per-size tables are in [results/RESULTS.md](results/RESULTS.md), next to the raw rows.

## Quick start

You need [uv](https://docs.astral.sh/uv/) on an Apple silicon Mac.

```bash
make setup
make demo      # one edit, five cache policies; uses the 0.5B weights if they are in the Hugging Face cache
make check     # ruff, format, mypy strict, pytest (tests use a tiny random model, no weights)
make report    # rebuild the tables from results/*.jsonl
make results   # rerun any missing measurement, then rebuild the tables
```

The real runs need `mlx-community/Qwen2.5-0.5B-Instruct-4bit` and `mlx-community/Qwen2.5-1.5B-Instruct-4bit` already in `~/.cache/huggingface`. Nothing is downloaded. The Colab notebook for a 7B model is described in [notebooks/README.md](notebooks/README.md).

## How it works

```mermaid
flowchart LR
    O[Old file prefilled once] --> S[Cache split into one segment per line]
    E[Edit: update, insert or delete lines] --> P{Policy}
    S --> P
    P -->|full| F[Prefill whole new file]
    P -->|prefix| X[Keep lines before edit, prefill the rest]
    P -->|SCR| R[Keep all surviving lines, prefill inserted lines, re-rotate suffix keys]
    P -->|append| A[Keep old file, prefill a correction at the end]
    F & X & R & A --> Q[Same question, greedy answer, first-token distribution]
    Q --> M[Compare with full: same answer, KL, correct, tokens]
```

The cache is a list of segments, one per line of the memory file. Each segment records the position its keys were rotated for. A policy decides which segments to keep and which to prefill again ([src/scr/engine.py](src/scr/engine.py)).

Moving a kept key to a new position takes one extra rotation. RoPE rotations compose, so moving a key from position p to p + d is a single rotation by d. `nn.RoPE` cannot do this, because it rotates each token by its own index, so the engine applies the rotation itself in float32.

Each test case changes 1, 4 or 12 lines at 10% to 90% of the way through the file. An update gives existing lockers new codes, an insert adds lockers, and a delete removes them. Two questions follow each edit: one about an edited locker, and one about the first locker after the edit, which is the fact most exposed to stale context.

In the agent loop, the 1.5B model spends 40 events keeping its own memory file with two commands, `SET <locker> <code>` and `DELETE <locker>`. Two caches follow every edit: an exact one, and an SCR one whose staleness accumulates. A scripted editor that always issues the right command separates the model's editing mistakes from cache effects. The baselines are a sliding window over the raw event log and a log that the model summarizes when it gets long ([src/scr/agent.py](src/scr/agent.py)).

## How it was tested

- 97 tests, all on tiny randomly initialised models: prefix reuse equals one-shot prefill; an unedited splice is exact; rotation matches `nn.RoPE` for both layouts; after a deletion, re-rotated layer-0 keys equal fresh ones and unrotated keys do not; token counts match each policy's definition; sweeps and agent runs resume without redoing work; tables say "partial" or "complete" correctly, with and without Colab rows.
- The test grid (edit types, positions, sizes, seeds) was fixed before the first sweep row was written. The line format was picked in a development probe on separate scratch cases (see DESIGN.md). Nothing was tuned on the sweep.
- The PyTorch backend used by the Colab notebook passes the same exactness tests, and the tests also run the notebook's own cells on a tiny model.

## Limits and failures seen

- Everything is synthetic and was written by the coding assistant that built this repository: the locker codes, the edits, the questions, the agent's events and the scripted editor. No person has checked them. Facts are independent one-line records, which is kind to SCR. Edits to text that later lines depend on should hurt more.
- The models and samples are small: 0.5B and 1.5B at 4 bits, one file length (about 1,000 tokens), 135 and 54 cases, 6 agent episodes. The 1.5B sweep uses three of the five edit positions. Intervals are wide and treat the two questions in a case as independent.
- The 0.5B model is weak at this task: the exact cache answered only 101 of 225 questions correctly. Most of its disagreements are one wrong answer turning into another.
- In the agent loop the model's decisions use the exact cache, and the SCR caches only answer the final questions. The model also never shrank its file. Its final files held 119 lines across the six episodes while only 95 lockers were still in use, because it left emptied lockers in place. Without deletions no positions moved, which is why its two SCR variants tie.
- I raised the agent run from 3 to 6 episodes after the first episode finished in 92 seconds and I had seen its results. The sweep grid was not changed after any sweep row was written.
- The line format was chosen in a development probe on separate scratch cases (short lines read better for 0.5B). The test cases themselves were never used for tuning.
- Two things failed while building. `mlx_lm.load` with the model name refused to run offline although the weights were cached, so the engine loads from the snapshot folder. `nn.RoPE(offset=d)` cannot shift a block of keys (it rotates token i by d + i), and a first version of the re-rotation got this wrong in a scratch check before the test was written.
- The Colab sweep on a 7B model has not been run, and its table says "not yet run". Timings were measured on a shared, loaded laptop (1-minute load average 2 to 9 during the sweeps) and are recorded per row only, not reported.

## Credits

- Context Language Models, Shao et al., arXiv 2609.37725, for self-edited context and Suffix Cache Reuse; code at github.com/facebookresearch/context-language-models (CC BY-NC 4.0, with SCR implementations for SGLang and vLLM). No code was copied from it. This repository is an independent re-implementation of the idea in a few hundred lines of MLX.
- Related KV reuse work the paper credits: Prompt Cache (Gim et al.), CacheBlend (Yao et al.), EPIC (Hu et al.), PIE (He et al., positional correction after code edits), and SGLang's radix prefix cache.
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT) for the model code; Qwen2.5 weights by the Qwen team, 4-bit conversions by mlx-community.
- Hugging Face transformers and PyTorch for the Colab backend.
