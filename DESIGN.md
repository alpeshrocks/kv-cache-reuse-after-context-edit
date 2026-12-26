# Design notes

## The question

Context Language Models (Shao et al., arXiv 2609.37725) let a model edit its own context as a
file. Any edit before the end breaks a normal prefix cache: everything after the first changed
token has to be prefilled again. Their Suffix Cache Reuse (SCR) keeps the cached keys and values
of the tokens after the edit, moves their rotary positions to where they now sit, and prefills
only the inserted tokens. Those suffix entries were computed while the old text was still there,
so SCR is an approximation. The paper reports no loss in task accuracy at their scale.

This repository asks a narrower question with a small model where every number can be checked:
after one mid-file edit, how often does the stale suffix change the answer, where does it
happen, and how much prefill does it save? Then: what happens when the staleness piles up over
many edits in a loop?

## Why a segment cache

The engine stores the cache as a list of segments, one per line of the memory file, each with
the position its keys were rotated for. A policy is then only a choice of which segments to keep
and which to prefill again:

- full re-prefill: prefill the whole new file (the exact reference);
- prefix-only reuse: keep segments before the edit, prefill everything after it;
- SCR: keep every surviving segment, prefill only the inserted lines, re-rotate the suffix;
- SCR without re-rotation: the same, but leave suffix keys at their old positions;
- append: do not edit in place at all, append the change at the end of the file.

The cache grows by concatenation rather than in-place writes, so a prefix shared by several
policies is never changed by one of them.

## Re-rotation

`nn.RoPE(offset=d)` rotates the i-th token of its input by d + i, so it cannot move a block of
keys by one shared amount. `engine.rotate` multiplies by the
rotation for a single delta in float32. RoPE rotations compose, so this moves a key from position
p to p + delta exactly up to rounding. A test checks this against `nn.RoPE` for both layouts.
Another test uses the fact that layer-0 keys depend only on the token and its position: after a
deletion, re-rotated stale layer-0 keys must equal fresh ones, and unrotated keys must not.

## Why the append baseline

If the goal is only to tell the model a value changed, appending a correction costs the same
tokens as SCR and the cache stays exact. The file then holds both values and the model has to
pick the later one, which the instructions ask for. This is the baseline most likely to make SCR
look unnecessary, so it is in every case. Its agreement with the exact answer is not shown:
its context differs from the edited file on purpose.

## Choices that limit the study

- Facts are synthetic locker codes, one per line, tokenised line by line so token boundaries
  are identical for all policies. Real self-edits rewrite reasoning, tool output and notes.
- The edit is whole lines. SCR in the paper relocates up to six spans per edit; here every case
  has one span.
- Line format was chosen in a development probe on scratch data (short lines: the 0.5B model
  read 13 of 20 codes correctly, against 7 of 20 with longer lines). The sweep grid and its
  seeds were fixed before any sweep row was written and were not tuned afterwards.
- In the agent loop the model's decisions are made on the exact cache. The SCR caches are kept
  alongside and only used for the final questions. This isolates the effect of accumulated
  staleness on reading, but it does not measure how stale context would change later edits.
- FLOPs are nominal dense counts from the model config (4-bit weights do not change them).
  Token counts come from the engine's counter, which counts tokens actually pushed through the
  model.

## What I would do next

- Run the Colab notebook on a 7B model to see whether disagreement falls with model size.
- Add CacheBlend-style partial refresh: recompute the first few suffix tokens after the edit and
  measure how much of the disagreement that removes per token spent.
- Let decisions run on the SCR cache too, so stale context can feed back into later edits.
- Edit text that the suffix refers to (for example a definition used later), where staleness
  should matter more than with independent facts.
