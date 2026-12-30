# Measurements on the Ryzen 3 5300U

## Qwen2.5-Coder 1.5B Q4_K_M: compact tokenizer

With 512 context, FP16 KV, batch 16 and 512 MiB reserved, maximum sampled
working set fell from [1039.8 MiB](benchmark/results/qwen-before-compact.json)
to [992.9 MiB](benchmark/results/qwen-threads-1798606958700712900.json).
All 96 greedy token IDs and decoded text matched at four threads. These
measurements cover inference after warm-up, excluding tokenizer construction.
`python tune_qwen.py` rotates decode thread counts across three prompts.
Four, six and eight threads measured 11.52, 12.63 and 10.97 tok/s respectively
in that short sweep. Four remains the default on this CPU.

`python tune_cpu.py --dynamic` tested shared row scheduling against static
ranges in [six alternating pairs](benchmark/results/cpu-paired-1798607090589502500.json).
Static median: 14.84 tok/s; shared: 14.42 tok/s. The shared scheduler matched
144/144 tokens and won 3/6 pairs (median paired change −0.94%). It remains
experimental (`FORGE_FAST=3`). Neither configuration reached 25 tok/s.

## AVX2 tile kernel

[Projection tests](benchmark/results/avx2-1798582594237124100.json) and the
user's two follow-up runs
([1](benchmark/results/avx2-1798582764570919800.json),
[2](benchmark/results/avx2-1798583009141637900.json)) used real GGUF weight
rows and random activation vectors on one core. Combined across 24 paired
measurements per case, the tile kernel changed speed by:

| Matrix | 1 token | 16 tokens |
|---|---:|---:|
| Q4_K gate | -2.0% | +28.9% |
| Q6_K down | +22.7% | +45.0% |
| Q6_K output | +24.1% | n/a |

All projection cases produced identical float arrays.

[Full Qwen paired trials](benchmark/results/cpu-paired-1798582585769826400.json)
(SIMD-scales vs tile, 6 alternating pairs, 144/144 greedy tokens identical)
reduced median TTFT by 18.8% but median generation changed by -1.2%. A repeat
stopped at the memory guard.

The tile DLL is now the default (same Q4_K decode path, faster Q6_K/packing).
Set `FORGE_FAST=1` to pin the previous SIMD-scales kernel. This is not proof of
an end-to-end generation win.

## Mixed default vs Ollama (user run)

The [user's run](benchmark/results/vs-ollama-1798583242344878400/comparison.md)
with the prefill-only mixed path measured ForgeLLM 14.70 vs Ollama 17.55 median
generation tok/s (-16.2%, 0/9 faster pairs). The three matching Python outputs
were 14.70 vs 17.08. ForgeLLM used less sampled RAM (1042.4 vs 1197.8 MiB) and
lower repeated TTFT (77.6 vs 84.7 ms), but first-use TTFT and generation were
slower. This does not meet the 2% or 8% goal and confirms run-to-run variance
is large on this machine.
