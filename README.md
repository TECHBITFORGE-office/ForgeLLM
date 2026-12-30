# ForgeLLM

An offline, single-sequence Python inference engine for low-memory Linux and Windows
laptops. `kernels/forge.c` implements the transformer directly on AVX2 CPUs
with FMA3 and F16C. There is no llama.cpp runtime dependency. Python
owns batch construction, scheduling, KV rollback, draft verification, resource
policy, benchmarking, and the two user interfaces.

## Linux quick start

Requires x86-64 with AVX2, FMA3 and F16C, Python 3.11+ with `venv`,
and `curl` for downloads. Run from the cloned repository:

```bash
./setup.sh
./run.sh detect
# Skip this download if you copied the verified GGUF into models/ already.
.linux-venv/bin/python download.py --small
./chat-small.sh
```

Setup builds shared libraries with Zig and POSIX threads. The optional
download fetches the 1.12 GB Qwen2.5-Coder-1.5B-Instruct Q4_K_M model.
Chat runs offline. Type `/quit` to exit. For the local API:

```bash
./run.sh serve --small --reserve 512 --model models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

The experimental `tune_cpu.py --workers` option requires Windows.
Published measurements are from Windows. Raw logs and weights stay local.

## Windows quick start

Open Command Prompt in `ForgeLLM`. Run `setup.bat` and then
`.venv\Scripts\python.exe download.py --small` if you need the smaller model.
`run.bat` uses it even when your default Python points elsewhere.

For a coding chat on this 8 GB laptop, run `.\chat-small.bat` in PowerShell.
This launcher selects the official Qwen2.5-Coder-1.5B-Instruct Q4_K_M,
512-token context, 128 output tokens, batch and microbatch 16, and a reduced
512 MiB Windows reserve. It needs about 1,664 MiB available before loading.
Use `.\chat-small.bat --reserve 1024` for more Windows headroom when available.
The 7B model and the main launcher's defaults are unchanged.

```bat
run.bat detect
run.bat chat --model models\stories260K.gguf --temperature 0
```

TinyStories is a small English story completion model for testing. For Qwen:

```bat
.venv\Scripts\activate.bat
set MODEL=models\qwen2.5-coder-7b-instruct-q3_k_m.gguf
python main.py detect
python main.py inspect --model %MODEL%
python main.py benchmark --model %MODEL% --tokens 32 --repeats 5
python main.py optimize --model %MODEL% --tokens 32 --repeats 5
python main.py chat --model %MODEL% --tokens 128 --context 512
python main.py serve --model %MODEL%
```

Start with `inspect`. If `allowed` is false, check `required_available` versus
`available` (bytes). A smaller model or a session with more free RAM is needed.
Mapping a file does not eliminate its working set during decoding. A low-memory
refusal is intentional. ForgeLLM never closes applications or changes Windows
settings. Use only trusted, complete, single-file GGUF models.

Omit `--model` to choose a file interactively. In chat, `/reset` clears history
and KV; `/quit` exits. Configure `--temperature 0.7 --top-p 0.95 --seed 42`.
`--context` accepts 512, 1024 and 2048. Leave space for `--tokens` within that
budget. `--truncate` opts into dropping tokens from the left, which can remove
system instructions or split messages. The default rejects overflow.
Qwen2 uses ChatML; other architectures receive a plain role transcript. For
models with different templates use the raw completion endpoint.

## Fresh installation

Use Windows x64 and CPython 3.11 (tested). Run `setup.bat` to create a private
venv, install dependencies and build `kernels/forge_fast.dll` (generation),
`kernels/forge_tile.dll` (Qwen prefill) and `kernels/forge.dll` (reference) using the local Zig
C compiler. Rebuild with `python build.py` after editing the kernel. The tested package versions
are listed in `configs/tested-windows.txt`. No administrator privileges are
required. The setup script never downloads models. Inference, calibration and
tests work offline once dependencies and model files are present.

* [Official Qwen file](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/blob/main/qwen2.5-coder-7b-instruct-q3_k_m.gguf):
  `python download.py` explicitly downloads or resumes the requested
  3,808,391,104-byte file with curl. The `.part` extension remains until
  SHA-256 matches `ff5c64615cf8a44651d208e9d8da1f753feefc21605e6c1ee67957aa77257c3c`.
* [Official smaller Qwen file](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/blob/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf):
  `python download.py --small` downloads or resumes 1,117,320,768 bytes
  and checks SHA-256 `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`.
* [TinyStories test fixture](https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf):
  `models/stories260K.gguf`, SHA-256
  `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
  See the original repositories for model terms.

```bat
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python main.py kernels
python main.py optimize --model models\stories260K.gguf --test-numba --tokens 64 --repeats 5
python main.py compare --model %MODEL% --against models\other.gguf
```

`compare` loads each file separately. It records generated text, speeds, memory
and next-token negative log likelihood in bits per UTF-8 byte on a short fixed
passage. Lower loss means better prediction there. This is a smoke test, too
small to rank coding ability. No other quantizations are downloaded implicitly.

## Local API

`serve` binds `127.0.0.1:8000` only (`--port` changes the port). One lock
serializes generation, including streams. There is no authentication. Keep
this personal endpoint on loopback. Use the file stem returned by
`GET /v1/models` as the model ID. For example, with the tiny model loaded:

```python
import json
from urllib.request import Request, urlopen

body = {"model": "stories260K", "messages": [{"role": "user", "content": "Hello"}],
        "stream": True, "max_tokens": 24, "temperature": 0}
req = Request("http://127.0.0.1:8000/v1/chat/completions",
              json.dumps(body).encode(), {"Content-Type": "application/json"})
with urlopen(req) as response:
    for line in response:
        print(line.decode().rstrip())
```

`POST /v1/completions` takes a string `prompt` instead of `messages`.
Both endpoints accept `stream`, `max_tokens`, `temperature`, `top_p`, and `seed`.
This is the OpenAI text subset, single choice, no tools, images, logprobs,
stop strings or remote services. Streaming uses SSE ending in `[DONE]`.
Clients should handle errors inside streamed events.

## How the engine works

1. `engine/quantization.py` maps GGUF metadata read-only. `inspect` skips
   tokenizer arrays; loading uses `engine/tokenizer.py` for byte BPE or the
   TinyStories vocabulary. The CPU kernel handles F32, F16, Q4_0 and
   Q2_K through Q6_K rows. The main target is Qwen2.5-Coder Q4_K_M.
   Other architectures, IQ weights and arbitrary tokenizer variants are
   unsupported. The 7B file still requires enough RAM for its entire working set.
2. `engine/memory_manager.py` budgets dense weights, a context's input
   embedding rows plus read-ahead, block-rounded KV, scratch, and process RSS.
   Tied embeddings are counted in full. `inspect` reports both total and
   estimated resident bytes. Repeated requests can touch additional pages.
   Defaults:
   `--reserve 1024 --limit 4768` MiB. The cap is under 5 decimal GB. Estimates
   are heuristic. Checks sample RSS and pressure between native batches,
   including Windows PDH page reads and process faults. A native allocation
   can spike between checks. RSS excludes some driver allocations; PDH reads
   are system-wide. Brief runs may have no PDH sample.
3. `backends/native.py` reuses native batches with mmap, leaves value cache
   in F16 and allows `--kv q8_0` or `--kv q4_0` for keys with compatible
   head widths. F16 is the default. Cache quantization can change output.
   The C kernel implements RMSNorm, rotary positions, grouped-query causal
   attention, SiLU gating, residuals and output projection. It converts each
   activation block once to signed bytes for integer K-quant dot products.
   FP16 keys and values are stored per layer and position. Low-bit key
   options use a custom symmetric format local to the process.
4. `engine/inference.py` prefills in chunks and samples directly from native
   logits. `kv_cache.py` reuses only the exact shared prefix and re-evaluates
   its final token. `--cache-mib 8` enables a bounded, RAM-only cache of up
   to eight previous prompt states. `/reset` clears it. `speculative.py`
   proposes up to four tokens from earlier matching suffixes. The target
   samples every emitted token. A mismatch rolls back unverified rows. In live
   mode the speed guard disables drafts after two losing comparison windows.
5. `engine/optimizer.py` measures 2/3/4/6/8 threads within the logical core
   count, separately for prefill and decode, then batch/microbatch combinations.
   `--threads`, `--prompt-threads`, `--batch`, `--micro` override defaults.
   This is a staged search. A final replay requires identical greedy tokens,
   faster generation and lower elapsed time to replace baseline. Profiles in
   `configs/` are keyed by hardware, model path/size/mtime, binding, context,
   KV and budgets. `chat` and `serve` select matching profiles unless manual
   settings or `--baseline` are supplied. Retune after driver or power changes.
6. `kernels/numba_kernels.py` checks a fused affine transform and a compiled
   suffix scan against NumPy. Only the scan can enter generation, after
   `--test-numba` and verified end-to-end trials. LLVM takes extra RAM.
   The affine experiment stays isolated from sampling.
7. `backends/vulkan.py` enumerates physical devices via the Windows loader.
   GPU inference is unavailable with this custom CPU implementation.

## Measurement protocol

### Compare with Ollama on Windows

Exit active model sessions first. From PowerShell in `ForgeLLM`, run:

```powershell
.\compare-ollama.bat --rounds 3
.\compare-ollama.bat --rounds 3 --ollama-first
```

This uses the existing Qwen 1.5B Q4_K_M GGUF in both engines. Each round
contains three prompts, so three rounds produce nine measured requests per
engine. First-use and repeated TTFT are reported separately, with an 8 MiB
Forge prompt cache. Use `--model models\stories260K.gguf --tokens 16` for a smoke test.
If Ollama is outside PATH and its usual Windows folder, pass `--ollama`
followed by the full path to `ollama.exe`.

The benchmark checks RAM, runs ForgeLLM, releases it and starts a private
loopback Ollama server with its own temporary model store. The script links
the GGUF into that store locally; use a model on the same NTFS volume. It
never pulls a second model or stops an existing Ollama instance. A 512 MiB
reserve applies. Output goes to `benchmark/results/vs-ollama-*/`:
`comparison.md`, `runs.csv`, `raw.json`, and the private server log.

Results compare the local Python engine to Ollama's streaming HTTP interface.
Protocol overhead, native library versions, allocation policies and thermal
conditions can influence results. The token count and output match checks
help identify differences. These tests do not measure model accuracy.

### SIMD scale decoding

`python build.py --fast` rebuilds only the generation DLL that vectorizes the unpacking
of K-quant scales. `python tune_cpu.py` compares the two kernels in
alternating order on the same resident 1.5B model, with greedy token checks.
Results are written under `benchmark/results/cpu-paired-*.json`. The tool
does not change the installed default or Windows settings.

### AVX2 matrix products

The default kernel packs activations in AVX2 lanes, expands Q6_K scales with
vector shuffles, and reuses decoded Q4_K blocks across four columns for prompt
batches of four or more tokens. `python build.py --tile` rebuilds it.
`python benchmark_avx2.py` benchmarks individual GGUF projections with random
inputs. `python tune_cpu.py --tile` alternates the SIMD-scales and tile kernels
for paired full-model measurements. Set `FORGE_FAST=1` to pin the previous
SIMD-scales kernel for comparison.

### ForgeLLM-only measurements

`benchmark/results/` contains JSON observations. Each configuration loads
once, warms once and runs at least three measured repetitions. `load_s`
is constructor time, excluding deferred mmap faults. The fixed prompt,
greedy token IDs, text, per-run metrics and medians are stored. Prompt rate
counts newly evaluated prompt tokens only. TTFT includes tokenization and
prefill through the first sample. Generation rate is `(N-1)/(last-first)`
using sample times; EOS is honored. Early stops or token mismatches cannot
win tuning. Peak RSS is the maximum sampled process working set; CPU is
normalized over all logical processors. Fast runs have coarse CPU resolution.
The separate warm-prefix trial isolates repeated prompts. Live UI and network
backpressure can affect displayed rates. See [measurements](MEASUREMENTS.md).
