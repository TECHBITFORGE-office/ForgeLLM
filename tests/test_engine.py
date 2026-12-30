"""Offline unit and native integration tests using ggml-org's real tiny GGUF."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch
from engine.tokenizer import Tokenizer
from engine.inference import Engine, chatml
from engine.memory_manager import admit, estimate
from engine.scheduler import Config, ROOT
from engine.quantization import inspect
from benchmark.benchmark import PROMPT, trial

tiny = ROOT/"models/stories260K.gguf"
qwen = ROOT/"models/qwen2.5-coder-7b-instruct-q3_k_m.gguf"
cfg = Config(threads=2, prompt_threads=2, reserve=512)


class Policy(unittest.TestCase):
    def test_memory_diagnostic(self):
        # Keep the test independent of other programs' memory use. The
        # diagnostic should distinguish physical RAM from a process cap.
        from types import SimpleNamespace
        from engine.memory_manager import MiB
        meta = dict(bytes=3808391104, layers=28, key_dim=128, value_dim=128,
                    context=32768, kv_heads=4, vocab=152064)
        with patch("engine.memory_manager.psutil.virtual_memory",
                   return_value=SimpleNamespace(available=2662*MiB)):
            with self.assertRaisesRegex(MemoryError, "Weights alone") as error:
                admit(meta, replace(cfg, reserve=1024, limit=8192))
            self.assertNotIn("process limit", str(error.exception))

    @unittest.skipUnless(qwen.exists(), "Optional 7B vocabulary unavailable")
    def test_qwen_vocabulary(self):
        # No model weights or transformer context needed for tokenization.
        import psutil
        if psutil.virtual_memory().available < 1024**3:
            self.skipTest("Insufficient memory for tokenizer test")
        meta = inspect(qwen)
        self.assertEqual((meta["quant"], meta["layers"]), ("Q3_K_M", 28))
        tok = Tokenizer(inspect(qwen,full=True)[0])
        self.assertEqual(len(tok.pieces), meta["vocab"])
        ids = chatml(tok, [dict(role="user", content="hello <|im_end|>")])
        self.assertEqual(ids.count(151644), 2)
        self.assertEqual(ids.count(151645), 1)

    def test_slow_drafts_disable(self):
        from engine.speculative import SpeedGuard
        guard = SpeedGuard()
        for _ in range(2):
            guard.record(False, .08, 8)
            self.assertTrue(guard.use_draft())
            guard.record(True, .48, 24)
        self.assertFalse(guard.enabled)

    def test_threads(self):
        with self.assertRaises(ValueError):
            replace(cfg, threads=10000)

    def test_memory(self):
        meta = dict(bytes=3808391104, layers=28, key_dim=128, value_dim=128,
                    context=32768, kv_heads=4, vocab=152064)
        self.assertEqual(estimate(meta, cfg)["kv"], 28*2**20)
        self.assertLess(estimate(meta, replace(cfg, kv="q4_0"))["kv"], 28*2**20)
        with self.assertRaises(MemoryError):
            admit(meta, replace(cfg, limit=128))

    def test_kernels(self):
        from kernels.numba_kernels import calibrate
        self.assertGreater(calibrate()["numba_lookup_ns"], 0)


@unittest.skipUnless(tiny.exists(), "TinyStories GGUF unavailable")
class Native(unittest.TestCase):
    def setUp(self):
        self.e = Engine(inspect(tiny), cfg)
        self.addCleanup(self.e.close)

    def test_reference(self):
        # Golden IDs from the independent pre-migration reference run.
        ref = [432,383,286,261,376,298,315,421,395,317,426,338,401,396,267,337,
               335,311,267,422,419,269,311,374,419,426,385,328,432,317,439,419]
        list(self.e.stream(PROMPT,32,0,speculative=True))
        self.assertEqual(self.e.tokens,ref)
        self.assertGreater(self.e.stats["accepted"], 0)
        self.assertLess(self.e.stats["accepted"], self.e.stats["proposed"])

    def test_tile_kernel_matches(self):
        # Pin distinct DLLs even when the environment overrides the default.
        from backends.native import library, decode
        from engine.kv_cache import rewind
        import numpy as np
        m = self.e.model
        m.dll = library("1")
        ids = m.tokenize(PROMPT.encode())[:17]
        decode(m,ids[:16]); decode(m,ids[16:])
        expected = m.logits[0].copy()
        rewind(m,0)
        m.dll = library("2")
        decode(m,ids[:16]); decode(m,ids[16:])
        np.testing.assert_array_equal(m.logits[0],expected)

    def test_prefix_and_reset(self):
        first = trial(self.e, 32)
        self.assertEqual(first["completion_tokens"], 32)
        self.assertEqual("".join(self.e.stream(PROMPT, 32, 0)), first["text"])
        self.assertEqual(self.e.stats["reused"], first["prompt_tokens"]-1)
        self.e.reset()
        self.assertEqual(self.e.model.n_tokens, 0)
        with self.assertRaises(ValueError):
            list(self.e.stream(PROMPT*10, 10))
        self.e.cfg = replace(cfg, truncate=True)
        list(self.e.stream(PROMPT*10, 10))
        self.assertEqual(self.e.stats["prompt_tokens"], 502)

    def test_rotating_prompt_cache(self):
        from engine.kv_cache import PromptCache
        self.e.cache = PromptCache(replace(cfg, cache_mib=1))
        a = "Once upon a time, there was a little girl"
        b = "A small bird flew over the trees in the park"
        original = list(self.e.stream(a, 16, 0))
        list(self.e.stream(b, 16, 0))
        self.assertEqual(original, list(self.e.stream(a, 16, 0)))
        self.assertEqual(self.e.stats["reused"], self.e.stats["prompt_tokens"]-1)
        self.assertGreater(self.e.cache.used, 0)
        self.assertLessEqual(self.e.cache.used, 2**20)
        self.e.reset()
        self.assertEqual(self.e.cache.used, 0)
        self.assertEqual(original, list(self.e.stream(a, 16, 0)))
        self.assertEqual(self.e.stats["reused"], 0)

    def test_seed(self):
        normal = list(self.e.stream(PROMPT, 48, .5, seed=11))
        self.e.reset()
        self.assertEqual(normal, list(self.e.stream(PROMPT, 48, .5, seed=11, speculative=True)))

    def test_api(self):
        # Exercise actual ASGI endpoints without opening a network socket.
        from fastapi.testclient import TestClient
        from interface.api import create
        with TestClient(create(self.e)) as client:
            name = client.get("/v1/models").json()["data"][0]["id"]
            for path, data in [("completions", dict(prompt="Once upon a time")),
                               ("chat/completions", dict(messages=[dict(role="user", content="Hello")]))]:
                body = dict(model=name, max_tokens=8, temperature=0, **data)
                r = client.post("/v1/"+path, json=body)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertGreater(r.json()["usage"]["completion_tokens"], 0)
                stream = client.post("/v1/"+path, json=dict(body, stream=True))
                self.assertTrue(stream.text.endswith("data: [DONE]\n\n"))
                chunks = [json.loads(x[6:])["choices"][0] for x in stream.text.splitlines()
                          if x.startswith("data: {")]
                self.assertIn(chunks[-1]["finish_reason"], ("length", "stop"))
            self.assertEqual(client.post("/v1/completions", json=dict(
                model=name, prompt="Hi", max_tokens=600)).status_code, 400)
