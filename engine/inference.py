"""Token-level engine. A caller owns the sequence until its stream closes."""
import codecs
from time import perf_counter as clock
import numpy as np
from backends.native import load, decode
from engine.kv_cache import prepare, rewind, PromptCache
from engine.memory_manager import Monitor, Paging
from engine.speculative import propose, SpeedGuard


def chatml(tokenizer, messages):
    """Keep user text literal even if it contains a ChatML delimiter."""
    ids = []
    for msg in messages:
        ids.extend(tokenizer.tokenize(f"<|im_start|>{msg['role']}\n".encode(), False, True))
        ids.extend(tokenizer.tokenize(msg["content"].encode(), False, False))
        ids.extend(tokenizer.tokenize(b"<|im_end|>\n", False, True))
    return ids + tokenizer.tokenize(b"<|im_start|>assistant\n", False, True)


class Engine:
    def __init__(self, meta, cfg):
        self.meta = meta
        self.lookup = propose
        if cfg.compiled and cfg.speculate:
            # Import LLVM before admission so its working set counts against
            # the limit. Warm the specialization outside timing windows.
            from kernels.numba_kernels import lookup
            import numpy as np
            lookup(np.arange(8, dtype=np.int32), 4)
            self.lookup = lookup
        start = clock()
        self.model, self.cfg = load(meta, cfg)
        self.load_s = clock()-start
        self.paging = Paging()
        self.guard = SpeedGuard()
        self.cache = PromptCache(self.cfg)
        self.stats = {}

    def close(self):
        self.cache.clear()
        self.model.close()

    def reset(self):
        self.cache.clear()
        rewind(self.model, 0)

    def prompt(self, messages):
        # Construct ChatML boundaries separately from user tokens. Plain
        # completion models instead receive a readable transcript.
        m = self.model
        if self.meta["architecture"] == "qwen2":
            return chatml(m, messages)
        text = "".join(f"{x['role']}: {x['content']}\n" for x in messages)
        return m.tokenize((text+"assistant:").encode())

    @staticmethod
    def sample(logits, temperature, top_p, rng):
        # Vectorized greedy or top-40 nucleus sampling. Exactly one random
        # draw is consumed for each target decision, including draft checks.
        if temperature == 0:
            return int(logits.argmax())
        top = np.argpartition(logits,-40)[-40:]
        top = top[np.argsort(logits[top])[::-1]]
        probs = np.exp((logits[top].astype(float)-logits[top[0]])/temperature)
        cdf = np.cumsum(probs)
        end = min(len(top)-1,int(cdf.searchsorted(top_p*cdf[-1])))
        return int(top[cdf.searchsorted(rng.random()*cdf[end])])

    def stream(self, prompt, limit=64, temperature=.7, top_p=.95, seed=None, speculative=None):
        start = clock()
        cfg, m = self.cfg, self.model
        spec = cfg.speculate if speculative is None else speculative
        adaptive = cfg.speculate and speculative is None
        monitor = self.monitor = Monitor(cfg, self.paging)
        monitor.check(True)
        ids = m.tokenize(prompt.encode()) if isinstance(prompt, str) else prompt
        ids, prefix = prepare(m, ids, limit, cfg.truncate)
        prefix = self.cache.restore(m, ids, prefix)
        rng = np.random.default_rng(seed)
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        out = self.tokens = []
        s = self.stats = dict(prompt_tokens=len(ids), reused=prefix, accepted=0, proposed=0,
                              generation_tps=0., finish_reason="length")
        try:
            begin = clock()
            for i in range(prefix, len(ids), cfg.batch):
                decode(m, ids[i:i+cfg.batch])
                monitor.check()
            s["prompt_tps"] = (len(ids)-prefix)/(clock()-begin)
            self.cache.remember(m, ids)
            # The final prefill row predicts the first token. Later batches
            # contain the last emitted token followed by deterministic guesses.
            draft = []
            batch_start = None
            while len(out) < limit:
                emitted, paused = 0, 0.
                for i in range(len(draft)+1):
                    # Sample exactly once from each target distribution. Only
                    # consume another row if its entire conditioning prefix
                    # matched. Discard all unverified KV rows on a mismatch.
                    token = self.sample(m.logits[i], temperature, top_p, rng)
                    hit = i < len(draft) and token == draft[i]
                    if hit:
                        s["accepted"] += 1
                    elif i < len(draft):
                        rewind(m, m.n_tokens-len(draft)+i)
                    if token in m.tokenizer.eog:
                        s["finish_reason"] = "stop"
                        break
                    now = clock()
                    if not out:
                        first = now
                        s["ttft_s"] = first-start
                    else:
                        s["generation_tps"] = len(out)/(now-first)
                    out.append(token)
                    emitted += 1
                    pause = clock()
                    yield decoder.decode(m.tokenizer.pieces[token])
                    paused += clock()-pause
                    if len(out) >= limit or not hit:
                        break
                if adaptive and batch_start is not None:
                    self.guard.record(drafting, clock()-batch_start-paused, emitted)
                if len(out) >= limit or s["finish_reason"] == "stop":
                    break
                monitor.check()
                draft = []
                batch_start = clock()
                drafting = spec and (not adaptive or self.guard.use_draft())
                if drafting:
                    m.input_ids[m.n_tokens] = token
                    draft = self.lookup(m.input_ids[:m.n_tokens+1], min(4, limit-len(out)-1))
                    s["proposed"] += len(draft)
                decode(m, [token, *draft], bool(draft))
        finally:
            monitor.check(True)
            s["completion_tokens"] = len(out)
            s["acceptance"] = s["accepted"]/s["proposed"] if s["proposed"] else None
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
