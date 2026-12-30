"""Single active sequence. Never reuse a suffix after an edited turn."""
import numpy as np
from collections import OrderedDict
import psutil
from engine.memory_manager import MiB, process


class PromptCache:
    """A bounded, per-model RAM cache of native prompt KV, never sampled answers."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.entries = OrderedDict()
        self.used = 0

    def clear(self):
        self.entries.clear()
        self.used = 0

    def remember(self, model, ids):
        # Only save immediately after prefill. Snapshots hold sequence zero
        # and exclude logits and weights. Skip when memory headroom is tight.
        budget = self.cfg.cache_mib * MiB
        if not budget or len(ids) < 8 or model.n_tokens != len(ids):
            return
        key = tuple(ids)
        if key in self.entries:
            self.entries.move_to_end(key)
            return
        view = model.kv[:,:len(ids)]
        size = view.nbytes
        if not 0 < size <= budget:
            return
        while self.used+size > budget or len(self.entries) >= 8:
            self.used -= self.entries.popitem(last=False)[1].nbytes
        if (psutil.virtual_memory().available < self.cfg.reserve*MiB+size or
                process.memory_info().rss+size > self.cfg.limit*MiB):
            return
        self.entries[key] = view.copy()
        self.used += size

    def restore(self, model, ids, active):
        # Prefer the active conversation if it already matches. Compare all
        # token IDs, including role boundaries, before loading a prior prompt.
        if active >= len(ids)-1 or not self.entries:
            return active
        key = tuple(ids)
        buf = self.entries.get(key)
        if buf is None:
            return active
        model.kv[:,:len(ids)] = buf
        self.entries.move_to_end(key)
        model.input_ids[:len(ids)] = ids
        # Recompute the last token to reconstruct target logits for sampling.
        rewind(model, len(ids)-1)
        return model.n_tokens


def rewind(model, pos):
    # Future rows are overwritten before use by causal attention.
    model.n_tokens = pos


def prepare(model, ids, limit, truncate):
    room = model.n_ctx() - limit
    if room < 1 or not ids or limit < 1:
        raise ValueError("Need a prompt and room for generation")
    if len(ids) > room:
        if not truncate:
            raise ValueError("Context full; reset, reduce max_tokens or explicitly use --truncate")
        ids = ids[-room:]
    # Recompute the final shared token: KV stores attention state, not logits.
    n = min(model.n_tokens, len(ids)-1)
    different = np.flatnonzero(model.input_ids[:n] != np.asarray(ids[:n], np.intc))
    prefix = int(different[0]) if different.size else n
    rewind(model, prefix)
    return ids, prefix
