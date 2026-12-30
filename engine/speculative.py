"""Find the most recent earlier occurrence of a suffix in the active context."""
import numpy as np


def propose(history, count):
    if count < 1 or len(history) < 4:
        return []
    # Search longest match first; sliding windows are views, not copied tokens.
    for n in range(min(6, len(history)-1), 1, -1):
        windows = np.lib.stride_tricks.sliding_window_view(history[:-1], n)
        hits = np.flatnonzero(np.all(windows == history[-n:], axis=1))
        if hits.size:
            start = int(hits[-1])+n
            return history[start:start+count].tolist()
    return []


class SpeedGuard:
    """Compare live draft throughput with occasional plain target batches.

    Compare time per emitted token, including lookup and rejected rows. The
    caller measures only active computation, excluding streaming backpressure.
    Disable for this engine after two consecutive losing windows.
    """
    def __init__(self):
        self.enabled = True
        self.losses = 0
        self.clear()

    def clear(self):
        self.plain = self.drafted = self.plain_s = self.draft_s = 0

    def use_draft(self):
        return self.enabled and self.plain >= 8

    def record(self, drafting, elapsed, emitted):
        if not self.enabled or not emitted:
            return
        if drafting:
            self.drafted += emitted
            self.draft_s += elapsed
        else:
            self.plain += emitted
            self.plain_s += elapsed
        if self.drafted >= 24:
            slow = self.draft_s/self.drafted > self.plain_s/self.plain
            self.losses = self.losses+1 if slow else 0
            self.enabled = self.losses < 2
            self.clear()
