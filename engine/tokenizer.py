"""Offline GGUF BPE. Merge priorities come from this model's own vocabulary."""
import regex
from array import array
from bisect import bisect_left
import numpy as np


class Pieces:
    """Store decoded vocabulary bytes contiguously, with one offset per ID."""
    def __init__(self, words, inverse):
        self.data = bytearray()
        self.offsets = array("I", [0])
        for word in words:
            self.data.extend(inverse[c] for c in word)
            self.offsets.append(len(self.data))

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, token):
        return bytes(self.data[self.offsets[token]:self.offsets[token+1]])


class Tokenizer:
    def __init__(self, meta):
        words = meta["tokenizer.ggml.tokens"]
        self.ids = {word:i for i,word in enumerate(words)}
        self.qwen = meta["general.architecture"] == "qwen2"
        self.eog = {meta["tokenizer.ggml.eos_token_id"]}
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        if self.qwen:
            self.eog.add(self.ids["<|endoftext|>"])
            # GPT byte alphabet maps whitespace and controls above U+00FF.
            visible = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
            hidden = iter(range(256,512))
            alphabet = [chr(i if i in visible else next(hidden)) for i in range(256)]
            inverse = {ch:i for i,ch in enumerate(alphabet)}
            self.byte_ids = [self.ids[ch] for ch in alphabet]
            self.pieces = Pieces(words, inverse)
            # Sorted 40-bit pair keys and packed rank/ID values avoid a
            # permanent Python dictionary of tuples for every BPE merge.
            merges = meta["tokenizer.ggml.merges"]
            keys = np.empty(len(merges), dtype="<u8")
            values = np.empty_like(keys)
            for rank, pair in enumerate(merges):
                a,b = pair.split(" ",1)
                keys[rank] = (self.ids[a]<<20)|self.ids[b]
                values[rank] = (rank<<20)|self.ids[a+b]
            order = keys.argsort()
            self.keys = array("Q", keys[order].tobytes())
            self.ranks = array("Q", values[order].tobytes())
            self.ids = {s:self.ids[s] for s in ("<|im_start|>","<|im_end|>","<|endoftext|>")}
            self.pattern = regex.compile(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}|"
                r" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        else:
            # TinyStories uses a scored SentencePiece vocabulary.
            self.words = words
            self.scores = meta["tokenizer.ggml.scores"]
            self.pieces = [bytes([int(s[3:5],16)]) if s.startswith("<0x") and len(s)==6
                           else s.replace("▁"," ").encode() for s in words]

    def merge(self, ids):
        # Choose the leftmost best-ranked pair. A linked list plus heap
        # avoids repeatedly scanning long identifiers or repeated spaces.
        import heapq
        if len(ids)<2:
            return ids
        queue = []
        right = list(range(1,len(ids)+1))
        left = list(range(-1,len(ids)-1))
        def offer(i):
            if i<0 or right[i]>=len(ids):
                return
            j = right[i]
            if self.qwen:
                key = (ids[i]<<20)|ids[j]
                pos = bisect_left(self.keys,key)
                if pos==len(self.keys) or self.keys[pos]!=key:
                    return
                found = self.ranks[pos]
                rank, token = found>>20, found&0xfffff
            else:
                token = self.ids.get(self.words[ids[i]]+self.words[ids[j]])
                if token is None:
                    return
                rank = -self.scores[token]
            heapq.heappush(queue,(rank,i,j,ids[i],ids[j],token))
        for i in range(len(ids)-1):
            offer(i)
        while queue:
            _,i,j,a,b,token = heapq.heappop(queue)
            if ids[i]!=a or ids[j]!=b or right[i]!=j:
                continue
            ids[i],ids[j] = token,-1
            right[i] = right[j]
            if right[i]<len(ids):
                left[right[i]] = i
            offer(left[i])
            offer(i)
        return [v for v in ids if v>=0]

    def tokenize(self, data, add_bos=True, special=False):
        text = data.decode("utf8")
        if not self.qwen:
            ids = []
            for c in ((" " if add_bos else "")+text).replace(" ","▁"):
                if c in self.ids:
                    ids.append(self.ids[c])
                else:
                    ids.extend(self.ids.get(f"<0x{b:02X}>",0) for b in c.encode())
            return ([self.bos] if add_bos else [])+self.merge(ids)
        ids = []
        for part in (regex.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)",text)
                     if special else [text]):
            if special and part in ("<|im_start|>","<|im_end|>","<|endoftext|>"):
                ids.append(self.ids[part])
                continue
            for match in self.pattern.finditer(part):
                ids.extend(self.merge([self.byte_ids[b] for b in match.group().encode()]))
        return ids
