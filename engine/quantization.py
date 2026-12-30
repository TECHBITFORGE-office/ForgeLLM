"""Read GGUF v2/v3 metadata without constructing a model or copying weights."""
import mmap
import struct
from collections import Counter
from pathlib import Path
import numpy as np

types = {0:"F32", 1:"F16", 2:"Q4_0", 3:"Q4_1", 8:"Q8_0", 10:"Q2_K",
         11:"Q3_K", 12:"Q4_K", 13:"Q5_K", 14:"Q6_K"}
names = {0:"F32", 1:"F16", 2:"Q4_0", 7:"Q8_0", 10:"Q2_K", 11:"Q3_K_S",
         12:"Q3_K_M", 13:"Q3_K_L", 14:"Q4_K_S", 15:"Q4_K_M", 16:"Q5_K_S",
         17:"Q5_K_M", 18:"Q6_K", 27:"IQ3_M"}


def inspect(path, *, full=False):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        def read(n):
            if n > 2**24 or n > len(data) - data.tell():
                raise ValueError("Oversized or truncated GGUF field")
            return data.read(n)

        def scalar(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def string():
            return read(scalar("Q")).decode("utf8", "replace")

        def value(kind):
            # GGUF uses uint64 lengths. Skip tokenizer strings and score arrays
            # in place, retaining their element count for allocation estimates.
            formats = "BbHhIif?xxQqd"
            if kind == 8:
                return string()
            if kind == 9:
                elem, count = scalar("I"), scalar("Q")
                if count > 2**24:
                    raise ValueError("GGUF array too large")
                if full and elem == 8:
                    return [string() for _ in range(count)]
                if full and elem in (4, 5, 6):
                    return np.frombuffer(read(count*4), dtype={4:"<u4", 5:"<i4", 6:"<f4"}[elem])
                if elem == 8:
                    for _ in range(count):
                        data.seek(scalar("Q"), 1)
                elif elem < len(formats) and elem != 9:
                    data.seek(count * struct.calcsize("<" + formats[elem]), 1)
                else:
                    raise ValueError("Unsupported array format")
                return count
            if kind >= len(formats):
                raise ValueError("Unknown GGUF value type")
            return scalar(formats[kind])

        if read(4) != b"GGUF" or scalar("I") not in (2, 3):
            raise ValueError("Expected little-endian GGUF v2/v3")
        tensors, fields = scalar("Q"), scalar("Q")
        meta = {}
        for _ in range(fields):
            key = string()
            meta[key] = value(scalar("I"))
        if meta.get("split.count", 1) != 1:
            raise ValueError("Use a single-file GGUF")
        # Tensor offsets are relative to the aligned data section. Reading
        # descriptors gives us a better dense-pass estimate than file size:
        # input embeddings use a single row unless tied to the output head.
        records = []
        shapes = {}
        for _ in range(tensors):
            name = string()
            dims = scalar("I")
            if not 1 <= dims <= 4:
                raise ValueError("Invalid tensor rank")
            shapes[name] = tuple(scalar("Q") for _ in range(dims))
            kind, offset = scalar("I"), scalar("Q")
            records.append((offset, name, kind))
        alignment = meta.get("general.alignment", 32)
        if alignment < 1:
            raise ValueError("Invalid GGUF alignment")
        start = (data.tell()+alignment-1)//alignment*alignment
        records.sort()
        if not records or start+records[-1][0] >= len(data):
            raise ValueError("Missing tensor data")
        spans = {name: (records[i+1][0] if i+1 < len(records) else len(data)-start)-offset
                 for i, (offset, name, kind) in enumerate(records)}
        dense = len(data)-start
        if "output.weight" in spans:
            dense -= spans.get("token_embd.weight", 0)
        if full:
            return meta, {name: (shapes[name],kind,start+offset,spans[name])
                          for offset,name,kind in records}
        counts = Counter(types.get(kind, str(kind)) for _, _, kind in records)
        arch = meta["general.architecture"]
        def get(key, default=None):
            return meta.get(arch + "." + key, default)
        heads = get("attention.head_count")
        dim = get("embedding_length") // heads
        ftype = meta.get("general.file_type")
        return dict(path=str(path), bytes=len(data), name=meta.get("general.name"),
                    architecture=arch, tensors=tensors, quant=names.get(ftype, ftype or counts.most_common(1)[0][0]),
                    tensor_types=counts, dense_pass_bytes=dense,
                    GB_s_for_5_to_9=[round(dense*n/1e9, 2) for n in (5, 9)],
                    context=get("context_length"), layers=get("block_count"),
                    hidden=get("embedding_length"), ff=get("feed_forward_length"),
                    vocab=meta["tokenizer.ggml.tokens"], kv_heads=get("attention.head_count_kv", heads),
                    key_dim=get("attention.key_length", dim), value_dim=get("attention.value_length", dim))
