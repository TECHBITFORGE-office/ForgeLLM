"""Checked memory layout for Forge's own AVX2 decoder; no external inference runtime."""
import ctypes as c
import os
from pathlib import Path
import numpy as np
from engine.quantization import inspect
from engine.tokenizer import Tokenizer
from engine.memory_manager import admit


class Matrix(c.Structure):
    _fields_ = [("address", c.c_void_p), ("kind", c.c_int), ("stride", c.c_int)]


class Job(c.Structure):
    # Mirrors kernels/forge.c. Only pass contiguous arrays retained by Model.
    _fields_ = ([(k,c.c_void_p) for k in "weights scratch logits rope packed kv ids".split()] +
                [(k,c.c_int) for k in "d f heads kvheads layers ctx vocab past batch all threads split kbits".split()] +
                [("eps",c.c_float)])


def library(variant=None):
    features = np._core._multiarray_umath.__cpu_features__
    if not all(features.get(k) for k in ("AVX2","FMA3","F16C")):
        raise RuntimeError("Forge CPU requires AVX2, FMA3 and F16C")
    variant = variant or os.getenv("FORGE_FAST","1")
    name = {"0":"forge.dll","1":"forge_fast.dll","2":"forge_tile.dll","3":"forge_dynamic.dll"}.get(variant)
    if name is None:
        raise ValueError("FORGE_FAST must be 0, 1, 2 or 3")
    if os.name=="posix":
        name = name.replace(".dll",".so")
    dll = c.CDLL(str(Path(__file__).resolve().parents[1]/"kernels"/name))
    dll.forward.argtypes = [c.POINTER(Job)]
    dll.forward.restype = c.c_int
    if os.name!="nt":
        return dll
    dll.pool_open.argtypes = [c.c_int]
    dll.pool_open.restype = c.c_void_p
    dll.pool_forward.argtypes = [c.c_void_p,c.POINTER(Job)]
    dll.pool_forward.restype = c.c_int
    dll.pool_close.argtypes = [c.c_void_p]
    dll.pool_close.restype = None
    return dll


# GGUF tensor type -> values per block, bytes per block.
BLOCKS = {0:(1,4), 1:(1,2), 2:(32,18), 10:(256,84), 11:(256,110),
          12:(256,144), 13:(256,176), 14:(256,210)}


class Model:
    def __init__(self, meta, cfg):
        # Tile DLL includes the faster Q6_K scales/packing and the same Q4_K
        # decode path as the SIMD-scales build. Use it by default; FORGE_FAST
        # pins one DLL for paired experiments.
        self.dll = library("2" if "FORGE_FAST" not in os.environ else None)
        self.prefill_dll = None
        self.pooled = False
        self.pools = {}
        self.cfg = cfg
        md, tensors = inspect(meta["path"], full=True)
        arch = md["general.architecture"]
        if arch not in ("qwen2","llama"):
            raise ValueError(f"Unsupported model architecture: {arch}")
        def field(key, default=None):
            return md.get(arch+"."+key, default)
        d, f = field("embedding_length"), field("feed_forward_length")
        heads = field("attention.head_count")
        nh, layers, vocab = meta["kv_heads"], meta["layers"], meta["vocab"]
        hd = d//heads
        kv = nh*hd
        bits = {"f16":16,"q8_0":8,"q4_0":4}[cfg.kv]
        if not (0<d<=8192 and d<=f<=32768 and 0<nh<=heads<=128 and heads%nh==0
                and d==hd*heads and hd%8==0 and hd==meta["key_dim"]==meta["value_dim"]
                and 0<layers<=128 and 0<vocab<=512000 and cfg.context<=2048
                and field("rope.dimension_count",hd)==hd and (bits==16 or hd%32==0)):
            raise ValueError("Unsupported head, cache or model dimensions")
        self.tokenizer = Tokenizer(md)
        self.tokenize = self.tokenizer.tokenize
        self.weights = np.memmap(meta["path"], dtype=np.uint8, mode="r")
        base = self.weights.ctypes.data
        def matrix(name, *shape):
            actual, kind, offset, span = tensors[name]
            if actual!=shape or kind not in BLOCKS or (len(shape)==1 and kind!=0):
                raise ValueError(f"Unsupported tensor {name}: {actual} type={kind}")
            block, size = BLOCKS[kind]
            stride = shape[0]//block*size
            if shape[0]%block or stride*(shape[1] if len(shape)>1 else 1)>span:
                raise ValueError(f"Truncated or misaligned tensor {name}")
            return Matrix(base+offset,kind,stride)
        table = [matrix("token_embd.weight",d,vocab),matrix("output_norm.weight",d)]
        table.append(matrix("output.weight",d,vocab) if "output.weight" in tensors else table[0])
        for layer in range(layers):
            prefix = f"blk.{layer}."
            for name, shape in [("attn_norm",(d,)),("attn_q",(d,d)),("attn_k",(d,kv)),
                                ("attn_v",(d,kv)),("attn_output",(d,d)),("ffn_norm",(d,)),
                                ("ffn_gate",(d,f)),("ffn_up",(d,f)),("ffn_down",(f,d))]:
                table.append(matrix(prefix+name+".weight",*shape))
            for name,width in [("attn_q",d),("attn_k",kv),("attn_v",kv)]:
                key = prefix+name+".bias"
                table.append(matrix(key,width) if key in tensors else Matrix())
        self.table = (Matrix*len(table))(*table)

        # Precompute RoPE pairs once. KV is laid out [layer, position, bytes]
        # so rollback needs only the logical token count, never a bulk copy.
        freq = field("rope.freq_base",10000.)**(-np.arange(0,hd,2)/hd)
        angles = np.arange(cfg.context)[:,None]*freq
        self.rope = np.stack([np.cos(angles),np.sin(angles)],axis=-1).astype("f")
        keybytes = 2*kv if bits==16 else kv//32*(2+4*bits)
        self.kv = np.empty((layers,cfg.context,keybytes+2*kv),np.uint8)
        self.input_ids = np.empty(cfg.context,np.int32)
        self.n_tokens = 0
        # Only speculative batches require >1 row of output logits.
        self.logits = np.empty((5,vocab),np.float32)
        self.scratch = np.empty(cfg.micro*(3*d+2*kv+2*f),np.float32)
        self.packed = np.empty(cfg.micro*((f+255)//256)*292,np.uint8)
        self.job = Job(c.addressof(self.table),self.scratch.ctypes.data,self.logits.ctypes.data,
                       self.rope.ctypes.data,self.packed.ctypes.data,self.kv.ctypes.data,
                       self.input_ids.ctypes.data,d,f,heads,nh,layers,cfg.context,vocab,
                       0,0,0,1,int(arch=="qwen2"),bits,field("attention.layer_norm_rms_epsilon",1e-5))

    def n_ctx(self):
        return self.cfg.context

    def close(self):
        for (dll,_),handle in self.pools.items():
            dll.pool_close(handle)
        self.pools.clear()
        self.weights._mmap.close()


def load(meta, cfg):
    admit(meta, cfg)
    if cfg.layers:
        raise ValueError("Forge native inference is CPU-only")
    return Model(meta,cfg),cfg


def decode(model, ids, all_rows=False):
    # The native code only sees validated token IDs and spans. No model-sized
    # arrays cross the boundary. The last prefill row provides next-token logits.
    job, cfg = model.job, model.cfg
    if not 0<len(ids)<=min(cfg.batch,cfg.context-model.n_tokens) or (all_rows and len(ids)>5):
        raise ValueError("Invalid decode batch")
    if min(ids)<0 or max(ids)>=job.vocab:
        raise ValueError("Token outside vocabulary")
    for i in range(0,len(ids),cfg.micro):
        chunk = ids[i:i+cfg.micro]
        pos = model.n_tokens
        model.input_ids[pos:pos+len(chunk)] = chunk
        job.past, job.batch, job.all = pos,len(chunk),all_rows
        job.ids = model.input_ids.ctypes.data+4*pos
        job.threads = min(32,cfg.threads if len(chunk)==1 else cfg.prompt_threads)
        dll = model.dll
        if model.pooled and job.threads > 1:
            key = (dll,job.threads)
            if key not in model.pools:
                pool = dll.pool_open(job.threads)
                if not pool:
                    raise RuntimeError("Could not start CPU workers")
                model.pools[key] = pool
            code = dll.pool_forward(model.pools[key],c.byref(job))
        else:
            code = dll.forward(c.byref(job))
        if code:
            raise RuntimeError(f"CPU worker failed ({code})")
        model.n_tokens += len(chunk)
