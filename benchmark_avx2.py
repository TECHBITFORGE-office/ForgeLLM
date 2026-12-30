"""Time real Qwen projections separately from full-model inference."""
import ctypes as c
import json
import os
from statistics import median
from time import perf_counter_ns,time_ns
import numpy as np
from backends.native import Matrix, BLOCKS, library
from engine.quantization import inspect
from engine.scheduler import ROOT


def main():
    model=ROOT/"models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
    _,table=inspect(model,full=True)
    mapping=np.memmap(model,dtype="u1",mode="r")
    rng=np.random.default_rng(700)
    functions=[]
    for version in ("1","2"):
        os.environ["FORGE_FAST"]=version
        fn=library().check_projection
        fn.argtypes=[c.POINTER(Matrix),c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int]
        fn.restype=None
        functions.append(fn)
    rows=[]
    for name in ("blk.0.ffn_gate.weight","blk.0.ffn_down.weight","output.weight"):
        (n,out),kind,offset,span=table[name]
        stride=n//256*BLOCKS[kind][1]
        assert n%256==0 and stride*out<=span
        mat=Matrix(mapping.ctypes.data+offset,kind,stride)
        for count in ((1,) if name=="output.weight" else (1,16)):
            x=rng.normal(size=(count,n)).astype("f")
            buf=np.empty(count*(n//256)*292,"u1")
            y=np.empty((2,count,out),"f")
            def run(v):
                start=perf_counter_ns()
                functions[v](c.byref(mat),x.ctypes.data,y[v].ctypes.data,buf.ctypes.data,n,out,count)
                return (perf_counter_ns()-start)/1e6
            run(0)
            run(1)
            np.testing.assert_array_equal(y[0],y[1])
            pairs=[]
            for i in range(12):
                times=[0,0]
                for v in ((0,1) if i%2==0 else (1,0)):
                    times[v]=run(v)
                pairs.append(times)
            row=dict(matrix=name,tokens=count,verified=True,
                     baseline_ms=median(p[0] for p in pairs),candidate_ms=median(p[1] for p in pairs),
                     paired_speed_ratio=median(a/b for a,b in pairs),wins=sum(b<a for a,b in pairs))
            print(row,flush=True)
            rows.append(dict(**row,pairs_ms=pairs))
    path=ROOT/f"benchmark/results/avx2-{time_ns()}.json"
    path.write_text(json.dumps(rows,indent=2))
    print(path)


if __name__=="__main__":
    main()
