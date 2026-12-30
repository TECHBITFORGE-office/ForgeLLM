"""Compare SIMD paths with independent NumPy unpacking on randomized blocks."""
import ctypes as c
import unittest
import numpy as np
from unittest.mock import patch
from backends.native import Matrix, library, BLOCKS


def unpack(block, kind):
    # Decode one block with scalar indexing for an implementation independent
    # of the native vector operations. GGUF little-endian half scale fields.
    def half(i):
        return float(block[i:i+2].view("<f2")[0])
    b = block.astype(int)
    y = []
    for i in range(256):
        g,k = divmod(i,32)
        if kind in (12,13):
            scales = b[4:16]
            s = scales[g]%64 if g<4 else scales[g+4]%16+16*(scales[g-4]//64)
            m = scales[g+4]%64 if g<4 else scales[g+4]//16+16*(scales[g]//64)
            code = b[len(b)-128+32*(g//2)+k]//(16**(g%2))%16
            if kind==13:
                code += 16*(b[16+k]//(2**g)%2)
            y.append(half(0)*s*code-half(2)*m)
        elif kind==14:
            lo = b[64*(i//128)+i%64]//(16**((i//64)%2))%16
            hi = b[128+32*(i//128)+k]//(4**(g%4))%4
            y.append(half(208)*int(block[192:].view("i1")[i//16])*(lo+16*hi-32))
        elif kind==11:
            j = i//16
            sc = b[96+j%8]//(16**(j//8))%16+16*(b[104+j%4]//(4**(j//4))%4)-32
            code = b[32+32*(i//128)+k]//(4**(g%4))%4
            y.append(half(108)*sc*(code-4*(1-b[k]//(2**g)%2)))
    return np.array(y,dtype="f")


class Packed(unittest.TestCase):
    def test_avx2_tile(self):
        # Exercise the actual 1536 and 8960 widths and a one-block edge.
        with patch.dict("os.environ",FORGE_FAST="2"):
            fn = library().check_tile
        fn.argtypes = [c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
        fn.restype = None
        rng = np.random.default_rng(93)
        for blocks in (1,6,35):
            for _ in range(12):
                weights = rng.integers(0,256,(blocks,144),dtype=np.uint8)
                weights[:,:4] = rng.uniform(0,.02,(blocks,2)).astype("<f2").view("u1")
                x = rng.normal(size=(4,blocks*256)).astype("f")
                x[0] = 0
                x[1,:2] = [10,-10]
                packed = np.empty((4,blocks,292),dtype="u1")
                out = np.empty(8,dtype="f")
                fn(weights.ctypes.data,x.ctypes.data,blocks,out.ctypes.data,packed.ctypes.data)
                np.testing.assert_array_equal(out[:4],out[4:])
                self.assertEqual(out[0],0.)
                # Check byte packing separately from the dot products,
                # including the first maximum's sign on tied values.
                active = x[1:].reshape(-1,256)
                maxima = active[np.arange(len(active)),np.abs(active).argmax(axis=1)]
                expected = np.rint(active*(np.float32(-127)/maxima[:,None])).astype("i1")
                actual = packed[1:,:,4:260].view("i1").reshape(-1,256)
                np.testing.assert_array_equal(actual,expected)

    def test_q2_q4_0(self):
        fn = library().check_row
        fn.argtypes = [c.POINTER(Matrix),c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
        fn.restype = c.c_float
        # Known uniform rows exercise both zero-point conventions.
        for kind in (10,2):
            block = np.zeros(BLOCKS[kind][1]*256//BLOCKS[kind][0],dtype="u1")
            if kind==10:
                block[:16] = 0x12
                block[16:80] = 0xAA
                block[80:] = np.array([1.,1.],dtype="<f2").view("u1")
            else:
                for offset in range(0,len(block),18):
                    block[offset:offset+2] = np.array([1.],dtype="<f2").view("u1")
                    block[offset+2:offset+18] = 0xBB
            row = Matrix(block.ctypes.data,kind,len(block))
            x = np.ones(256,dtype="f")
            out = np.empty_like(x)
            buf = np.empty(292,dtype="u1")
            value = fn(c.byref(row),x.ctypes.data,256,out.ctypes.data,buf.ctypes.data)
            np.testing.assert_array_equal(out,3.)
            self.assertAlmostEqual(value,768.,places=3)

    def test_blocks(self):
        fn = library().check_row
        fn.argtypes = [c.POINTER(Matrix),c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
        fn.restype = c.c_float
        rng = np.random.default_rng(4)
        # Use synthetic quantization blocks and explicitly finite scales.
        for kind,start in [(12,0),(13,0),(14,208),(11,108)]:
            size = BLOCKS[kind][1]
            for _ in range(8):
                block = rng.integers(0,256,size,dtype=np.uint8)
                block[start:start+2] = np.array([.001],dtype="<f2").view("u1")
                if kind in (12,13):
                    block[2:4] = np.array([.002],dtype="<f2").view("u1")
                x = rng.normal(size=256).astype("f")
                ref = unpack(block,kind)
                inv = np.float32(-127)/x[np.abs(x).argmax()]
                expected = np.dot(ref,np.rint(x*inv)/inv)
                row = Matrix(block.ctypes.data,kind,size)
                out = np.empty_like(x)
                buf = np.empty(292,dtype="u1")
                result = fn(c.byref(row),x.ctypes.data,256,out.ctypes.data,buf.ctypes.data)
                np.testing.assert_allclose(out,ref,atol=1e-6)
                np.testing.assert_allclose(result,expected,rtol=2e-5,atol=1e-5)
