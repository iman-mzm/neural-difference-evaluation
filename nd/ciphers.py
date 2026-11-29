from pathlib import Path
import ctypes as ct
import subprocess
import numpy as np

BITS = {'speck': 32, 'gift': 64}
ROUNDS = {'speck': 22, 'gift': 28}
SBOX = np.array([1,10,4,12,6,15,3,9,2,13,11,7,5,0,8,14], dtype=np.uint64)
PERM = np.array([4*(j//4+4*((k-j%4)%4))+k for j in range(16) for k in range(4)])
INV = np.argsort(PERM)


def library():
    src = Path(__file__).with_name('cipher.c')
    so = src.with_suffix('.so')
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(['cc', '-O3', '-std=c99', '-shared', '-fPIC', str(src), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    ptr = np.ctypeslib.ndpointer(flags='C_CONTIGUOUS')
    lib.encrypt_pairs.argtypes = [ct.c_int, ct.c_int, ct.c_size_t, ptr, ptr, ptr, ptr, ptr]
    lib.encrypt_pairs.restype = None
    return lib


_LIB = None


def encrypt(cipher, rounds, a, b, keys):
    global _LIB
    if _LIB is None:
        _LIB = library()
    a = np.ascontiguousarray(a, dtype=np.uint64)
    b = np.ascontiguousarray(b, dtype=np.uint64)
    keys = np.ascontiguousarray(keys, dtype=np.uint16)
    if cipher not in BITS or not 0 <= rounds <= ROUNDS[cipher]:
        raise ValueError('Invalid cipher or round count')
    if a.ndim != 1 or b.shape != a.shape or keys.shape != (len(a), 4 if cipher == 'speck' else 8):
        raise ValueError('Invalid plaintext/key shapes')
    c, d = np.empty_like(a), np.empty_like(b)
    _LIB.encrypt_pairs(cipher == 'gift', rounds, len(a), a, b, keys, c, d)
    return c, d


def vector(cipher, rounds, p, key):
    words = [(key >> (16*i)) & 65535 for i in range(4 if cipher == 'speck' else 8)]
    return int(encrypt(cipher, rounds, [p], [p], [words])[0][0])


def check_vectors():
    assert vector('speck',22,0x6574694c,0x1918111009080100) == 0xa86842f2
    assert vector('gift',28,0,0) == 0xf62bc3ef34f775ac
    assert vector('gift',1,0xfedcba9876543210,0xfedcba9876543210fedcba9876543210) == 0xc50769e88d7392a7
    assert vector('gift',28,0xfedcba9876543210,0xfedcba9876543210fedcba9876543210) == 0xc1b71f66160ff587


if __name__ == '__main__':
    check_vectors()
    print('Known-answer tests passed.')
