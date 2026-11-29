from itertools import combinations
import numpy as np
from .ciphers import BITS, PERM, INV, SBOX, encrypt


def candidates(cipher):
    n = BITS[cipher]
    values = {sum(1 << i for i in c) for w in (1, 2) for c in combinations(range(n), w)}
    if cipher == 'gift':
        values.update(v << (4*i) for i in range(16) for v in range(1, 16))
    return np.array(sorted(values), dtype=np.uint64)


def reference_panel(cipher, rounds):
    if cipher == 'speck':
        return [0x00400000]
    if rounds <= 2:
        return [0xa]
    if rounds == 3:
        return [0xa, 0x0044000000110000]
    if rounds >= 8:
        return [0xe0000, 0xe00, 0xc000000000, 0xc00000]
    values = [0xa, 0xe, 0xe00, 0xc00000, 0xe0000, 0xc000000000]
    if rounds in (4, 6):
        values.append(0x0044000000110000)
    return values


def fixed_reference(cipher, rounds):
    if cipher == 'speck':
        return 0x00400000
    return {4: 0xc000000000, 5: 0xe, 6: 0xc00000, 7: 0xe00}.get(rounds, 0xe0000 if rounds >= 8 else 0xa)


def hex_diff(cipher, d):
    return f'0x{int(d):0{BITS[cipher]//4}x}'


def random_words(rng, cipher, n):
    return rng.bit_generator.random_raw(n) & np.uint64((1 << BITS[cipher])-1)


def pair(cipher, rounds, diff, n, seed, positive=False):
    rng = np.random.default_rng(seed)
    d = np.broadcast_to(np.asarray(diff, dtype=np.uint64), (n,))
    y = np.ones(n, dtype=np.uint8) if positive else (np.arange(n, dtype=np.uint8) % 2)
    if not positive:
        rng.shuffle(y)
    p = random_words(rng, cipher, n)
    q = random_words(rng, cipher, n)
    q = np.where(y != 0, p ^ d, q)
    keys = rng.integers(0, 65536, (n, 4 if cipher == 'speck' else 8), dtype=np.uint16)
    a, b = encrypt(cipher, rounds, p, q, keys)
    return a, b, y


def bits(cipher, words):
    # Sixteen positions, two SPECK word lanes or four GIFT nibble lanes.
    if cipher == 'speck':
        shifts = np.stack([np.arange(16)+16, np.arange(16)], axis=1)
    else:
        shifts = np.arange(64).reshape(16, 4)
    return ((words[:, None, None] >> shifts.astype(np.uint64)) & np.uint64(1)).astype(np.uint8)


def permute(x, p):
    out = np.zeros_like(x)
    for i,j in enumerate(p):
        out |= ((x >> np.uint64(i)) & np.uint64(1)) << np.uint64(j)
    return out


def inverse_zero(cipher, x, rounds):
    if cipher == 'speck':
        l, r = (x >> np.uint64(16)), x & np.uint64(65535)
        v = l ^ r
        r = ((v >> np.uint64(2)) | (v << np.uint64(14))) & np.uint64(65535)
        v = (l-r) & np.uint64(65535)
        l = ((v << np.uint64(7)) | (v >> np.uint64(9))) & np.uint64(65535)
        return (l << np.uint64(16)) | r
    rc = 0
    for _ in range(rounds):
        rc = ((rc << 1) & 63) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1)
    mask = (1 << 63) | sum(((rc >> j)&1) << (4*j+3) for j in range(6))
    z = permute(x ^ np.uint64(mask), INV)
    inv_s = np.argsort(SBOX).astype(np.uint64)
    out = np.zeros_like(z)
    for j in range(16):
        out |= inv_s[((z >> np.uint64(4*j)) & np.uint64(15)).astype(np.intp)] << np.uint64(4*j)
    return out


def features(cipher, a, b, rounds, mode='raw'):
    x, z = bits(cipher, a), bits(cipher, b)
    parts = [x, z]
    if mode in ('xor', 'rich'):
        parts.append(x ^ z)
    if mode == 'rich':
        parts.append(bits(cipher, inverse_zero(cipher, a, rounds) ^ inverse_zero(cipher, b, rounds)))
    return np.concatenate(parts, axis=-1)


def make_dataset(cipher, rounds, diff, n, seed, mode='raw', chunk=65536):
    width = (2 if cipher == 'speck' else 4) * {'raw':2,'xor':3,'rich':4}[mode]
    x = np.empty((n, 16, width), dtype=np.uint8)
    y = np.empty(n, dtype=np.uint8)
    for start in range(0, n, chunk):
        count = min(chunk, n-start)
        a,b,v = pair(cipher, rounds, diff, count, [seed,start])
        x[start:start+count] = features(cipher,a,b,rounds,mode)
        y[start:start+count] = v
    return x,y


def conditional_batch(cipher, rounds, diffs, n, seed, start=0, mode='raw'):
    # Each candidate receives exactly two opposite labels per consecutive pair of rows.
    rng = np.random.default_rng([seed,start,42])
    order = np.random.default_rng([seed,12]).permutation(len(diffs))
    idx = order[(np.arange(n//2)+start//2)%len(diffs)]
    d = np.repeat(diffs[idx],2)
    y = np.tile([0,1], n//2).astype(np.uint8)
    sh = rng.permutation(n)
    d,y = d[sh],y[sh]
    p = random_words(rng,cipher,n)
    q = np.where(y != 0,p^d,random_words(rng,cipher,n))
    keys = rng.integers(0,65536,(n,4 if cipher=='speck' else 8),dtype=np.uint16)
    a,b = encrypt(cipher,rounds,p,q,keys)
    return [features(cipher,a,b,rounds,mode),bits(cipher,d)],y
