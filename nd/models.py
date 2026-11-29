import numpy as np
import keras
from keras import layers as L, ops as O
from .ciphers import PERM


class Position(L.Layer):
    def build(self, shape):
        self.position = self.add_weight(shape=(1,16,shape[-1]), initializer='zeros', name='position')
    def call(self,x):
        return x+self.position


def graph(cipher, kind='cipher'):
    i = np.arange(16)
    if cipher == 'speck':
        p = np.stack([(i+s)%16 for s in (2,-2,7,-7)])
    else:
        p = np.stack([np.argsort(PERM[k::4]//4) for k in range(4)])
    if kind == 'random':
        q = np.random.default_rng(1701).permutation(16)
        p = np.argsort(q)[p[:,q]]
    elif kind == 'local':
        p = np.stack([(i+s)%16 for s in (1,-1,2,-2)])
    return p


class RelationMix(L.Layer):
    def __init__(self, indices, **kwargs):
        super().__init__(**kwargs)
        self.indices = np.asarray(indices, dtype=np.int32)
    def build(self,shape):
        self.weight = self.add_weight(shape=(len(self.indices)+1,shape[-1]), initializer='glorot_uniform', name='relation_weights')
    def call(self,x):
        out=x*self.weight[0]
        for i,p in enumerate(self.indices):
            out=out+O.take(x,p,axis=1)*self.weight[i+1]
        return out


def norm_relu(x):
    return L.Activation('relu')(L.BatchNormalization()(x))


def gohr(channels, depth=10, filters=32, dense=64, separable=False, cipher=None):
    raw = keras.Input((16,channels),dtype='uint8')
    reg = keras.regularizers.l2(1e-5)
    v = O.cast(raw, 'float32') if cipher is None else pair_representation(cipher, raw)
    x=norm_relu(L.Conv1D(filters,1,kernel_regularizer=reg)(v))
    conv=L.SeparableConv1D if separable else L.Conv1D
    for _ in range(depth):
        z=x
        for _ in range(2):
            kwargs={'depthwise_regularizer':reg,'pointwise_regularizer':reg} if separable else {'kernel_regularizer':reg}
            z=norm_relu(conv(filters,3,padding='same',**kwargs)(z))
        x=L.Add()([x,z])
    x=L.Flatten()(x)
    for _ in range(2):
        x=norm_relu(L.Dense(dense,kernel_regularizer=reg)(x))
    y=L.Dense(1,activation='sigmoid',dtype='float32',kernel_regularizer=reg)(x)
    return keras.Model(raw,y)


def dbitnet(cipher,channels):
    raw=keras.Input((16,channels),dtype='uint8')
    z=O.cast(raw,'float32')
    if cipher=='speck':
        z=L.Flatten()(L.Permute((2,1))(z))
    else:
        half=channels//2
        z=L.Concatenate()([L.Flatten()(z[:,:,:half]),L.Flatten()(z[:,:,half:])])
    size=16*channels
    x=L.Reshape((size,1))(2*z-1)
    filters=32
    while size>=8:
        dilation=size//2-1
        x=L.Conv1D(filters,2,padding='valid',dilation_rate=dilation,activation='relu')(x)
        x=L.BatchNormalization()(x)
        v=L.Conv1D(filters,2,padding='causal',activation='relu')(x)
        x=L.BatchNormalization()(L.Add()([x,v]))
        filters+=16;size//=2
    x=L.Flatten()(x)
    reg=keras.regularizers.l2(1e-5)
    for h in (256,256,64):
        x=norm_relu(L.Dense(h,kernel_regularizer=reg)(x))
    y=L.Dense(1,activation='sigmoid',dtype='float32',kernel_regularizer=reg)(x)
    return keras.Model(raw,y)


def evaluator(cipher, conditioned=True):
    lanes=2 if cipher=='speck' else 4
    raw=keras.Input((16,2*lanes),dtype='uint8',name='pair')
    delta=keras.Input((16,lanes),dtype='uint8',name='difference')
    a,b=O.cast(raw[:,:,:lanes],'float32'),O.cast(raw[:,:,lanes:],'float32')
    d=O.cast(delta,'float32')
    if not conditioned:
        d=O.zeros_like(d)
    x=L.Concatenate()([a,b,O.abs(a-b),d])
    cond=L.Flatten()(d)
    cond=L.Dense(32,activation='swish')(cond)
    x=Position()(norm_relu(L.Conv1D(32,1,use_bias=False)(x)))
    for _ in range(3):
        z=L.BatchNormalization()(x)
        branches=[L.DepthwiseConv1D(k,padding='same',use_bias=False)(z) for k in (3,7,15)]
        z=L.Concatenate()(branches)
        z=L.Conv1D(32,1,activation='swish')(z)
        film=L.Dense(64,kernel_initializer='glorot_uniform',bias_initializer='zeros')(cond)
        scale,shift=O.split(film,2,axis=-1)
        z=z*(1+O.expand_dims(scale,1))+O.expand_dims(shift,1)
        z=L.Conv1D(32,1,use_bias=False)(z)
        x=L.Add()([x,z])
    x=L.Flatten()(L.BatchNormalization()(x))
    x=L.Dense(32,activation='swish')(x)
    y=L.Dense(1,activation='sigmoid',dtype='float32')(x)
    return keras.Model([raw,delta],y)


def aligned_view(cipher, a):
    if cipher == 'speck':
        return O.take(O.abs(a[:, :, :1] - a[:, :, 1:2]),
                      (np.arange(16) + 2) % 16, axis=1)
    return O.reshape(O.take(O.reshape(a, (-1, 64)), PERM, axis=1), (-1, 16, 4))


def pair_representation(cipher, raw):
    lanes = 2 if cipher == 'speck' else 4
    v = O.cast(raw, 'float32')
    a, b = v[:, :, :lanes], v[:, :, lanes:]
    u, w = aligned_view(cipher, a), aligned_view(cipher, b)
    return L.Concatenate()([v, O.abs(a-b), u, w, O.abs(u-w)])


def partial_difference(cipher, rounds, a, b):
    import numpy as np
    from keras import ops as O
    from .ciphers import INV, SBOX
    from .data import bits, permute
    a, b = O.cast(a, "float32"), O.cast(b, "float32")

    if cipher == 'speck':
        powers = O.convert_to_tensor(2 ** np.arange(16), dtype='int32')
        def subtract(x):
            left = O.sum(O.cast(x[:, :, 0], 'int32') * powers, axis=1)
            right = O.sum(O.cast(aligned_view(cipher, x)[:, :, 0], 'int32') * powers, axis=1)
            return O.mod(left - right, 65536)
        d = O.bitwise_xor(subtract(a), subtract(b))
        shifts = O.convert_to_tensor((np.arange(16) - 7) % 16, dtype='int32')
        return O.cast(O.mod(O.right_shift(d[:, None], shifts), 2)[:, :, None], 'float32')

    rc = 0
    for _ in range(rounds):
        rc = ((rc << 1) & 63) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1)
    mask = (1 << 63) | sum(((rc >> j) & 1) << (4*j+3) for j in range(6))
    mask_bits = bits(cipher, permute(np.array([mask], dtype=np.uint64), INV))
    mask_bits = O.convert_to_tensor(mask_bits, dtype='int32')
    powers = O.convert_to_tensor([1, 2, 4, 8], dtype='int32')
    inv = O.convert_to_tensor(np.argsort(SBOX), dtype='int32')

    def undo(x):
        z = O.bitwise_xor(O.cast(aligned_view(cipher, x), 'int32'), mask_bits)
        return O.take(inv, O.sum(z * powers, axis=-1))
    d = O.bitwise_xor(undo(a), undo(b))
    return O.cast(O.mod(O.right_shift(d[:, :, None], O.arange(4, dtype='int32')), 2), 'float32')


def fused_aligned(cipher, channels, variant, rounds):
    lanes = 2 if cipher == 'speck' else 4
    if channels != 2*lanes:
        raise ValueError('Expected a raw ciphertext pair.')
    raw = keras.Input((16, channels), dtype='uint8')
    v = O.cast(raw, 'float32')
    a, b = v[:, :, :lanes], v[:, :, lanes:]
    parts = [v, O.abs(a-b)]
    if variant.startswith('fused_aligned'):
        u, w = aligned_view(cipher, a), aligned_view(cipher, b)
        parts.extend([u, w, O.abs(u-w)])
    if variant == 'fused_aligned_pd':
        d = L.Lambda(lambda ab: partial_difference(cipher, rounds, ab[0], ab[1]), output_shape=(16, 1 if cipher == 'speck' else 4), dtype='float32')([a,b])
        parts.append(d)
    if variant == 'fused_aligned_matched':
        # Same input width, but duplicate ciphertext channels instead of the linear view.
        parts = [v, O.abs(a-b), a[:,:,:1] if cipher=='speck' else a, b[:,:,:1] if cipher=='speck' else b,
                 O.abs(a[:,:,:1]-b[:,:,:1]) if cipher=='speck' else O.abs(a-b)]
    x = Position()(norm_relu(L.Conv1D(24, 1, use_bias=False)(L.Concatenate()(parts))))
    kind = {'fused_aligned_local':'local','fused_aligned_random':'random'}.get(variant,'cipher')
    indices = graph(cipher, kind)
    for _ in range(4):
        z = L.BatchNormalization()(x)
        local = L.DepthwiseConv1D(3, padding='same', use_bias=False)(z)
        first = RelationMix(indices[:2])(z)
        second = RelationMix(indices[2:])(z)
        if variant == 'separated':
            branches = [L.Conv1D(n, 1, use_bias=False)(v)
                        for n, v in zip((8, 12, 12), (local, first, second))]
            z = L.Activation('swish')(L.Concatenate()(branches))
        else:
            z = L.Add()([local, first, second])
            z = L.Conv1D(32, 1, activation='swish', use_bias=False)(z)
        z = L.Conv1D(24, 1, use_bias=False)(z)
        x = L.Add()([x, z])
    x = L.BatchNormalization()(x)
    x = L.Conv1D(8, 1, activation='swish')(x)
    x = L.Dense(48, activation='relu')(L.Flatten()(x))
    return keras.Model(raw, L.Dense(1, activation='sigmoid', dtype='float32')(x))


def build(cipher, channels, variant, rounds=5):
    if variant in ('fused', 'separated', 'fused_aligned', 'fused_aligned_local', 'fused_aligned_random', 'fused_aligned_matched', 'fused_aligned_pd'):
        return fused_aligned(cipher, channels, variant, rounds)

    if variant=='dbitnet': return dbitnet(cipher,channels)
    if variant=='gohr10': return gohr(channels,10)
    if variant=='gohr10_aligned': return gohr(channels,10,cipher=cipher)
    if variant=='gohr1_aligned': return gohr(channels,1,cipher=cipher)
    if variant=='gohr1': return gohr(channels,1)
    if variant=='gohr_ds': return gohr(channels,10,separable=True)
    if variant=='gohr_match':
        target=fused_aligned(cipher,channels,'fused_aligned',rounds).count_params()
        choices=[]
        for f in (8,12,16,20,24,28,32):
            for h in (16,24,32,48,64):
                for depth in (1,2,3):
                    p=(channels+1)*f+4*f+depth*2*(3*f*f+5*f)+(16*f+1)*h+4*h+(h+1)*h+4*h+h+1
                    choices.append((abs(p-target),depth,f,h))
        _,d,f,h=min(choices)
        return gohr(channels,d,f,h)
    raise ValueError(f'Unknown model: {variant}')


def complexity(model):
    mac=0
    for layer in model.layers:
        shape=layer.output.shape if not isinstance(layer.output,list) else None
        if isinstance(layer,L.Dense):
            mac+=int(layer.kernel.shape[0])*int(layer.kernel.shape[1])
        elif isinstance(layer,L.SeparableConv1D):
            mac+=int(shape[1])*(int(np.prod(layer.depthwise_kernel.shape))+int(np.prod(layer.pointwise_kernel.shape)))
        elif isinstance(layer,(L.Conv1D,L.DepthwiseConv1D)):
            mac+=int(shape[1])*int(np.prod(layer.kernel.shape))
        elif isinstance(layer,RelationMix):
            mac+=int(shape[1])*int(shape[-1])*(len(layer.indices)+1)
    return dict(params=model.count_params(),trainable=sum(int(np.prod(w.shape)) for w in model.trainable_weights),macs=mac)
