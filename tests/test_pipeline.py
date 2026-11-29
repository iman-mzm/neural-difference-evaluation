import unittest
import numpy as np
import keras
from nd.ciphers import check_vectors, encrypt, PERM, SBOX
from nd.data import candidates, pair, bits, features, inverse_zero, conditional_batch
from nd.models import build, evaluator, complexity, graph, aligned_view, partial_difference
from nd.train import compile_model, metrics


class CipherTests(unittest.TestCase):
    def test_vectors(self):
        check_vectors()

    def test_permutation(self):
        self.assertEqual(sorted(PERM.tolist()), list(range(64)))
        for cipher in ('speck','gift'):
            p=graph(cipher)
            self.assertEqual(p.shape,(4,16))
            for row in p:self.assertEqual(sorted(row.tolist()),list(range(16)))
            self.assertTrue(np.array_equal(graph(cipher,'random').shape,p.shape))

    def test_zero_key_inverse(self):
        rng=np.random.default_rng(12)
        for c,n,kw in [('speck',32,4),('gift',64,8)]:
            p=rng.bit_generator.random_raw(128)&np.uint64((1<<n)-1)
            x,_=encrypt(c,1,p,p,np.zeros((len(p),kw),np.uint16))
            self.assertTrue(np.array_equal(inverse_zero(c,x,1),p))

    def test_data(self):
        for c,n in [('speck',528),('gift',2160)]:
            d=candidates(c);self.assertEqual(len(d),n);self.assertEqual(len(np.unique(d)),n)
            a,b,y=pair(c,0,d[4],128,23)
            self.assertEqual(int(y.sum()),64)
            self.assertTrue(np.all((a^b)[y==1]==d[4]))
            self.assertTrue(np.array_equal(a,pair(c,0,d[4],128,23)[0]))
            self.assertFalse(np.array_equal(a,pair(c,0,d[4],128,24)[0]))
            for mode,m in [('raw',2),('xor',3),('rich',4)]:
                f=features(c,a,b,1,mode);self.assertEqual(f.shape,(128,16,m*(2 if c=='speck' else 4)))
            x,y=conditional_batch(c,0,d[:4],32,17)
            self.assertTrue(np.array_equal((x[0][:,:,:x[1].shape[-1]]^x[0][:,:,x[1].shape[-1]:])[y==1],x[1][y==1]))
            for row in np.unique(x[1],axis=0):
                mask=np.all(x[1]==row,axis=(1,2));self.assertEqual(int(y[mask].sum()),int(mask.sum())//2)


class ModelTests(unittest.TestCase):
    def test_gradients(self):
        for c,lanes in [('speck',2),('gift',4)]:
            d=candidates(c)[2];a,b,y=pair(c,2,d,16,123)
            for v in ('gohr10','gohr1','gohr10_aligned','gohr1_aligned','gohr_match','gohr_ds','dbitnet','separated','fused','fused_aligned','fused_aligned_local','fused_aligned_random','fused_aligned_matched','fused_aligned_pd'):
                keras.backend.clear_session()
                model=build(c,2*lanes,v);compile_model(model)
                x=features(c,a,b,2)
                loss=model.train_on_batch(x,y[:,None]);self.assertTrue(np.isfinite(loss).all())
                self.assertEqual(model.predict_on_batch(x).shape,(16,1))
            for cond in (True,False):
                keras.backend.clear_session();model=evaluator(c,cond);compile_model(model)
                x,y=conditional_batch(c,2,candidates(c)[:4],16,123)
                self.assertTrue(np.isfinite(model.train_on_batch(x,y[:,None])).all())
            g=complexity(build(c,2*lanes,'gohr10'));p=complexity(build(c,2*lanes,'separated'))
            self.assertLess(p['params'],g['params']);self.assertLess(p['macs'],g['macs'])
            g1=complexity(build(c,2*lanes,'gohr1'))
            self.assertLess(p['params'],g1['params']);self.assertLess(p['macs'],g1['macs'])
            for variant in ('fused',):
                self.assertEqual(complexity(build(c,2*lanes,variant)),p)
            self.assertEqual(g['params'],102497 if c=='speck' else 102625)

    def test_aligned_models(self):
        from keras import ops as O
        from nd.data import random_words, permute
        from nd.ciphers import INV
        rng=np.random.default_rng(71)
        for c,ch in [('speck',4),('gift',8)]:
            a,b=random_words(rng,c,128),random_words(rng,c,128)
            aa,bb=bits(c,a),bits(c,b)
            if c=='speck':
                z=(a>>np.uint64(16))^(a&np.uint64(65535))
                target=((z>>np.uint64(2))|(z<<np.uint64(14)))&np.uint64(65535)
                expected=bits(c,target)[:,:,1:2]
            else:
                expected=bits(c,permute(a,INV))
            np.testing.assert_array_equal(O.convert_to_numpy(aligned_view(c,O.cast(aa,'float32'))),expected)
            for r in (1,5,7):
                target=bits(c,inverse_zero(c,a,r)^inverse_zero(c,b,r))
                if c=='speck':target=target[:,:,:1]
                got=O.convert_to_numpy(partial_difference(c,r,O.convert_to_tensor(aa),O.convert_to_tensor(bb)))
                np.testing.assert_array_equal(got,target)
            info=complexity(build(c,ch,'fused_aligned'))
            self.assertEqual(info['params'],14625 if c=='speck' else 14985)
            self.assertEqual(info['macs'],124848 if c=='speck' else 130608)
            for v in ('fused_aligned_local','fused_aligned_random','fused_aligned_matched'):
                self.assertEqual(info,complexity(build(c,ch,v)))

    def test_metrics(self):
        m=metrics(np.array([0,0,1,1]),np.array([0.1,0.9,0.8,0.2]));self.assertEqual(m['accuracy'],.5)
        self.assertGreater(m['bce'],0)


if __name__=='__main__':unittest.main()
