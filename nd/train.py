import csv
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import keras
from scipy.stats import binomtest, norm, t
from sklearn.metrics import roc_auc_score
from .data import make_dataset, conditional_batch, pair, features, bits, hex_diff
from .models import build, evaluator, complexity


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows: return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    cols=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def reset(seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)


def compile_model(model, jit=False):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),loss='mse',
                  metrics=[keras.metrics.BinaryAccuracy(name='accuracy')],jit_compile=jit)


def predict(model, x, batch):
    return model.predict(x,batch_size=batch,verbose=0).reshape(-1).astype(np.float64)


def wilson(k,n):
    p=k/n;z=norm.ppf(.975);den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-radius),float(center+radius)


def metrics(y,p):
    y=y.reshape(-1);pred=p>=.5
    k=int(np.count_nonzero(pred==y));n=len(y);lo,hi=wilson(k,n)
    q=np.clip(p,1e-7,1-1e-7)
    return dict(n=n,correct=k,accuracy=k/n,ci_low=lo,ci_high=hi,
                mse=float(np.mean((p-y)**2)),bce=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                auc=float(roc_auc_score(y,p)),p_chance=float(binomtest(k,n,.5,alternative='greater').pvalue))


def seed_for(seed, split):
    return seed*100+split


def fit_fixed(model,x,y,vx,vy,epochs,batch,path,jit):
    compile_model(model,jit)
    callbacks=[keras.callbacks.ModelCheckpoint(str(path/'best.weights.h5'),monitor='val_loss',save_best_only=True,save_weights_only=True),
        keras.callbacks.CSVLogger(str(path/'history.csv')),
        keras.callbacks.LearningRateScheduler(lambda epoch: .0001+(.001-.0001)*(9-epoch%10)/9)]
    start=time.perf_counter()
    hist=model.fit(x,y,validation_data=(vx,vy),batch_size=batch,epochs=epochs,shuffle=True,callbacks=callbacks,verbose=2)
    elapsed=time.perf_counter()-start
    model.load_weights(str(path/'best.weights.h5'))
    return elapsed,int(np.argmin(hist.history['val_loss']))+1


def run_specialist(root,cipher,rounds,diff,variant,mode,seed,cfg,kind='run'):
    d=hex_diff(cipher,diff)
    path=Path(root)/'models'/kind/cipher/f'r{rounds:02d}'/d/f'{variant}_{mode}'/str(seed)
    if (path/'result.json').exists(): return json.loads((path/'result.json').read_text())
    path.mkdir(parents=True,exist_ok=True)
    reset(seed)
    n,v,tst,epochs=cfg['train'],cfg['val'],cfg['test'],cfg['epochs']
    batch=cfg['batch'];start=time.perf_counter()
    x,y=make_dataset(cipher,rounds,diff,n,seed_for(seed,1),mode)
    vx,vy=make_dataset(cipher,rounds,diff,v,seed_for(seed,2),mode)
    generation=time.perf_counter()-start
    model=build(cipher,x.shape[-1],variant,rounds)
    profile=complexity(model)
    with (path/'model.txt').open('w') as f:model.summary(print_fn=lambda s:f.write(s+'\n'))
    fit,ep=fit_fixed(model,x,y,vx,vy,epochs,batch,path,cfg['jit'])
    vp=predict(model,vx,batch);vm=metrics(vy,vp)
    del x,y,vx,vy,vp
    start=time.perf_counter()
    tx,ty=make_dataset(cipher,rounds,diff,tst,seed_for(seed,3),mode)
    test_generation=time.perf_counter()-start
    _=predict(model,tx[:min(batch,tst)],batch)
    start=time.perf_counter();p=predict(model,tx,batch);infer=time.perf_counter()-start
    tm=metrics(ty,p)
    digest=hashlib.sha256(memoryview(tx))
    digest.update(memoryview(ty))
    np.savez_compressed(path/'predictions.npz',labels=ty,probabilities=p.astype(np.float32))
    record=dict(cipher=cipher,rounds=rounds,diff=d,variant=variant,features=mode,seed=seed,kind=kind,
        train_samples=n,val_samples=v,test_samples=tst,epochs=epochs,presentations=n*epochs,
        optimizer_steps=int(np.ceil(n/batch))*epochs,best_epoch=ep,encryptions=2*(n+v+tst),
        generation_s=generation,training_s=fit,test_generation_s=test_generation,inference_s=infer,
        inference_pairs_s=tst/infer,validation_accuracy=vm['accuracy'],validation_mse=vm['mse'],
        prediction_file=str((path/'predictions.npz').relative_to(root)),test_hash=digest.hexdigest(),**profile,**tm)
    write_json(path/'result.json',record)
    print(cipher,rounds,d,variant,mode,seed,tm['accuracy'],flush=True)
    return record


def score(model,cipher,rounds,diffs,n,seed,batch):
    rows=[]
    for start in range(0,len(diffs),8):
        group=diffs[start:start+8]
        xx,dd,yy=[],[],[]
        for d in group:
            a,b,y=pair(cipher,rounds,d,n,seed)
            xx.append(features(cipher,a,b,rounds));yy.append(y)
            dd.append(bits(cipher,np.full(n,d,dtype=np.uint64)))
        pp=predict(model,[np.concatenate(xx),np.concatenate(dd)],batch).reshape(len(group),n)
        for d,y,p in zip(group,yy,pp):
            mse=float(np.mean((p-y)**2))
            rows.append(dict(diff=hex_diff(cipher,d),reward=1-4*mse,accuracy=float(np.mean((p>=.5)==y)),mse=mse))
    return sorted(rows,key=lambda r:(-r['reward'],r['diff']))


def eval_train(model,cipher,rounds,diffs,exposure,batch,seed,stage,passes=1,window=16):
    total=len(diffs)*exposure
    rng=np.random.default_rng([seed,99])
    for start in range(0,total,batch*window):
        size=min(batch*window,total-start)
        x,y=conditional_batch(cipher,rounds,diffs,size,seed,start)
        for _ in range(passes):
            order=rng.permutation(size)
            for j in range(0,size,batch):
                ix=order[j:j+batch]
                model.train_on_batch([a[ix] for a in x],y[ix,None])
        if start%(batch*window*16)==0:
            print(cipher,rounds,stage,start,total,flush=True)
    return total


def statistical(cipher,rounds,diffs,n,seed,method):
    rows=[]
    for d in diffs:
        a,b,_=pair(cipher,rounds,d,n,seed,positive=True)
        z=a^b
        if method=='bias':
            value=float(np.abs(bits(cipher,z).mean(axis=0)-.5).mean())
        else:
            counts=np.unique(z,return_counts=True)[1].astype(np.float64)
            value=float(np.sum(counts*np.log2(counts))/n)
        rows.append(dict(diff=hex_diff(cipher,d),score=value))
    return sorted(rows,key=lambda r:(-r['score'],r['diff']))


def run_statistical(root,cipher,rounds,diffs,cfg,method):
    path=Path(root)/'statistics'/cipher/f'r{rounds:02d}'/method
    if (path/'result.json').exists():return json.loads((path/'result.json').read_text())
    start=time.perf_counter()
    initial=statistical(cipher,rounds,diffs,cfg['score'],741000+rounds,method)
    top=np.array([int(r['diff'],16) for r in initial[:cfg['shortlist']]],dtype=np.uint64)
    fine=statistical(cipher,rounds,top,cfg['refine_score'],742000+rounds,method)
    rank=fine+initial[len(top):]
    for i,r in enumerate(rank):r.update(rank=i+1,stage='refine' if i<len(top) else 'screen')
    elapsed=time.perf_counter()-start
    write_csv(path/'screen.csv',initial);write_csv(path/'ranking.csv',rank)
    total=len(diffs)*cfg['score']+len(top)*cfg['refine_score']
    record=dict(method=method,selected=rank[0]['diff'],seconds=elapsed,positive_pairs=total,encryptions=2*total,
                rank_file=str((path/'ranking.csv').relative_to(root)))
    write_json(path/'result.json',record);return record


def run_evaluator(root,cipher,rounds,diffs,seed,cfg,conditioned=True):
    name='conditional' if conditioned else 'unconditioned'
    path=Path(root)/'ranking'/cipher/f'r{rounds:02d}'/name/str(seed)
    if (path/'result.json').exists(): return json.loads((path/'result.json').read_text())
    path.mkdir(parents=True,exist_ok=True);reset(seed)
    model=evaluator(cipher,conditioned);compile_model(model,cfg['jit'])
    batch=cfg['batch'];passes=cfg.get('eval_passes',1);trained=0;timing={};start=time.perf_counter()
    first=eval_train(model,cipher,rounds,diffs,cfg['exposure'],batch,seed_for(seed,11),'screen',passes)
    timing['training_screen_s']=time.perf_counter()-start;trained+=first
    model.save_weights(str(path/'screen.weights.h5'))
    start=time.perf_counter()
    initial=score(model,cipher,rounds,diffs,cfg['score'],seed_for(seed,12),batch)
    timing['scoring_screen_s']=time.perf_counter()-start
    write_csv(path/'screen.csv',initial)
    shortlist=np.array([int(row['diff'],16) for row in initial[:cfg['shortlist']]],dtype=np.uint64)
    start=time.perf_counter()
    second=eval_train(model,cipher,rounds,shortlist,cfg['refine_exposure'],batch,seed_for(seed,13),'refine',passes)
    timing['training_refine_s']=time.perf_counter()-start;trained+=second
    model.save_weights(str(path/'best.weights.h5'))
    start=time.perf_counter();fine=score(model,cipher,rounds,shortlist,cfg['refine_score'],seed_for(seed,14),batch)
    timing['scoring_refine_s']=time.perf_counter()-start
    write_csv(path/'refine.csv',fine)
    confirm_n=cfg.get('confirm_score',0)
    finalists=np.array([int(row['diff'],16) for row in fine[:min(8,len(fine))]],dtype=np.uint64)
    confirmed=[]
    if confirm_n:
        start=time.perf_counter()
        confirmed=score(model,cipher,rounds,finalists,confirm_n,seed_for(seed,16),batch)
        timing['scoring_confirm_s']=time.perf_counter()-start
        write_csv(path/'confirm.csv',confirmed)
        lookup={r['diff']:r for r in fine}
        for row in confirmed:
            old=lookup[row['diff']]
            for k in ('reward','accuracy','mse'):
                row[k]=(old[k]*cfg['refine_score']+row[k]*confirm_n)/(cfg['refine_score']+confirm_n)
        confirmed.sort(key=lambda r:(-r['reward'],r['diff']))
    rank=confirmed+fine[len(confirmed):]+initial[len(shortlist):]
    # Stage-specific scores are not globally calibrated.
    for i,r in enumerate(rank):r.update(rank=i+1,stage='confirm' if i<len(confirmed) else ('refine' if i<len(fine) else 'screen'))
    write_csv(path/'ranking.csv',rank)
    evaluated=len(diffs)*cfg['score']+len(shortlist)*cfg['refine_score']+len(confirmed)*confirm_n
    record=dict(cipher=cipher,rounds=rounds,seed=seed,conditioned=conditioned,candidates=len(diffs),
        selected=rank[0]['diff'],training_samples=trained,screen_training_samples=first,refine_training_samples=second,
        score_samples=evaluated,training_presentations=trained*passes,eval_passes=passes,optimizer_steps=passes*(int(np.ceil(first/batch))+int(np.ceil(second/batch))),confirmation_pairs=len(confirmed)*confirm_n,encryptions=2*(trained+evaluated),seconds=sum(timing.values()),
        params=model.count_params(),rank_file=str((path/'ranking.csv').relative_to(root)),**timing)
    write_json(path/'result.json',record)
    return record


def heldout(root,cipher,rounds,diffs,seed,cfg):
    path=Path(root)/'heldout'/cipher/f'r{rounds:02d}'
    if (path/'result.json').exists():return
    idx=np.random.default_rng(9182).permutation(len(diffs));n=max(1,len(diffs)//5)
    test=diffs[idx[:n]];train=diffs[idx[n:]]
    sub=root/'heldout_training';r=run_evaluator(sub,cipher,rounds,train,seed,cfg)
    reset(seed);model=evaluator(cipher);model.load_weights(str(sub/Path(r['rank_file']).parent/'best.weights.h5'))
    rows=score(model,cipher,rounds,test,cfg['refine_score'],seed_for(seed,15),cfg['batch'])
    write_csv(path/'ranking.csv',rows);write_csv(path/'train_candidates.csv',[{'diff':hex_diff(cipher,d)} for d in train])
    write_json(path/'result.json',dict(cipher=cipher,rounds=rounds,train_candidates=len(train),heldout_candidates=len(test),
        selected=rows[0]['diff'],score_samples=len(test)*cfg['refine_score']))
