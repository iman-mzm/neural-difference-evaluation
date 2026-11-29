import os
os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np
import keras
from scipy.stats import norm
from nd import train, models
from nd.ciphers import check_vectors, ROUNDS
from nd.data import candidates, hex_diff, reference_panel, fixed_reference
from nd.report import read_csv, summarize

MAIN = 'fused_aligned'
BASELINES = ('gohr1', 'gohr10')
ANCHORS = {('speck', 5): 0x00400000, ('gift', 4): 0xc000000000,
           ('gift', 5): 0xe000000}
PD_CASES = {('speck', 5): 0x00400000, ('speck', 6): 0x00400000,
            ('speck', 7): 0x00400000, ('gift', 6): 0xc00000, ('gift', 7): 0xe00}


def config(smoke=False):
    if smoke:
        return dict(train=256, val=128, test=128, epochs=1, batch=64, jit=False,
                    exposure=4, score=32, shortlist=4, refine_exposure=32,
                    refine_score=64, eval_passes=2, confirm_score=64,
                    pilot_train=256, pilot_val=128, pilot_test=128, pilot_epochs=1)
    return dict(train=10_000_000, val=1_000_000, test=1_000_000, epochs=10,
                batch=4096, jit=False, exposure=4096, score=4096, shortlist=64,
                refine_exposure=32768, refine_score=32768, eval_passes=2,
                confirm_score=65536, pilot_train=500_000, pilot_val=100_000,
                pilot_test=100_000, pilot_epochs=4)


def near_chance(rows):
    alpha = .05 / len(rows)
    z = norm.ppf(1-alpha/2)
    out = []
    for row in rows:
        p, n = row['accuracy'], row['n']
        den = 1+z*z/n
        center = (p+z*z/(2*n))/den
        radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        out.append(dict(cipher=row['cipher'], rounds=row['rounds'], diff=row['diff'],
                        variant=row['variant'], seed=row['seed'], accuracy=p, auc=row['auc'],
                        p_chance=row['p_chance'], alpha=alpha, signal=row['p_chance']<alpha,
                        lower=float(center-radius), upper=float(center+radius),
                        practical_near_chance=bool(center-radius>=.498 and center+radius<=.502)))
    return out


def run_round(root, c, r, cfg, seeds, eval_seeds, smoke, ablations):
    path = root/'rounds'/c/f'r{r:02d}.json'
    if path.exists():
        return json.loads(path.read_text())
    pool = candidates(c)
    if smoke:
        pool = pool[:8]
    refs = reference_panel(c, r)
    if smoke:
        refs = refs[:1]
    def task(d, v, s, kind='run', budget=cfg):
        return train.run_specialist(root, c, r, int(d), v, 'raw', s, budget, kind)

    ev = [train.run_evaluator(root,c,r,pool,s,cfg) for s in eval_seeds]
    stat = {m:train.run_statistical(root,c,r,pool,cfg,m) for m in ('bias','ddc')}
    e2e, ref_rows, screen_rows, null_rows, trained = [], [], [], [], {}
    def model(d,v,s):
        k=(int(d),v,s)
        if k not in trained:
            trained[k]=task(d,v,s)
        return trained[k]

    for s,e in zip(seeds,ev):
        choices = {'neural':int(e['selected'],16), **{m:int(x['selected'],16) for m,x in stat.items()}}
        proposed={d:model(d,MAIN,s) for d in sorted(set(refs)|set(choices.values()))}
        best_ref=max(refs,key=lambda d:(proposed[d]['validation_accuracy'],-d))
        best_panel=max(proposed,key=lambda d:(proposed[d]['validation_accuracy'],-d))
        d=choices['neural']; a=proposed[d]
        fixed = fixed_reference(c, r)
        if smoke:
            fixed = refs[0]
        for x in sorted({d,best_ref,best_panel,fixed}):
            for v in BASELINES:
                model(x,v,s)
        for ref in refs:
            b=proposed[ref]
            ref_rows.append(dict(cipher=c,rounds=r,seed=s,evaluator_seed=e['seed'],selected=hex_diff(c,d),
                reference=hex_diff(c,ref),reference_in_pool=bool(np.any(pool==np.uint64(ref))),
                selected_validation=a['validation_accuracy'],reference_validation=b['validation_accuracy'],
                selected_accuracy=a['accuracy'],reference_accuracy=b['accuracy'],
                delta=a['accuracy']-b['accuracy'],exact_match=d==ref))
        ranks=read_csv(root/e['rank_file']);screen=read_csv((root/e['rank_file']).parent/'screen.csv')
        rankmap={x['diff']:int(x['rank']) for x in ranks};screenmap={x['diff']:i+1 for i,x in enumerate(screen)}
        for ref in refs:
            h=hex_diff(c,ref)
            screen_rows.append(dict(cipher=c,rounds=r,evaluator_seed=e['seed'],diff=h,
                screen_rank=screenmap.get(h),final_rank=rankmap.get(h),survived=rankmap.get(h,len(pool)+1)<=cfg['shortlist']))
        for method,x in choices.items():
            cost=e if method=='neural' else stat[method]
            row=proposed[x]
            e2e.append(dict(cipher=c,rounds=r,seed=s,evaluator_seed=e['seed'] if method=='neural' else None,
                method=method,diff=hex_diff(c,x),accuracy=row['accuracy'],auc=row['auc'],
                validation_accuracy=row['validation_accuracy'],reference=hex_diff(c,best_ref),
                reference_accuracy=proposed[best_ref]['accuracy'],reference_delta=row['accuracy']-proposed[best_ref]['accuracy'],
                best_panel=hex_diff(c,best_panel),best_panel_accuracy=proposed[best_panel]['accuracy'],
                search_s=cost['seconds'],search_pairs=cost['encryptions']//2,
                evaluator_train_pairs=cost.get('training_samples',0),evaluator_presentations=cost.get('training_presentations',0),
                specialist_s=row['generation_s']+row['training_s'],total_s=cost['seconds']+row['generation_s']+row['training_s'],
                total_with_test_s=cost['seconds']+row['generation_s']+row['training_s']+row['test_generation_s']+row['inference_s'],
                total_encryptions=cost['encryptions']+row['encryptions'],params=row['params'],macs=row['macs'],
                selected_gohr1=model(x,'gohr1',s)['accuracy'] if method=='neural' else None,
                selected_gohr10=model(x,'gohr10',s)['accuracy'] if method=='neural' else None,
                reference_gohr1=model(best_ref,'gohr1',s)['accuracy'],reference_gohr10=model(best_ref,'gohr10',s)['accuracy']))

    # Fixed comparison differences.
    anchor=ANCHORS.get((c,r))
    if ablations and anchor is not None:
        variants=(MAIN,'fused','fused_aligned_matched','fused_aligned_local','fused_aligned_random',*BASELINES)
        if r==5:
            variants+=('gohr_match','gohr_ds','dbitnet','separated')
        for s in seeds:
            for v in variants:
                model(anchor,v,s)
    if ablations and ((c == 'speck' and 5 <= r <= 7) or (c == 'gift' and 4 <= r <= 7)):
        for s in seeds:
            for v in (MAIN, 'gohr1_aligned', 'gohr10_aligned', *BASELINES):
                model(fixed_reference(c, r), v, s)
    if ablations and (c,r) in PD_CASES:
        for s in seeds:
            for v in (MAIN,'fused_aligned_pd',*BASELINES):
                model(PD_CASES[c,r],v,s)
    null_rows=near_chance(list(trained.values()))
    train.write_csv(root/'chance'/c/f'r{r:02d}.csv',null_rows)
    train.write_csv(root/'cost'/c/f'r{r:02d}.csv',e2e)
    train.write_csv(root/'reference_checks'/c/f'r{r:02d}.csv',ref_rows)
    train.write_csv(root/'screen_checks'/c/f'r{r:02d}.csv',screen_rows)

    if ablations and r==5:
        evaluator_controls(root,c,r,pool,cfg,seeds,eval_seeds,ev,stat,task)
    row=dict(cipher=c,rounds=r,candidate_count=len(pool),runs=len(trained),
             no_significant_signal=not any(x['signal'] for x in null_rows),
             all_practical_near_chance=all(x['practical_near_chance'] for x in null_rows),
             maximum_accuracy=max(x['accuracy'] for x in null_rows),
             maximum_auc=max(x['auc'] for x in null_rows))
    train.write_json(path,row)
    return row


def evaluator_controls(root,c,r,pool,cfg,seeds,eval_seeds,ev,stat,task):
    pcfg=dict(cfg,train=cfg['pilot_train'],val=cfg['pilot_val'],test=cfg['pilot_test'],epochs=cfg['pilot_epochs'])
    pseed=seeds[0]+20000
    def pilot(d):
        return task(int(d),MAIN,pseed,'ranking_panel',pcfg)
    rows=[]
    for s,e in zip(eval_seeds,ev):
        fine=read_csv((root/e['rank_file']).parent/'refine.csv')
        other_passes=3-cfg['eval_passes']
        other=train.run_evaluator(root/('single_pass' if other_passes==1 else 'two_pass'),c,r,pool,s,dict(cfg,eval_passes=other_passes))
        variants={'single_pass':e if cfg['eval_passes']==1 else other,
            'two_pass':e if cfg['eval_passes']==2 else other,
            'no_confirmation':dict(e,selected=fine[0]['diff'],
            seconds=e['seconds']-e.get('scoring_confirm_s',0),score_samples=e['score_samples']-e['confirmation_pairs'],
            encryptions=e['encryptions']-2*e['confirmation_pairs']),
            'unconditioned':train.run_evaluator(root/'unconditioned',c,r,pool,s,cfg,conditioned=False)}
        if s==eval_seeds[0]:
            variants['quarter_budget']=train.run_evaluator(root/'quarter_budget',c,r,pool,s,
                dict(cfg,exposure=max(2,cfg['exposure']//4),refine_exposure=max(2,cfg['refine_exposure']//4)))
        for name,item in variants.items():
            v=pilot(int(item['selected'],16))
            rows.append(dict(cipher=c,rounds=r,evaluator_seed=s,method=name,diff=item['selected'],
                search_s=item['seconds'],train_pairs=item['training_samples'],presentations=item['training_presentations'],
                score_pairs=item['score_samples'],pilot_validation=v['validation_accuracy'],pilot_test=v['accuracy']))
    train.write_csv(root/'evaluator_controls'/c/f'r{r:02d}.csv',rows)
    orders={'neural':read_csv(root/ev[0]['rank_file']),**{m:read_csv(root/x['rank_file']) for m,x in stat.items()}}
    rng=np.random.default_rng(7521)
    random_order=rng.permutation([x['diff'] for x in orders['neural']]).tolist()
    orders['random']=[dict(diff=d,rank=i+1) for i,d in enumerate(random_order)]
    maps={m:{x['diff']:int(x['rank']) for x in order} for m,order in orders.items()}
    panel={x['diff'] for order in orders.values() for x in order[:3]}
    panel.update(hex_diff(c,d) for d in reference_panel(c,r) if hex_diff(c,d) in maps['neural'])
    panel_rows=[]
    for h in sorted(panel):
        v=pilot(int(h,16))
        panel_rows.append(dict(cipher=c,rounds=r,diff=h,pilot_accuracy=v['accuracy'],pilot_validation=v['validation_accuracy'],
            **{m+'_rank':q[h] for m,q in maps.items()}))
    train.write_csv(root/'panels'/c/f'r{r:02d}.csv',panel_rows)
    indep=[]
    for h in sorted({orders[m][0]['diff'] for m in orders}):
        # Independent evaluator, same first-stage exposure; not a full independent ND.
        sub=root/'independent'/h
        q=train.run_evaluator(sub,c,r,np.array([int(h,16)],np.uint64),eval_seeds[0],dict(cfg,shortlist=1,refine_exposure=2,confirm_score=0))
        indep.append(dict(cipher=c,rounds=r,diff=h,seconds=q['seconds'],train_pairs=q['training_samples'],score_pairs=q['score_samples'],
                          shared_rank=maps['neural'][h], independent_reward=float(read_csv(sub/q['rank_file'])[0]['reward']),
                          shared_reward=float(next(x['reward'] for x in orders['neural'] if x['diff']==h))))
    train.write_csv(root/'independent_panel'/c/f'r{r:02d}.csv',indep)
    train.heldout(root,c,r,pool,eval_seeds[0],cfg)
    hp=root/'heldout'/c/f'r{r:02d}'
    ranking=read_csv(hp/'ranking.csv'); chosen={x['diff'] for x in ranking[:3]}
    chosen.update(rng.choice([x['diff'] for x in ranking],min(3,len(ranking)),replace=False).tolist())
    hr=[]
    for i,x in enumerate(ranking):
        if x['diff'] in chosen:
            v=pilot(int(x['diff'],16));hr.append(dict(cipher=c,rounds=r,diff=x['diff'],rank=i+1,reward=x['reward'],pilot_accuracy=v['accuracy']))
    train.write_csv(hp/'panel.csv',hr)


DEFAULT_ROUNDS = {'speck': range(5,10), 'gift': range(4,10)}


def run_all(a):
    if a.cipher != 'both' or a.rounds or a.no_ablations:
        raise ValueError('The all command runs the complete experiment; use run for subsets.')
    if a.seeds != '11001,11002,11003' or a.eval_seeds != '12001,12002,12003':
        raise ValueError('Use the default seeds for the complete experiment.')
    args=['--out',a.out,'--passes',str(a.passes)]
    if a.allow_cpu:
        args.append('--allow-cpu')
    for c, rounds in DEFAULT_ROUNDS.items():
        for r in rounds:
            subprocess.run([sys.executable,__file__,'run',*args,'--cipher',c,'--rounds',str(r),'--defer-report'],check=True)
    for phase in ('confirmation','budget','shortlist'):
        extra=['--epochs',str(a.epochs),'--budget-seeds',a.budget_seeds,'--budget-cases',a.budget_cases] if phase=='budget' else []
        subprocess.run([sys.executable,__file__,phase,*args,*extra],check=True)
    subprocess.run([sys.executable,__file__,'report','--out',a.out],check=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('check','smoke','run','all','confirmation','budget','shortlist','report'))
    p.add_argument('--out',default='results')
    p.add_argument('--cipher',choices=('speck','gift','both'),default='both')
    p.add_argument('--rounds',help='Comma-separated rounds. Defaults: SPECK 5-9; GIFT 4-9.')
    p.add_argument('--seeds',default='11001,11002,11003')
    p.add_argument('--eval-seeds',default='12001,12002,12003')
    p.add_argument('--passes',type=int,choices=(1,2),default=2)
    p.add_argument('--epochs',type=int,choices=(20,50,100),default=50,help='Extended training budget only.')
    p.add_argument('--budget-seeds',default='11001')
    p.add_argument('--budget-cases',default='speck:6,gift:5')
    p.add_argument('--allow-cpu',action='store_true')
    p.add_argument('--defer-report',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--no-ablations',action='store_true')
    a=p.parse_args();root=Path(a.out).resolve()
    if a.command=='all':
        run_all(a);return
    if a.command=='report':
        from nd.experiments import extra_report
        summarize(root);extra_report(root);return
    check_vectors()
    if a.command=='check':
        for c,ch in [('speck',4),('gift',8)]:
            for v in (MAIN,'fused','fused_aligned_local','fused_aligned_random','fused_aligned_matched','fused_aligned_pd',*BASELINES,'gohr_match','gohr_ds','dbitnet','gohr1_aligned','gohr10_aligned'):
                print(c,v,models.complexity(models.build(c,ch,v)),flush=True)
        return
    smoke=a.command=='smoke';cfg=dict(config(smoke),eval_passes=a.passes)
    devices=[]
    if keras.backend.backend()=='tensorflow':
        import tensorflow as tf
        devices=tf.config.list_physical_devices('GPU')
        for d in devices:tf.config.experimental.set_memory_growth(d,True)
        if devices:keras.mixed_precision.set_global_policy('mixed_float16')
    if not smoke and (keras.backend.backend()!='tensorflow' or not devices) and not a.allow_cpu:
        raise RuntimeError('Use the TensorFlow GPU environment for full runs.')
    seeds=[int(x) for x in a.seeds.split(',')];evseeds=[int(x) for x in a.eval_seeds.split(',')]
    if len(seeds)!=len(evseeds) or len(set(seeds+evseeds))!=len(seeds+evseeds) or min(seeds+evseeds)<0:
        raise ValueError('Use equal-length, distinct specialist/evaluator seed lists.')
    if smoke:seeds,evseeds=seeds[:1],evseeds[:1]
    elif len(seeds)<3:raise ValueError('At least three seeds for full runs.')
    ablations=not a.no_ablations
    if a.command in ('confirmation','budget','shortlist') and not (root/'manifest.json').exists():
        raise RuntimeError('Run the main experiments first.')
    files=sorted(Path('nd').glob('*.py'))+[Path('nd/cipher.c'),Path('run.py'),Path('references.csv')]
    manifest=dict(profile='smoke' if smoke else 'run',config=cfg,seeds=seeds,eval_seeds=evseeds,
        backend=keras.backend.backend(),keras=keras.__version__,python=platform.python_version(),
        precision=keras.mixed_precision.global_policy().name, tensorflow=tf.__version__ if keras.backend.backend()=='tensorflow' else None,
        devices=[str(d) for d in devices],ablations=ablations,
        code={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    f=root/'manifest.json'
    if f.exists() and json.loads(f.read_text())!=manifest:
        raise RuntimeError('Code/settings changed. Use a new output directory.')
    train.write_json(f,manifest)
    if a.command in ('confirmation','budget','shortlist'):
        from nd.experiments import run_extra
        run_extra(root,cfg,a)
        return
    for c in ('speck','gift') if a.cipher=='both' else (a.cipher,):
        rr=[int(x) for x in a.rounds.split(',')] if a.rounds else ([5] if smoke else DEFAULT_ROUNDS[c])
        for r in rr:
            if not 1<=r<=ROUNDS[c]:raise ValueError('Invalid round count')
            run_round(root,c,r,cfg,seeds,evseeds,smoke,ablations)
        if not a.defer_report:
            summarize(root)
    print('Results:',root/'summary',flush=True)


if __name__=='__main__':main()
