import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t,binomtest,spearmanr,kendalltau
from .train import write_csv,write_json
from .data import fixed_reference, hex_diff


def read_csv(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))


def ci(a):
    a=np.asarray(a,float)
    if len(a)<2:return float(a.mean()),None,None
    m=a.mean();h=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return float(m),float(m-h),float(m+h)


def paired(root,a,b):
    if any(a[k]!=b[k] for k in ('cipher','rounds','diff','seed','test_samples','features')):
        raise ValueError('Paired comparisons require identical test streams.')
    if a.get('test_hash') and b.get('test_hash') and a['test_hash']!=b['test_hash']:
        raise ValueError('Test data differ.')
    with np.load(Path(root)/a['prediction_file']) as x, np.load(Path(root)/b['prediction_file']) as z:
        assert np.array_equal(x['labels'],z['labels'])
        y=x['labels'];pa=(x['probabilities']>=.5)==y;pb=(z['probabilities']>=.5)==y
    p=int(np.sum(pa&~pb));q=int(np.sum(pb&~pa));n=len(y)
    delta=(p-q)/n;se=np.sqrt(max(0,(p+q)/n-delta**2)/n)
    return dict(delta=delta,paired_low=delta-1.96*se,paired_high=delta+1.96*se,
                discordant_proposed=p,discordant_baseline=q,
                mcnemar_p=float(binomtest(p,p+q,.5).pvalue) if p+q else 1.)


def summarize(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'summary';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text())
    runs=[json.loads(p.read_text()) for p in sorted((root/'models').glob('**/result.json'))]
    if not runs:return
    write_csv(out/'all_runs.csv',runs)
    keys=('kind','cipher','rounds','diff','variant','features')
    grouped={}
    for row in runs:grouped.setdefault(tuple(row[k] for k in keys),[]).append(row)
    groups=[]
    for k,rs in grouped.items():
        m,lo,hi=ci([r['accuracy'] for r in rs]);a,al,ah=ci([r['auc'] for r in rs])
        best=max(rs,key=lambda r:(r['validation_accuracy'],-r['seed']))
        groups.append(dict(zip(keys,k),runs=len(rs),accuracy=m,accuracy_low=lo,accuracy_high=hi,auc=a,auc_low=al,auc_high=ah,
            accuracy_sd=float(np.std([r['accuracy'] for r in rs],ddof=1)) if len(rs)>1 else None,
            best_validation_seed=best['seed'],best_validation_selected_test=best['accuracy'],
            best_observed_test=max(r['accuracy'] for r in rs),
            validation_accuracy=float(np.mean([r['validation_accuracy'] for r in rs])),validation_mse=float(np.mean([r['validation_mse'] for r in rs])),
            params=rs[0]['params'],trainable=rs[0]['trainable'],macs=rs[0]['macs'],training_s=float(np.mean([r['training_s'] for r in rs])),
            generation_s=float(np.mean([r['generation_s'] for r in rs])),inference_pairs_s=float(np.mean([r['inference_pairs_s'] for r in rs]))))
    write_csv(out/'model_summary.csv',groups)
    comparisons=[];pairs=[]
    for k,rs in grouped.items():
        if k[0]!='run' or k[4]!='fused_aligned':continue
        for v in ('gohr1','gohr10','gohr1_aligned','gohr10_aligned','gohr_match','gohr_ds','dbitnet','separated','fused','fused_aligned_matched','fused_aligned_local','fused_aligned_random','fused_aligned_pd'):
            other={r['seed']:r for r in grouped.get(k[:4]+(v,k[5]),[])}
            deltas=[]
            for r in rs:
                if r['seed'] not in other:continue
                b=other[r['seed']]
                deltas.append(r['accuracy']-b['accuracy'])
                if all((root/x['prediction_file']).exists() for x in (r,b)):
                    d=paired(root,r,b)
                    pairs.append(dict(zip(keys,k),baseline=v,seed=r['seed'],accuracy=r['accuracy'],baseline_accuracy=b['accuracy'],**d))
            if deltas:
                m,lo,hi=ci(deltas)
                comparisons.append(dict(zip(keys,k),baseline=v,runs=len(deltas),delta=m,ci_low=lo,ci_high=hi,
                    noninferior=bool(lo is not None and lo>-.002),superior=bool(lo is not None and lo>0)))
    write_csv(out/'paired_tests.csv',pairs);write_csv(out/'comparisons.csv',comparisons)
    def gather(folder,name):
        rows=[]
        for f in sorted((root/folder).glob('*/*.csv')):rows.extend(read_csv(f))
        write_csv(out/name,rows);return rows
    cost=gather('cost','end_to_end_cost.csv')
    ref=gather('reference_checks','reference_checks.csv')
    gather('screen_checks','screen_checks.csv');gather('chance','chance_tests.csv')
    gather('evaluator_controls','evaluator_controls.csv');gather('independent_panel','independent_evaluator_panel.csv')
    rounds=[json.loads(f.read_text()) for f in sorted((root/'rounds').glob('*/*.json'))]
    write_csv(out/'round_checks.csv',rounds)
    e2e=[]
    for c,r,method in sorted({(x['cipher'],int(x['rounds']),x['method']) for x in cost}):
        q=[x for x in cost if x['cipher']==c and int(x['rounds'])==r and x['method']==method]
        row=dict(cipher=c,rounds=r,method=method,runs=len(q),selected_diffs=';'.join(x['diff'] for x in q))
        for metric in ('accuracy','auc','reference_accuracy','reference_delta','best_panel_accuracy','search_s','search_pairs','total_s','total_with_test_s','total_encryptions'):
            m,lo,hi=ci([float(x[metric]) for x in q])
            if method != 'neural' and metric in ('search_s', 'search_pairs'):
                lo = hi = None
            row[metric]=m;row[metric+'_low']=lo;row[metric+'_high']=hi
        if method=='neural':
            for metric in ('selected_gohr1','selected_gohr10','reference_gohr1','reference_gohr10'):
                row[metric]=float(np.mean([float(x[metric]) for x in q]))
            for baseline in ('selected_gohr1','selected_gohr10'):
                m,lo,hi=ci([float(x['accuracy'])-float(x[baseline]) for x in q]);row[baseline+'_delta']=m;row[baseline+'_delta_low']=lo;row[baseline+'_delta_high']=hi
        e2e.append(row)
    write_csv(out/'e2e.csv',e2e)
    search_efficiency=[]
    cfg=manifest['config']
    pool_sizes={('speck',r['rounds']):r['candidate_count'] for r in rounds if r['cipher']=='speck'}
    pool_sizes.update({('gift',r['rounds']):r['candidate_count'] for r in rounds if r['cipher']=='gift'})
    for row in cost:
        if row['method']!='neural':continue
        c,r=row['cipher'],int(row['rounds'])
        count=pool_sizes.get((c,r))
        if not count:continue
        search_pairs=int(row['search_pairs'])
        actual=search_pairs+cfg['train']+cfg['val']
        exhaustive=count*(cfg['train']+cfg['val'])
        presents=int(row['evaluator_presentations'])+cfg['train']*cfg['epochs']
        search_efficiency.append(dict(cipher=c,rounds=r,seed=row['seed'],candidate_count=count,
            search_pairs=search_pairs,search_and_specialist_pairs=actual,
            independent_all_candidates_pairs_estimate=exhaustive,pair_ratio=exhaustive/actual,
            search_and_specialist_presentations=presents,
            independent_all_candidates_presentations_estimate=count*cfg['train']*cfg['epochs'],
            measured_search_s=float(row['search_s']),measured_total_s=float(row['total_s'])))
    write_csv(out/'search_efficiency.csv',search_efficiency)
    reference_summary=[]
    for c,r,d in sorted({(x['cipher'],int(x['rounds']),x['reference']) for x in ref}):
        q=[x for x in ref if x['cipher']==c and int(x['rounds'])==r and x['reference']==d]
        m,lo,hi=ci([float(x['delta']) for x in q]);reference_summary.append(dict(cipher=c,rounds=r,reference=d,runs=len(q),
            exact_matches=sum(x['exact_match']=='True' for x in q),
            observed_match_or_better=sum(x['exact_match']=='True' or float(x['delta'])>0 for x in q),
            selected_accuracy=float(np.mean([float(x['selected_accuracy']) for x in q])),
            reference_accuracy=float(np.mean([float(x['reference_accuracy']) for x in q])),
            delta=m,ci_low=lo,ci_high=hi,
            noninferior=bool(lo is not None and lo>-.002),superior=bool(lo is not None and lo>0)))
    write_csv(out/'reference_summary.csv',reference_summary)
    evals=[]
    for name in ('main','single_pass','two_pass','unconditioned','quarter_budget','heldout_training'):
        folder=root if name=='main' else root/name
        for f in sorted((folder/'ranking').glob('**/result.json')):
            evals.append(dict(json.loads(f.read_text()),profile=name))
    write_csv(out/'evaluator_runs.csv',evals)
    rank_rows=[]
    for f in sorted((root/'panels').glob('*/*.csv')):
        rr=read_csv(f);truth=np.array([float(x['pilot_validation']) for x in rr]);best=truth.max()
        for method in ('neural','bias','ddc','random'):
            order=np.array([int(x[method+'_rank']) for x in rr]);rho=spearmanr(-order,truth).statistic;tau=kendalltau(-order,truth).statistic
            for k in (1,3,5):
                k=min(k,len(rr));idx=np.argsort(order)[:k];top=np.argsort(-truth)[:k]
                rank_rows.append(dict(cipher=rr[0]['cipher'],rounds=rr[0]['rounds'],method=method,k=k,panel_size=len(rr),
                    spearman=float(rho) if np.isfinite(rho) else None,kendall=float(tau) if np.isfinite(tau) else None,
                    recall=len(set(idx)&set(top))/k,regret=float(best-truth[idx].max())))
    write_csv(out/'ranking_panel.csv',rank_rows)
    held=[]
    for f in sorted((root/'heldout').glob('*/*/panel.csv')):
        rr=read_csv(f);rho=spearmanr([float(q['reward']) for q in rr],[float(q['pilot_accuracy']) for q in rr]).statistic
        held.append(dict(cipher=rr[0]['cipher'],rounds=rr[0]['rounds'],panel=len(rr),spearman=float(rho) if np.isfinite(rho) else None))
    write_csv(out/'heldout_panel.csv',held)
    anchors={('speck',5,'0x00400000'),('gift',4,'0x000000c000000000'),('gift',5,'0x000000000e000000')}
    ablation=[g for g in groups if g['kind']=='run' and ((g['cipher'],g['rounds'],g['diff']) in anchors or g['variant']=='fused_aligned_pd')]
    write_csv(out/'ablation.csv',ablation)
    feature_controls = [g for g in comparisons if g['baseline'] in ('gohr1_aligned', 'gohr10_aligned')]
    write_csv(out/'feature_controls.csv',feature_controls)
    context = Path(__file__).resolve().parents[1]/'references.csv'
    published = []
    for entry in read_csv(context):
        matching = [g for g in groups if manifest['profile']=='run' and g['kind']=='run' and g['cipher']==entry['cipher']
                    and g['rounds']==int(entry['rounds']) and g['diff']==entry['diff']]
        if not matching:
            published.append(dict(entry, local_model=None, local_accuracy=None, local_runs=0))
        for g in matching:
            if g['variant'] in ('fused_aligned','gohr1','gohr10','gohr1_aligned','gohr10_aligned'):
                published.append(dict(entry, local_model=g['variant'], local_accuracy=g['accuracy'],
                                      local_runs=g['runs'], local_params=g['params']))
    write_csv(out/'reference_context.csv',published)
    fixed = [g for g in groups if g['kind'] == 'run'
             and g['diff'] == hex_diff(g['cipher'], fixed_reference(g['cipher'], g['rounds']))
             and g['variant'] in ('fused_aligned', 'gohr1', 'gohr10', 'gohr1_aligned', 'gohr10_aligned')]
    write_csv(out/'fixed_reference_summary.csv', fixed)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','svg','png'):fig.savefig(out/(name+'.'+ext),dpi=300)
        plt.close(fig)
    if e2e:
        fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
        for ax,c in zip(axes,('speck','gift')):
            rr=[x for x in e2e if x['cipher']==c and x['method']=='neural']
            for key,label in [('accuracy','Neural E2E'),('reference_accuracy','Aligned, reference panel'),('reference_gohr1','Gohr-D1, same reference'),('reference_gohr10','Gohr-D10, same reference')]:
                if rr:ax.plot([x['rounds'] for x in rr],[100*x[key] for x in rr],marker='o',label=label)
            ax.axhline(50,ls='--',lw=.8);ax.set_title(c.upper());ax.set_xlabel('Rounds');ax.set_ylim(49,101)
            if rr:ax.legend(fontsize=7)
        axes[0].set_ylabel('Independent test accuracy (%)');save(fig,'round_accuracy')
        fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
        for ax,c in zip(axes,('speck','gift')):
            for method in ('neural','bias','ddc'):
                rr=[x for x in e2e if x['cipher']==c and x['method']==method]
                if rr:ax.plot([x['rounds'] for x in rr],[100*x['accuracy'] for x in rr],marker='o',label=method)
            ax.set_title(c.upper());ax.set_xlabel('Rounds');ax.axhline(50,ls='--',lw=.8);
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        axes[0].set_ylabel('End-to-end accuracy (%)');save(fig,'evaluator_comparison')
    if fixed:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for ax, cipher in zip(axes, ('speck', 'gift')):
            for variant, label in [('fused_aligned', 'Fused-Aligned'), ('gohr1', 'Gohr-D1'),
                                   ('gohr10', 'Gohr-D10'), ('gohr1_aligned', 'Gohr-D1 + views'),
                                   ('gohr10_aligned', 'Gohr-D10 + views')]:
                rows = sorted((g for g in fixed if g['cipher'] == cipher and g['variant'] == variant),
                              key=lambda g: g['rounds'])
                if rows:
                    ax.plot([g['rounds'] for g in rows], [100*g['accuracy'] for g in rows], 'o-', label=label)
            ax.axhline(50, ls='--', lw=.8)
            ax.set_title(cipher.upper())
            ax.set_xlabel('Rounds')
            ax.set_ylim(49, 101)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
        axes[0].set_ylabel('Fixed-reference test accuracy (%)')
        save(fig, 'fixed_reference_accuracy')
    panels=list(sorted((root/'panels').glob('*/*.csv')))
    if panels:
        fig,axes=plt.subplots(1,len(panels),figsize=(4.5*len(panels),3.5),squeeze=False)
        for ax,f in zip(axes[0],panels):
            rr=read_csv(f)
            for method,marker in [('neural','o'),('bias','^'),('ddc','s')]:
                ax.scatter([int(x[method+'_rank']) for x in rr],[100*float(x['pilot_validation']) for x in rr],label=method,marker=marker,s=22,alpha=.75)
            ax.set_xscale('log');ax.set_xlabel('Rank');ax.set_ylabel('Panel validation accuracy (%)');ax.set_title(f.parent.name.upper());ax.legend(fontsize=8)
        save(fig,'ranking')
    if ablation:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,c in zip(axes,('speck','gift')):
            for g in ablation:
                if g['cipher']!=c or g['rounds']!=5 or (g['cipher'],g['rounds'],g['diff']) not in anchors:continue
                ax.scatter(g['macs'],100*g['accuracy'],label=g['variant'],s=24)
            ax.set_xscale('log');ax.set_xlabel('MAC equivalents');ax.set_ylabel('Accuracy (%)');ax.set_title(c.upper())
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=6)
        save(fig,'accuracy_cost')
    coverage=[]
    for c in ('speck','gift'):
        rr=sorted([x for x in rounds if x['cipher']==c],key=lambda x:x['rounds'])
        expected=list(range(5 if c=='speck' else 4,10))
        coverage.append(dict(cipher=c,rounds=[x['rounds'] for x in rr],expected_rounds=expected,
            missing_rounds=sorted(set(expected)-{x['rounds'] for x in rr}),last_two_no_significant_signal=len(rr)>=2 and rr[-1]['rounds']==rr[-2]['rounds']+1 and all(x['no_significant_signal'] for x in rr[-2:]),
            last_two_practical_near_chance=len(rr)>=2 and rr[-1]['rounds']==rr[-2]['rounds']+1 and all(x['all_practical_near_chance'] for x in rr[-2:])))
    write_json(out/'claim_checks.json',dict(status='review_required' if manifest.get('profile')=='run' else 'smoke_only',coverage=coverage,
        note='No automated flag proves an absence of distinguishers. Review seed-level intervals, all reference checks and completeness before drawing conclusions.',
        paired_tests_available=len(pairs),
        main_eval_passes=manifest['config']['eval_passes']))
