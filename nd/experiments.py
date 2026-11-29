import json
from pathlib import Path
import numpy as np
from . import train
from .data import candidates, hex_diff, fixed_reference, reference_panel
from .report import ci, read_csv, paired

MAIN = 'fused_aligned'
CASES = [('speck', 5), ('speck', 6), ('gift', 4), ('gift', 5), ('gift', 6)]
COMPARISON = {('speck', 5): 0x00400000, ('speck', 6): 0x00400000,
              ('gift', 4): 0xe0000, ('gift', 5): 0xe, ('gift', 6): 0xc00000}
EVAL_SEEDS = [14001, 14002, 14003]
SPECIALIST_SEEDS = [13001, 13002, 13003]


def load(path):
    return json.loads(Path(path).read_text())


def guard(path, record):
    if path.exists() and load(path) != record:
        raise RuntimeError(f'Settings changed: {path}; use another output directory.')
    train.write_json(path, record)


def previous_run(root, c, r, d, v, s):
    p = root/'models'/'run'/c/f'r{r:02d}'/hex_diff(c,d)/f'{v}_raw'/str(s)/'result.json'
    return load(p)


def reference_set(previous, c, r):
    # Select the panel reference on validation data.
    refs = reference_panel(c,r)
    old_seeds = load(previous/'manifest.json')['seeds']
    best = max(refs, key=lambda d: (np.mean([previous_run(previous,c,r,d,MAIN,s)['validation_accuracy']
                                           for s in old_seeds]), -d))
    values = {COMPARISON[c,r], best}
    if c == 'gift' and r == 4:
        values.add(0xa)
    return sorted(values)


def reference_role(cipher, rounds, diff):
    if (cipher,rounds)==('gift',4):
        if diff==0xa:return 'published_literal'
        if diff==COMPARISON[cipher,rounds]:return 'local_fixed_control'
    elif diff==COMPARISON[cipher,rounds]:
        return 'published_literal'
    return 'validation_selected_panel'


def search(root, previous, cfg):
    rows = []
    for c,r in CASES:
        refs = reference_set(previous,c,r)
        for s in EVAL_SEEDS:
            for passes in (1,2):
                sub = root/f'pass_{passes}'
                e = train.run_evaluator(sub,c,r,candidates(c),s,dict(cfg,eval_passes=passes))
                ranks = {x['diff']: int(x['rank']) for x in read_csv(sub/e['rank_file'])}
                for d in refs:
                    h=hex_diff(c,d)
                    rows.append(dict(cipher=c,rounds=r,evaluator_seed=s,passes=passes,
                                     selected=e['selected'],reference=h,reference_role=reference_role(c,r,d),exact_match=e['selected']==h,
                                     reference_rank=ranks.get(h),seconds=e['seconds'],
                                     training_samples=e['training_samples'],presentations=e['training_presentations'],
                                     score_samples=e['score_samples']))
                train.write_csv(root/'search.csv',rows)
    return rows


def selection(root, previous, cfg):
    rows=[]
    for c,r in CASES:
        refs=reference_set(previous,c,r)
        for es,s in zip(EVAL_SEEDS,SPECIALIST_SEEDS):
            selected={}
            for passes in (1,2):
                e=load(root/f'pass_{passes}'/'ranking'/c/f'r{r:02d}'/'conditional'/str(es)/'result.json')
                selected[passes]=int(e['selected'],16)
            scores={d:train.run_specialist(root,c,r,d,MAIN,'raw',s,cfg,'selection')
                    for d in sorted(set(refs)|set(selected.values()))}
            for passes,d in selected.items():
                a=scores[d]
                for ref in refs:
                    b=scores[ref]
                    rows.append(dict(cipher=c,rounds=r,passes=passes,seed=s,evaluator_seed=es,
                                     selected=hex_diff(c,d),reference=hex_diff(c,ref),reference_role=reference_role(c,r,ref),exact_match=d==ref,
                                     selected_validation=a['validation_accuracy'],reference_validation=b['validation_accuracy'],
                                     selected_accuracy=a['accuracy'],reference_accuracy=b['accuracy'],
                                     delta=a['accuracy']-b['accuracy']))
            train.write_csv(root/'selection.csv',rows)
    summary=[]
    for k in sorted({(x['cipher'],x['rounds'],x['passes'],x['reference']) for x in rows}):
        q=[x for x in rows if (x['cipher'],x['rounds'],x['passes'],x['reference'])==k]
        m,lo,hi=ci([x['delta'] for x in q])
        summary.append(dict(zip(('cipher','rounds','passes','reference'),k),runs=len(q),
                            exact_matches=sum(x['exact_match'] for x in q),reference_role=q[0]['reference_role'],
                            observed_match_or_better=sum(x['exact_match'] or x['delta']>0 for x in q),
                            selected_accuracy=float(np.mean([x['selected_accuracy'] for x in q])),
                            reference_accuracy=float(np.mean([x['reference_accuracy'] for x in q])),
                            selected_sd=float(np.std([x['selected_accuracy'] for x in q],ddof=1)) if len(q)>1 else None,
                            delta=m,ci_low=lo,ci_high=hi,
                            superior=bool(lo is not None and lo>0)))
    train.write_csv(root/'selection_summary.csv',summary)


def budget(root, previous, cfg, epochs, seeds, cases):
    sub=root/f'epochs_{epochs}'
    variants=('fused_aligned','gohr10','gohr10_aligned')
    guard(sub/'manifest.json',dict(config=dict(cfg,epochs=epochs),seeds=seeds,cases=cases,variants=list(variants)))
    rows=[]; comparisons=[]; curves=[]
    for c,r in cases:
        d=fixed_reference(c,r)
        for s in seeds:
            results={}
            for v in variants:
                old=previous_run(previous,c,r,d,v,s)
                a=train.run_specialist(sub,c,r,d,v,'raw',s,dict(cfg,epochs=epochs))
                results[v]=a
                rows.append(dict(cipher=c,rounds=r,diff=hex_diff(c,d),seed=s,variant=v,
                                 accuracy_10=old['accuracy'],accuracy_long=a['accuracy'],
                                 validation_10=old['validation_accuracy'],validation_long=a['validation_accuracy'],
                                 delta=a['accuracy']-old['accuracy'],best_epoch=a['best_epoch'],
                                 training_s=a['training_s'],params=a['params'],macs=a['macs']))
                hist=sub/'models'/'run'/c/f'r{r:02d}'/hex_diff(c,d)/f'{v}_raw'/str(s)/'history.csv'
                curves.extend(dict(cipher=c,rounds=r,diff=hex_diff(c,d),seed=s,variant=v,**h) for h in read_csv(hist))
                train.write_csv(sub/'budget_runs.csv',rows)
                train.write_csv(sub/'learning_curves.csv',curves)
            for v in variants[1:]:
                comparisons.append(dict(cipher=c,rounds=r,diff=hex_diff(c,d),seed=s,baseline=v,
                                        **paired(sub,results[MAIN],results[v])))
            train.write_csv(sub/'budget_comparisons.csv',comparisons)
    plot_budget(sub,curves,cases,variants)


def plot_budget(sub,curves,cases,variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for c,r in cases:
        fig,ax=plt.subplots(figsize=(5,3))
        for v in variants:
            q=[x for x in curves if x['cipher']==c and int(x['rounds'])==r and x['variant']==v]
            ep=sorted({int(x['epoch']) for x in q})
            ax.plot([i+1 for i in ep],[100*np.mean([float(x['val_accuracy']) for x in q if int(x['epoch'])==i]) for i in ep],label=v)
        ax.set(xlabel='Epoch',ylabel='Validation accuracy (%)');ax.legend(fontsize=7);fig.tight_layout()
        for ext in ('pdf','png','svg'):fig.savefig(sub/f'{c}_{r}_learning.{ext}',dpi=300)
        plt.close(fig)



def shortlist(root,cfg):
    c, r = 'speck', 6
    evseeds, seeds = [15001, 15002, 15003], [16001, 16002, 16003]
    record = dict(config=dict(cfg,eval_passes=2),
                  cipher=c, rounds=r, evaluator_seeds=evseeds, specialist_seeds=seeds,
                  passes=2, shortlist=2, selection='highest validation accuracy; tie: smaller difference')
    guard(root/'manifest.json',record)
    ref = fixed_reference(c, r)
    rows, details = [], []
    for es, s in zip(evseeds, seeds):
        e = train.run_evaluator(root, c, r, candidates(c), es, dict(cfg, eval_passes=2))
        ranking = read_csv(root / e['rank_file'])
        top = [int(row['diff'], 16) for row in sorted(ranking, key=lambda x: int(x['rank']))[:2]]
        if len(set(top)) != 2 or hex_diff(c, top[0]) != e['selected']:
            raise RuntimeError('Invalid evaluator shortlist.')
        scores = {d: train.run_specialist(root, c, r, d, 'fused_aligned', 'raw', s, cfg, 'shortlist') for d in top}
        chosen = max(top, key=lambda d: (scores[d]['validation_accuracy'], -d))
        if ref not in scores:
            scores[ref] = train.run_specialist(root, c, r, ref, 'fused_aligned', 'raw', s, cfg, 'shortlist')
        x, y, b = scores[chosen], scores[top[0]], scores[ref]
        for d, v in scores.items():
            details.append(dict(evaluator_seed=es, specialist_seed=s, diff=hex_diff(c,d),
                                rank=top.index(d)+1 if d in top else None, reference=d==ref,
                                selected=d==chosen, validation_accuracy=v['validation_accuracy'],
                                test_accuracy=v['accuracy'], auc=v['auc'], training_s=v['training_s'],
                                generation_s=v['generation_s'], test_generation_s=v['test_generation_s'],
                                inference_s=v['inference_s']))
        cost = sum(scores[d]['training_s']+scores[d]['generation_s'] for d in top)
        top1_cost = y['training_s']+y['generation_s']
        rows.append(dict(evaluator_seed=es, specialist_seed=s, top1=hex_diff(c,top[0]),
                         top2=hex_diff(c,top[1]), selected=hex_diff(c,chosen), reference=hex_diff(c,ref),
                         reference_in_shortlist=ref in top, exact_match=chosen==ref,
                         selected_validation=x['validation_accuracy'], reference_validation=b['validation_accuracy'],
                         selected_accuracy=x['accuracy'], top1_accuracy=y['accuracy'], reference_accuracy=b['accuracy'],
                         delta_top1=x['accuracy']-y['accuracy'], delta_reference=x['accuracy']-b['accuracy'],
                         search_s=e['seconds'], shortlist_train_generation_s=cost,
                         total_top1_s=e['seconds']+top1_cost, total_shortlist_s=e['seconds']+cost,
                         search_pairs=e['training_samples']+e['score_samples'],
                         shortlist_train_val_pairs=2*(cfg['train']+cfg['val'])))
        train.write_csv(root/'shortlist.csv',rows)
        train.write_csv(root/'candidates.csv',details)
    m, lo, hi = ci([x['delta_reference'] for x in rows])
    a, al, ah = ci([x['delta_top1'] for x in rows])
    train.write_json(root/'summary.json',dict(runs=len(rows), reference_in_shortlist=sum(x['reference_in_shortlist'] for x in rows),
                                             exact_matches=sum(x['exact_match'] for x in rows),
                                             delta_reference=m, ci_reference=[lo,hi], delta_top1=a, ci_top1=[al,ah],
                                             note='Selection used validation only; reference excluded from candidate selection unless retrieved by evaluator.'))


def run_extra(root, cfg, args):
    manifest = load(root/'manifest.json')
    if manifest['profile'] != 'run':
        raise ValueError('Supplementary experiments require the full training profile.')
    if args.command == 'confirmation':
        sub = root/'confirmation'
        if set(manifest['seeds']+manifest['eval_seeds']) & set(EVAL_SEEDS+SPECIALIST_SEEDS):
            raise ValueError('Confirmation seeds must not overlap the main seeds.')
        refs = [dict(cipher=c, rounds=r, references=[hex_diff(c,d) for d in reference_set(root,c,r)])
                for c,r in CASES]
        guard(sub/'manifest.json',dict(config=cfg, evaluator_seeds=EVAL_SEEDS,
                                       specialist_seeds=SPECIALIST_SEEDS, references=refs))
        search(sub,root,cfg)
        selection(sub,root,cfg)
    elif args.command == 'budget':
        seeds = [int(s) for s in args.budget_seeds.split(',')]
        cases = [[c,int(r)] for c,r in (s.split(':') for s in args.budget_cases.split(','))]
        if not seeds or len(set(seeds)) != len(seeds) or not set(seeds)<=set(manifest['seeds']):
            raise ValueError('Use distinct main seeds for the budget experiment.')
        budget(root/'budget',root,cfg,args.epochs,seeds,cases)
    else:
        if set(manifest['seeds']+manifest['eval_seeds']) & {15001,15002,15003,16001,16002,16003}:
            raise ValueError('Shortlist seeds must not overlap the main seeds.')
        shortlist(root/'shortlist',cfg)
    extra_report(root)


def extra_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root)
    out=root/'summary';out.mkdir(parents=True,exist_ok=True)
    for folder,names in [('confirmation',('search','selection','selection_summary')),
                         ('shortlist',('shortlist','candidates'))]:
        for name in names:
            path=root/folder/(name+'.csv')
            if path.exists():
                train.write_csv(out/(folder+'_'+name+'.csv'),read_csv(path))
    path=root/'confirmation'/'selection_summary.csv'
    if path.exists():
        rows=read_csv(path)
        # Show one panel per cipher, with every declared comparison reference.
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,c in zip(axes,('speck','gift')):
            q=[x for x in rows if x['cipher']==c and x['passes']=='2']
            for i,x in enumerate(q):
                m=100*float(x['delta'])
                lo=100*float(x['ci_low']) if x['ci_low'] else m
                hi=100*float(x['ci_high']) if x['ci_high'] else m
                ax.errorbar(i,m,yerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='o',capsize=3)
            ax.axhline(0,ls='--',lw=.8)
            ax.set_xticks(range(len(q)),[x['rounds']+'R: '+hex(int(x['reference'],16)) for x in q],rotation=65,ha='right',fontsize=7)
            ax.set_title(c.upper())
        axes[0].set_ylabel('Selected minus reference (pp)')
        save_figure(fig,out/'selection_margin')
    for sub in sorted((root/'budget').glob('epochs_*')):
        for name in ('budget_runs','budget_comparisons','learning_curves'):
            p=sub/(name+'.csv')
            if p.exists():train.write_csv(out/(sub.name+'_'+name+'.csv'),read_csv(p))
        p=sub/'learning_curves.csv'
        if p.exists():
            curves=read_csv(p)
            cases=sorted({(x['cipher'],int(x['rounds'])) for x in curves})
            plot_budget(out,curves,cases,('fused_aligned','gohr10','gohr10_aligned'))
            # Keep the budget in the output filename if several budgets are compared.
            for c,r in cases:
                for ext in ('pdf','png','svg'):
                    f=out/f'{c}_{r}_learning.{ext}'
                    f.replace(out/f'{sub.name}_{c}_{r}_learning.{ext}')
    from .figures import architecture
    architecture(out)


def save_figure(fig,path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    for ext in ('pdf','png','svg'):
        fig.savefig(path.with_suffix('.'+ext),dpi=300)
    plt.close(fig)
