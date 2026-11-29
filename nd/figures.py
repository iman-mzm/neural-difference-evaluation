from pathlib import Path


def architecture(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(12,5))
    diagrams=[
        ('Search and training', [('Candidate differences',0.10),('Conditional evaluator\nScreen / refine / confirm',0.25),('Top-1 difference',0.40),('Independent specialist training',0.55),('Validation checkpoint',0.70),('Independent test',0.85)]),
        ('Conditional evaluator', [('Ciphertext pair + input difference',0.10),('Raw pair, XOR, difference\n1 × 1 stem + position',0.25),('3 residual blocks\nDW kernels 3, 7, 15 + FiLM',0.45),('BN / flatten / dense 32',0.66),('Sigmoid / MSE reward',0.85)]),
        ('Cipher-aligned specialist', [('Ciphertext pair',0.10),('Raw pair, XOR, linear views\n1 × 1 stem (24) + position',0.25),('4 residual blocks\nDW3 + two relation groups\nSum / pointwise 32 → 24',0.45),('BN / pointwise 8\nFlatten / dense 48',0.66),('Sigmoid',0.85)])]
    for ax,(title,nodes) in zip(axes,diagrams):
        ax.set_xlim(0,1);ax.set_ylim(1,0);ax.axis('off');ax.set_title(title,fontsize=12,fontweight='bold')
        previous=None
        for text,y in nodes:
            h=.115 if text.count('\n')<2 else .15
            box=FancyBboxPatch((.045,y-h/2),.91,h,boxstyle='round,pad=0.009',facecolor='#f3f6f8',edgecolor='#394650',linewidth=.9)
            ax.add_patch(box);ax.text(.5,y,text,ha='center',va='center',fontsize=9)
            if previous is not None:
                ax.annotate('',xy=(.5,y-h/2),xytext=(.5,previous),arrowprops=dict(arrowstyle='->',lw=.9,color='#394650'))
            previous=y+h/2
    fig.tight_layout()
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'architecture.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
