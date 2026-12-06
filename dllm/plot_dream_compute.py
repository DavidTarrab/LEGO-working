"""Publication figures from portable compute summaries; no raw logs needed."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads(a.summary.read_text(encoding='utf-8-sig'));a.output_dir.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','svg.hashsalt':'lego-dream-work-elision'})
    names=['baseline-v2','new-preserve','new-elide'];labels=['Current worker\n32 actual forwards','New / preserve\n32 actual forwards','New / elide\n31 actual forwards']
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.6));colors=['#6b7280','#326e9e','#16877c']
    for ax,key,title in zip(axes,['generation_ms','process_cpu_ms'],['Generation wall time (ms)','Worker CPU time (ms, all threads)']):
        values=[data['ordinary'][n]['round_means'][key]['mean'] for n in names]
        ax.bar(range(3),values,color=colors,width=.65)
        for i,name in enumerate(names):
            points=[r[key] for r in data['rounds'] if r['condition']==name]
            ax.scatter([i+(j-2.5)*.04 for j in range(6)],points,s=15,color='black',zorder=4)
        ax.set_xticks(range(3),labels,fontsize=8);ax.set_title(title);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('32 fixed positions and 32 scheduled passes; six balanced rounds',y=1.03)
    fig.text(.03,-.06,'Dots are six-case round means. Unused-forward elision preserves output and transfer schedule.\nStandalone only: no achieved APM, game-frame or renderer-admission measurement.',fontsize=8)
    fig.tight_layout()
    for suffix in ('svg','png'):
        target=a.output_dir/('dream-compute-reduction.'+suffix)
        fig.savefig(target,dpi=180,bbox_inches='tight',metadata={'Creator':'LEGO compute reduction','Date':'2026-12-05'})
        if suffix=='svg':target.write_text('\n'.join(line.rstrip() for line in target.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    plt.close(fig)


if __name__=='__main__':main()
