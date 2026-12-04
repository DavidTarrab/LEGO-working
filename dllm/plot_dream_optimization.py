"""Plot exported standalone fixed-pass results; no raw private inputs needed."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads(a.summary.read_text(encoding='utf-8'));a.output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','svg.hashsalt':'lego-dream-fixed-pass-20261204'})
    def save(fig,name):
        for extension in ('svg','png'):
            target=a.output_dir/(name+'.'+extension)
            fig.savefig(target,dpi=180,bbox_inches='tight',metadata={'Creator':'LEGO fixed-pass study','Date':'2026-12-04'})
            if extension=='svg':target.write_text('\n'.join(line.rstrip() for line in target.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        plt.close(fig)
    labels=['64 positions\nCPU reference','32 positions\nCPU reference','32 positions\nCUDA compact']
    names=['primary64','primary-selected','cuda-selected'];colors=['#6b7280','#326e9e','#16877c']
    cs=data['ordinary']['conditions'];fig,axes=plt.subplots(1,3,figsize=(11.5,3.6))
    for ax,metric,scale,title in zip(axes,['generation_ms','process_cpu_ms','total_accounted_d2h_bytes'],[1000,1000,1e6],
        ['Generation wall time (seconds)','Worker CPU time (CPU-seconds)','Accounted output D2H (MB)']):
        values=[cs[n]['round_means'][metric]['mean']/scale for n in names]
        ax.bar(range(3),values,color=colors,width=.65)
        for i,n in enumerate(names):
            points=[r[metric]/scale for r in data['ordinary']['rounds'] if r['condition']==n]
            ax.scatter([i+(j-2.5)*.045 for j in range(len(points))],points,s=15,color='black',zorder=4)
        ax.set_xticks(range(3),labels,fontsize=8);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        if metric.endswith('bytes'):ax.set_yscale('log')
        else:ax.set_ylim(bottom=0)
    fig.suptitle('Dream: fixed 32 passes; six balanced rounds, 36 requests per condition',y=1.03)
    fig.text(.02,-.08,'Dots are round means. CPU time sums all worker threads. D2H counts logit and compact prediction API bytes;\nnot a profiler bandwidth measurement. Only standalone execution is measured.',fontsize=8)
    fig.tight_layout();save(fig,'dream-fixed-pass-performance')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7));ax=axes[0]
    for j,(metric,title,color) in enumerate([('achieved_apm','Completed','#326e9e'),('valid_on_time_apm','Correct and on time','#16877c')]):
        values=[data['paced']['conditions'][n][metric]['mean'] for n in ('primary64','cuda-selected')]
        ax.bar([i+(j-.5)*.32 for i in range(2)],values,width=.3,label=title,color=color)
        for i,n in enumerate(('primary64','cuda-selected')):
            ys=[r[metric] for r in data['paced']['rounds'] if r['condition']==n]
            ax.scatter([i+(j-.5)*.32+(k-1)*.04 for k in range(3)],ys,s=16,color='black',zorder=4)
    ax.axhline(48,color='#999999',linestyle='--',linewidth=.8,label='Offered: 48 APM')
    ax.set_xticks([0,1],['64/32 CPU','32/32 CUDA']);ax.set_ylabel('Actions per minute');ax.set_ylim(0,52)
    ax.set_title('Actual arrivals: three paired 120-second trials');ax.legend(frameon=False,fontsize=8,loc='lower left')
    ax=axes[1];blind=data['blind']['conditions'];bnames=['qwen','dream64','dream-selected-cpu'];blabels=['Qwen','Dream 64/32','Dream 32/32']
    for j,(metric,title,color) in enumerate([('structurally_finished','EOS + finished structure','#8f9baa'),('valid','Correct action + prescribed reason','#16877c')]):
        values=[100*blind[n][metric]/96 for n in bnames]
        bars=ax.bar([i+(j-.5)*.34 for i in range(3)],values,width=.32,color=color,label=title)
        for bar,n in zip(bars,bnames):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,str(blind[n][metric])+'/96',ha='center',fontsize=7)
    ax.axhline(95,color='#999999',linestyle='--',linewidth=.8);ax.set_xticks(range(3),blabels);ax.set_ylim(0,110);ax.set_ylabel('Percent of blind states')
    ax.set_title('One fresh evaluation, 96 states');ax.legend(frameon=False,fontsize=8,loc='lower left')
    fig.text(.03,-.04,'Fixed controlled task. Repeated paced states are not extra blind examples. Neither panel measures game performance.',fontsize=8)
    fig.tight_layout();save(fig,'dream-fixed-pass-throughput-quality')


if __name__=='__main__':main()
