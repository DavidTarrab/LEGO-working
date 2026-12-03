"""Standalone publication-editable figures; ordinary and profiled data stay distinct."""
import argparse
from pathlib import Path
import statistics

from primary_pair import read

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();data=read(args.input)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'LEGO-dream-execution-v1','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        svg=args.output_dir/(name+'.svg')
        fig.savefig(svg,bbox_inches='tight',metadata={'Date':None,'Creator':'LEGO Dream execution study'})
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        fig.savefig(args.output_dir/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
    names=['original-on','original-off','diagnostic-on','diagnostic-off','layer-off','nodes8-off']
    labels=['Original\ngraphs on','Original\ngraphs off','Observer off\ngraphs on','Observer off\ngraphs off','Layer\ngraphs off','8 nodes\ngraphs off']
    cs=data['timing']['conditions'];fig,ax=plt.subplots(figsize=(10,4))
    forward=[cs[n]['forward_sum_ms']['mean']/1000 for n in names]
    sampler=[cs[n]['sampling_sum_ms']['mean']/1000 for n in names]
    rest=[max(0,cs[n]['generation_ms']['mean']/1000-a-b) for n,a,b in zip(names,forward,sampler)]
    ax.bar(range(6),forward,color='#31688e',label='Forward host wall time (includes GPU, copies, synchronization)')
    ax.bar(range(6),sampler,bottom=forward,color='#e6a23c',label='CPU-side sampler wall time')
    ax.bar(range(6),rest,bottom=[a+b for a,b in zip(forward,sampler)],color='#bbbbbb',label='Other generation wall time')
    for i,n in enumerate(names):
        vals=[r['generation_mean_ms']/1000 for r in cs[n]['rounds']]
        ax.scatter([i+(j-2.5)*.035 for j in range(6)],vals,color='black',s=13,zorder=5)
    ax.set_xticks(range(6),labels);ax.set_ylabel('Generation time (seconds)');ax.set_ylim(bottom=0)
    ax.set_title('Ordinary execution: 36 requests per condition, six counterbalanced rounds')
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.19),frameon=False,fontsize=8)
    fig.subplots_adjust(bottom=.28);save(fig,'dream-execution-overview')
    fig,ax=plt.subplots(figsize=(9,3.8))
    ds=cs['original-on']['step_index'];x=[r['step']+1 for r in ds]
    a=[r['forward_ms']['mean'] for r in ds];b=[r['sampling_ms']['mean'] for r in ds]
    ax.stackplot(x,a,b,colors=['#31688e','#e6a23c'],labels=['Forward host wall time','CPU-side sampler wall time'])
    ax.set(xlabel='Denoising step',ylabel='Mean wall time (ms)',xlim=(1,32),ylim=(0,None),title='Unchanged Dream worker, graphs enabled: fixed 64 positions / 32 forwards')
    ax.legend(frameon=False,loc='upper right');save(fig,'dream-execution-steps')
    if 'profiles' in data and 'pause' in data:
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        persistent='pause_persistent' in data
        pause=data['pause_persistent'] if persistent else data['pause']
        order=['diagnostic-on','layer-off','nodes8-off'] if persistent else ['diagnostic-on','diagnostic-off','layer-off','nodes8-off']
        labels=['Whole step\ngraphs on','Layer\ngraphs off','8 nodes\ngraphs off'] if persistent else ['Whole step\ngraphs on','Whole step\ngraphs off','Layer\ngraphs off','8 nodes\ngraphs off']
        for ax,kind in zip(axes,['gpu','ack']):
            for j,(field,label,color) in enumerate([('p50','p50','#31688e'),('p95','p95','#35b779'),('max','Observed max','#e6a23c')]):
                values=[]
                for name in order:
                    if kind=='ack':d=pause[name]['ack_ms']
                    else:
                        profile=data['profiles'][name]
                        d=profile['compute_containing_chunk_gpu_envelope_ms'] if name in ('layer-off','nodes8-off') else profile['forward_gpu_envelope_ms']
                    values.append(d[field])
                ax.bar([i+(j-1)*.23 for i in range(len(order))],values,width=.23,label=label,color=color)
            ax.set_xticks(range(len(order)),labels);ax.set_ylabel('Milliseconds');ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
            ax.set_ylim(.3,120)
            for budget in (8.333,16.667,33.333):ax.axhline(budget,color='#999999',linewidth=.7,linestyle='--')
            ax.set_title('Profiled GPU activity envelope' if kind=='gpu' else ('Persistent direct HTTP pause acknowledgement' if persistent else 'Manual pause HTTP acknowledgement'))
        axes[0].legend(frameon=False,fontsize=8);fig.text(.06,-.03,'GPU data: 3 requests per condition, node tracing adds overhead. Pause data: 30 trials per condition.\nDashed lines: 120/60/30 FPS frame intervals; these measurements do not establish game frame safety.',fontsize=8)
        fig.tight_layout();save(fig,'dream-execution-granularity')

if __name__=='__main__':main()
