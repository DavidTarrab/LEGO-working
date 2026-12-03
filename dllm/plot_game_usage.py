"""Exportable interim figures. Ordinary performance and CPU controls stay separate."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    data=json.loads(a.input.read_text(encoding='utf-8'));a.output_dir.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'LEGO-dense-game-v1','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        svg=a.output_dir/(name+'.svg');png=a.output_dir/(name+'.png')
        if svg.exists() or png.exists():raise ValueError('Preserve earlier figures')
        fig.savefig(svg,bbox_inches='tight',metadata={'Date':None,'Creator':'LEGO dense-pair game-usage study'})
        svg.write_text('\n'.join(x.rstrip() for x in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        fig.savefig(png,bbox_inches='tight',dpi=200);plt.close(fig)
    conditions=data['ordinary']['conditions'];pooled=data['ordinary']['pooled']
    colors={'ar':'#31688e','dream':'#d99a24'}
    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    ax=axes[0]
    for i,name in enumerate(['ar','dream']):
        cells=[c for c in conditions.values() if c['architecture']==name]
        for offset,key,label,color in [(-.18,'model_only','Model only','#b8c2cc'),(.18,'concurrent','With game',colors[name])]:
            rows=[c[key]['service_ms'] for c in cells];mean=sum(r['mean']*r['n'] for r in rows)/sum(r['n'] for r in rows)
            ax.bar(i+offset,mean/1000,width=.32,color=color,label=label if i==0 else None)
            ax.scatter([i+offset-.035,i+offset+.035],[r['mean']/1000 for r in rows],s=19,color='black',zorder=4)
        ax.text(i+.18,pooled[name]['service_ms']['mean']/1000+.15,f"{pooled[name]['service_ms']['mean']/1000:.2f}s",ha='center')
    ax.axhline(5,color='#b54332',linestyle='--',linewidth=1,label='5 s application deadline')
    ax.set_xticks([0,1],['Qwen AR','Dream diffusion']);ax.set_ylabel('Mean request service time (seconds)');ax.set_title('Both slow by about 2.25×');ax.set_ylim(0,6.5);ax.legend(frameon=False,fontsize=7,loc='upper left')
    ax=axes[1]
    entries=[('ar','camera_phase_control_frames','Game only\nAR windows','#b8c2cc'),('ar','active_frames','Game +\nQwen',colors['ar']),
             ('dream','camera_phase_control_frames','Game only\nDream windows','#b8c2cc'),('dream','active_frames','Game +\nDream',colors['dream'])]
    for i,(name,key,label,color) in enumerate(entries):
        cells=[c for c in conditions.values() if c['architecture']==name]
        value=pooled[name]['frame_ms_pooled' if key=='active_frames' else 'phase_control_frame_ms_pooled']['p99']
        ax.bar(i,value,color=color,width=.65)
        ax.scatter([i-.06,i+.06],[c[key]['interval_ms']['p99'] for c in cells],s=20,color='black',zorder=4)
    ax.axhline(1000/60,color='#777',linestyle='--',linewidth=.8);ax.set_xticks(range(4),[e[2] for e in entries],fontsize=8)
    ax.set_ylabel('Presentation interval p99 (ms)');ax.set_title('Dream has larger frame tails');ax.set_ylim(0,40)
    ax=axes[2]
    for i,name in enumerate(['ar','dream']):
        cells=[c for c in conditions.values() if c['architecture']==name]
        value=100*pooled[name]['valid_on_time_offered_fraction'];ax.bar(i,value,color=colors[name],width=.6)
        ax.scatter([i-.04,i+.04],[100*c['concurrent']['summary']['valid_on_time_offered_fraction'] for c in cells],color='black',s=20,zorder=4)
        ax.text(i,value+4,f'{value:.1f}%',ha='center')
    ax.set_xticks([0,1],['Qwen AR','Dream diffusion']);ax.set_ylim(0,103);ax.set_ylabel('Correct and on-time / all offered arrivals (%)');ax.set_title('Drops and late replies remain counted')
    fig.suptitle('Interim ordinary measurements: two complete matched rounds, 48 offered actions/minute',fontsize=12)
    fig.text(.06,-.03,'Dots are individual rounds. Frame bars are percentiles of actual pooled intervals, not averaged per-run percentiles.\nKnown 18-state calibration task; not blind or equal-quality qualification. Game/response windows include inference drain.',fontsize=8)
    fig.tight_layout();save(fig,'dense-game-ordinary-interim')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ax=axes[0];probes=data['game_only_profiled_probes']
    for i,(name,probe) in enumerate(probes.items()):
        five=next(r for r in probe['candidate_gap_thresholds'] if r['minimum_ms']==5)
        mean=five['total_gap_ms']/five['count'];ax.bar(i,mean,color=['#31688e','#d99a24'][i],width=.55)
        ax.text(i,mean+.3,f'{mean:.2f} ms',ha='center')
    ax.set_xticks([0,1],['100% render scale','200% render scale']);ax.set_ylim(0,13);ax.set_ylabel('Mean gap duration, conditional on gap ≥ 5 ms');ax.set_title('Separate profiled game-only probes')
    ax=axes[1];signal=data['native_state_signal']['conditions']
    order=['event-timer0','poll-timer0','event-timer1','poll-timer1']
    for i,name in enumerate(order):
        d=signal[name]['wake_ms'];ax.bar(i,d['p50'],color='#31688e' if name.startswith('event') else '#d99a24',width=.6)
        ax.scatter(i,d['p99_descriptive'],color='black',s=22,zorder=4)
    ax.set_xticks(range(4),['Event\ndefault timer','200 µs poll\ndefault timer','Event\n1 ms timer','200 µs poll\n1 ms timer'],fontsize=8)
    ax.set_yscale('log');ax.set_ylim(.001,30);ax.set_ylabel('CPU state-observation delay (ms, log scale)');ax.set_title('Native CPU primitive: median bars, p99 dots')
    fig.text(.07,-.035,'GPU gaps mean absence of recorded game work, not certified hardware idle. CPU controls have 1,000 samples/mode\nand measure no GPU handoff, cross-process admission, or in-game wakeup under load.',fontsize=8)
    fig.tight_layout();save(fig,'dense-game-control-measurements')

if __name__=='__main__':main()
