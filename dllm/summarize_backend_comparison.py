"""Export checked portable backend-pilot data and a standalone scientific figure."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from moe_routing import BACKENDS


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_comparison(root):
    if read(root/'status.json').get('success') is not True:
        raise ValueError('Incomplete/failed comparison')
    config=read(root/'config.json')
    if config['source']['dirty'] or config['variants']!=list(BACKENDS) or not config['same_weight_residency']:
        raise ValueError('Require clean source and the checked same-residency backend pair')
    rows=[json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
    expected={(repeat,steps,v) for repeat in range(1,config['repetitions']+1) for steps in config['steps'] for v in BACKENDS}
    observed=[(r['repetition'],r['steps'],r['variant']) for r in rows]
    if len(set(observed))!=len(observed) or set(observed)!=expected:
        raise ValueError('Missing, duplicate or unexpected pilot samples')
    if any(r['backend_variant']!=r['variant'] or not r['canvas_ids_match'] or r['unresolved_masks'] for r in rows):
        raise ValueError('Backend/output correctness mismatch')
    conditions=[]
    for steps in config['steps']:
        selected=[r for r in rows if r['steps']==steps]
        if len({tuple(r['canvas_ids']) for r in selected})!=1:
            raise ValueError('Output canvas differs across variants/repetitions')
        pair={}
        groups={}
        for v in BACKENDS:
            values=[r['request_wall_ms'] for r in selected if r['variant']==v]
            if any(not isinstance(x,(int,float)) or not 0<x<float('inf') for x in values):
                raise ValueError('Invalid request duration')
            groups[v]={'mean_ms':statistics.mean(values),'stdev_ms':statistics.stdev(values),
                       'min_ms':min(values),'max_ms':max(values),'individual_ms':values}
        for repeat in range(1,config['repetitions']+1):
            pair[repeat]={r['variant']:r['request_wall_ms'] for r in selected if r['repetition']==repeat}
        ratios=[p[BACKENDS[0]]/p[BACKENDS[1]] for p in pair.values()]
        conditions.append({'steps':steps,'backends':groups,'paired_eager_over_candidate_ratios':ratios,
                           'mean_paired_ratio':statistics.mean(ratios),
                           'output_canvas_identical':True})
    keys=['repetition','steps','variant','request_wall_ms','step_wall_ms','generated_tokens','canvas_ids',
          'output_ids','content','peak_allocated_bytes','peak_reserved_bytes']
    return {'source':config['source'],'model':config['model'],'prompt':config['prompt'],'tokens':config['tokens'],
            'repetitions':config['repetitions'],'same_weight_residency':True,'conditions':conditions,
            'samples':[{k:r[k] for k in keys} for r in rows]}


def load_diagnostic(root):
    if read(root/'status.json').get('success') is not True:
        raise ValueError('Incomplete/failed mechanism diagnostic')
    config=read(root/'config.json')
    summary=read(root/'summary.json')
    if config['source']['dirty'] or summary.get('output_ids_match') is not True:
        raise ValueError('Diagnostic source or output check failed')
    operators=read(root/'operators.json')
    selected={'cudaStreamSynchronize','cudaLaunchKernel','aten::nonzero','aten::where','aten::nonzero_numpy'}
    spans=read(root/'module-spans.json')
    groups={}
    for kind in ('layer','attention','moe'):
        values=[r['cuda_stream_span_ms'] for r in spans if r['module'].endswith('/'+kind)]
        groups[kind]={'count':len(values),'mean_instrumented_stream_span_ms':statistics.mean(values),
                      'max_instrumented_stream_span_ms':max(values)}
    return {'source':config['source'],'backend_variant':config['model']['backend_variant'],
            'request':config['request'],'output_ids_match':True,
            'operator_calls':{r['name']:r['calls'] for r in operators if r['name'] in selected},
            'module_spans':groups,
            'limits':['Instrumentation changes runtime; not throughput samples',
                      'Nested spans are not additive; stream spans include host submission stalls']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--eager-diagnostic',type=Path,required=True)
    parser.add_argument('--candidate-diagnostic',type=Path,required=True)
    parser.add_argument('--environment',type=Path,required=True)
    parser.add_argument('--output-directory',type=Path,required=True)
    parser.add_argument('--stem',default='backend_comparison_2026-12-01')
    args=parser.parse_args()
    value=load_comparison(args.comparison)
    diagnostics=[load_diagnostic(args.eager_diagnostic),load_diagnostic(args.candidate_diagnostic)]
    if any(d['source']['git_revision']!=value['source']['git_revision'] for d in diagnostics):
        raise ValueError('Diagnostic and pilot source revisions differ')
    value.update(schema_version=1,kind='preliminary-counterbalanced-standalone-backend-pilot',
        mechanism_diagnostics=diagnostics,environment=read(args.environment),
        export_generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Four paired samples per condition in one loaded process, one fixed prompt',
                     'No confidence interval or final-paper latency-tail claim',
                     'Host load, power and clocks were not continuously sampled',
                     'Same NF4 weights; no BF16 quality-equivalence claim',
                     'No game performance, useful action-quality or game-controlled scheduling result'])
    args.output_directory.mkdir(parents=True,exist_ok=True)
    targets=[args.output_directory/(args.stem+ext) for ext in ('.json','.svg','.png')]
    if any(p.exists() for p in targets):
        raise ValueError('Preserve existing exports; choose a new stem')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt']='lego-backend-pilot-v1'
    fig,ax=plt.subplots(figsize=(7,4))
    for index,variant in enumerate(BACKENDS):
        offset=(-.12,.12)[index]
        color=('tab:blue','tab:orange')[index]
        means=[]
        for x,c in enumerate(value['conditions']):
            values=c['backends'][variant]['individual_ms']
            ax.scatter([x+offset]*len(values),values,s=26,alpha=.7,color=color)
            means.append(c['backends'][variant]['mean_ms'])
        ax.plot([x+offset for x in range(len(means))],means,marker='_',markersize=14,label=variant,color=color)
    ax.set_xticks(range(len(value['conditions'])),[str(c['steps']) for c in value['conditions']])
    ax.set_xlabel('Denoising steps (16 canvas positions)')
    ax.set_ylabel('Whole request wall time (ms)')
    ax.set_ylim(bottom=0)
    ax.set_title('Standalone backend pilot; four paired repetitions')
    ax.legend()
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(targets[1],metadata={'Date':None})
    targets[1].write_text('\n'.join(line.rstrip() for line in targets[1].read_text().splitlines())+'\n')
    fig.savefig(targets[2],dpi=180)
    plt.close(fig)
    with targets[0].open('x',encoding='utf-8') as output:
        output.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'source':value['source']['git_revision'],'conditions':value['conditions']}))


if __name__=='__main__':
    main()
