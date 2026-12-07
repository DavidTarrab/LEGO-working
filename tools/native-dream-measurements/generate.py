"""Generate a separate instrumented worker; never edit qualified primary sources."""
import argparse
import hashlib
import json
from pathlib import Path

PRIMARY_SHA='afb14d161ff48e8972ddb51649df08710b1a9bca5515680766e09e2ba01aa997'

def generate(source):
    if hashlib.sha256(source).hexdigest()!=PRIMARY_SHA:
        raise ValueError('Primary worker changed; review every instrumentation anchor before updating the pin')
    text=source.decode().replace('\r\n','\n')
    edits=[
        ('class Worker {','#include "MeasurementHooks.h"\nclass Worker {'),
        ('bool dream=false;','bool dream=false;\n    MeasurementHooks measurement;'),
        ('ctx=llama_init_from_model(model,cp);',
         'measurement.configure(config);measurement.checkpoint=[this](){return gate.checkpoint();};\n'
         '        if(measurement.observer!="none"){cp.cb_eval=MeasurementHooks::evaluate;cp.cb_eval_user_data=&measurement;}\n'
         '        ctx=llama_init_from_model(model,cp);'),
        ('const uint64_t sequence=++request_sequence;',
         'const uint64_t sequence=++request_sequence;measurement.begin();\n'
         '        MeasurementRange request_range(measurement.annotate,"request:"+std::to_string(sequence));'),
        ('wait+=gate.checkpoint();auto tick=Clock::now();',
         'wait+=gate.checkpoint();MeasurementRange step_range(measurement.annotate,"step:"+std::to_string(step));auto tick=Clock::now();\n'
         '            MeasurementRange forward_range(measurement.annotate,"forward");measurement.begin_step(step);'),
        ('llama_synchronize(ctx);double forward=ms(tick);auto sampling=Clock::now();',
         'llama_synchronize(ctx);measurement.end_step();if(forward_range.active){nvtxRangePop();forward_range.active=false;}\n'
         '            double forward=ms(tick);auto sampling=Clock::now();MeasurementRange sampling_range(measurement.annotate,"sampling");'),
        ('double sampled=ms(sampling);llama_synchronize(ctx);',
         'double sampled=ms(sampling);if(sampling_range.active){nvtxRangePop();sampling_range.active=false;}llama_synchronize(ctx);'),
        ('auto request_info=info;request_info["logits_rows"]=mode;',
         'diffusion["measurement"]=measurement.result();\n        auto request_info=info;request_info["logits_rows"]=mode;'),
    ]
    for before,after in edits:
        if text.count(before)!=1:raise ValueError('Instrumentation anchor is not unique: '+before)
        text=text.replace(before,after)
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    text=generate((a.primary/'LegoDiffusionWorker.cpp').read_bytes())
    (a.output/'LegoDiffusionWorker.cpp').write_text(text,encoding='utf-8')
    for name in ('ReferenceSampler.h','EncoderOutputApi.h'):
        (a.output/name).write_bytes((a.primary/name).read_bytes())
    header=Path(__file__).with_name('MeasurementHooks.h')
    (a.output/header.name).write_bytes(header.read_bytes())
    record={'primary_worker_sha256':PRIMARY_SHA,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir()}}
    (a.output/'source-manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')

if __name__=='__main__':main()
