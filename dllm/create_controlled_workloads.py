"""Freeze disjoint controlled-language calibration/held-out fighter workloads before inference."""
import argparse
import json
from pathlib import Path
import random
from response_contract import CONTROLLED_CONTRACT,CONTROLLED_REASONS,RULE_V2,expected_action

def datasets():
    rng=random.Random(91399)
    calibration=[]
    pairs=[(60,2),(20,1),(80,8),(25,2),(26,3),(70,4),
           (0,3),(5,0),(24,10),(10,30),(27,2.99),(90,0),(100,1),(50,3),
           (26,3.01),(27,4),(99,30),(50,6)]
    for index,(health,distance) in enumerate(pairs):
        state={'health':health,'enemy_health':rng.randint(0,100),'distance_m':distance}
        calibration.append({'id':f'cal-{index+1:03d}','state':state,'expected_action':expected_action(state)})
    used=set(pairs);held=[]
    for action in ('retreat','attack','dodge'):
        for index in range(32):
            while True:
                if action=='retreat':health=25 if index%3==0 else rng.randint(0,25);distance=rng.randint(0,2000)/100
                elif action=='attack':health=26 if index%3==0 else rng.randint(26,100);distance=3 if index%3==1 else rng.randint(0,300)/100
                else:health=26 if index%3==0 else rng.randint(26,100);distance=3.01 if index%3==1 else rng.randint(301,2000)/100
                if (health,distance) not in used:break
            used.add((health,distance));state={'health':health,'enemy_health':rng.randint(0,100),'distance_m':distance}
            assert expected_action(state)==action
            held.append({'id':f'test-{action}-{index+1:03d}','state':state,'expected_action':action})
    rng.shuffle(held)
    shared={'contract':CONTROLLED_CONTRACT,'policy':RULE_V2,'controlled_reasons':CONTROLLED_REASONS,
        'scope':'Exact controlled-language task, distinct from open-ended v2 explanations; no constrained decoding. Select settings only on calibration; retain all held-out outputs without retuning.'}
    return {name:{**shared,'split':name,'generation_seed':91399,'cases':rows} for name,rows in [('calibration',calibration),('heldout',held)]}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--three-shot',action='store_true',help='Additional track with three common calibration demonstrations; preserves v3')
    args=p.parse_args()
    values=datasets()
    suffix='v4_three_shot' if args.three_shot else 'v3'
    if args.three_shot:
        examples=[next(r for r in values['calibration']['cases'] if r['expected_action']==a) for a in ('retreat','attack','dodge')]
        for workload in values.values():
            workload.update(prompt_variant='three-shared-calibration-examples-v1',
                calibration_example_ids=[r['id'] for r in examples],calibration_examples=[r['state'] for r in examples])
    for name in values:
        path=args.output_dir/f'fighter_controlled_{name}_{suffix}.json'
        if path.exists():raise ValueError('Preserve frozen workload '+path.name)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for name,value in values.items():
        path=args.output_dir/f'fighter_controlled_{name}_{suffix}.json'
        with path.open('x',encoding='utf-8') as file:json.dump(value,file,indent=2);file.write('\n')

if __name__=='__main__':main()
