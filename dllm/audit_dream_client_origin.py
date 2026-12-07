"""Compare preserved and corrected offered ledgers without changing saved times."""
import argparse
import csv
import json
from pathlib import Path

from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('previous-study','study','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve previous comparison')
    before=read(a.previous_study);after=read(a.study)
    for key in ('reference_manifest','binary','selection','qualification64','qualification_selected','step_qualification','timing','blind'):
        if Path(before[key]).resolve()!=Path(after[key]).resolve():raise ValueError('Client correction changed another study input: '+key)
    trials=[]
    for round in range(1,4):
        for label in ('primary64','cuda-selected'):
            key=f'r{round:02d}-'+label
            old=Path(before['paced'])/key/'requests';new=Path(after['paced'])/key/'requests'
            ledgers=[];first=[];summaries=[]
            for root in (old,new):
                ledger=[json.loads(line) for line in (root/'arrivals.jsonl').read_text().splitlines()]
                ledgers.append([r['case_id'] for r in ledger]);summaries.append(read(root/'summary.json'))
                with (root/'llm.csv').open(encoding='utf-8-sig',newline='') as stream:first.append(float(next(csv.DictReader(stream))['arrival_lateness_ms']))
            if ledgers[0]!=ledgers[1] or len(ledgers[0])!=96:raise ValueError('Corrected offered cases changed')
            trials.append(dict(round=round,condition=label,offered=96,old_first_dispatch_lateness_ms=first[0],corrected_first_dispatch_lateness_ms=first[1],
                old_achieved_apm=summaries[0]['achieved_apm'],corrected_achieved_apm=summaries[1]['achieved_apm'],
                old_valid_on_time_apm=summaries[0]['valid_on_time_apm'],corrected_valid_on_time_apm=summaries[1]['valid_on_time_apm'],
                old_ledger_sha256=sha(old/'arrivals.jsonl'),corrected_ledger_sha256=sha(new/'arrivals.jsonl')))
    atomic_json(a.output,dict(success=True,all_offered_case_ledgers_equal=True,unchanged_other_study_inputs=True,
        previous_study_sha256=sha(a.previous_study),corrected_study_sha256=sha(a.study),auditor_sha256=sha(Path(__file__)),trials=trials,
        scope='Original metrics and failures preserved; no adjusted timestamps or independent fresh-quality claim'))


if __name__=='__main__':main()
