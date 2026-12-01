"""Explicit completion/format/policy checks; not a general semantic-quality judge."""
import hashlib
import json
import re

CONTRACT = 'fighter-action-reason-v1'
SYSTEM = 'You are a helpful AI assistant.'
RULE = ('Benchmark policy: if health is at most 25, choose retreat. Otherwise, '
        'if enemy distance is at most 3 meters, choose attack. Otherwise choose dodge.')


def expected_action(state):
    if state['health'] <= 25:
        return 'retreat'
    return 'attack' if state['distance_m'] <= 3 else 'dodge'


def action_prompt(state):
    return (f'You control a fighter. Health: {state["health"]}/100. '
            f'Enemy health: {state["enemy_health"]}/100. Enemy distance: {state["distance_m"]} meters.\n'
            f'{RULE}\n'
            'Return exactly two lines, with no Markdown or extra text:\n'
            'ACTION: <dodge, attack, or retreat>\n'
            'REASON: <one complete explanatory sentence of 3 to 40 words ending in a period>\n'
            'State the action first. The explanation must agree with the benchmark policy.')


def load_workload(path):
    raw=path.read_bytes()
    value=json.loads(raw.decode('utf-8-sig'))
    if value.get('contract')!=CONTRACT or value.get('policy')!=RULE:
        raise ValueError('Unknown response contract or policy')
    cases=value.get('cases')
    if not isinstance(cases,list) or not cases or len({r['id'] for r in cases})!=len(cases):
        raise ValueError('Require nonempty unique case IDs')
    for case in cases:
        state=case['state']
        if not isinstance(case['id'],str) or not case['id']:
            raise ValueError('Invalid case ID')
        if set(state)!= {'health','enemy_health','distance_m'} or any(type(v) not in (int,float) for v in state.values()):
            raise ValueError('Invalid fighter state')
        if not 0<=state['health']<=100 or not 0<=state['enemy_health']<=100 or not 0<=state['distance_m']<=100:
            raise ValueError('State outside frozen benchmark range')
        if case.get('expected_action')!=expected_action(state):
            raise ValueError('Fixture oracle differs from declared policy')
        case['prompt']=action_prompt(state)
    return value,hashlib.sha256(raw).hexdigest()


def evaluate_response(response, expected=None):
    diffusion=response.get('diffusion',{})
    if diffusion:
        eos=diffusion.get('stop_reason')=='eos' and diffusion.get('unresolved_masks')==0
        limited=diffusion.get('stop_reason')=='length'
    else:
        eos=response.get('stop_type')=='eos' or response.get('stopped_eos') is True
        limited=response.get('stop_type')=='limit' or response.get('stopped_limit') is True
    if expected is None:
        return {'terminated_by_eos':eos,'length_limited':limited,'valid':None,
                'scope':'completion-metadata-only; no declared response contract'}
    content=response.get('content','').strip()
    match=re.fullmatch(r'ACTION: (dodge|attack|retreat)\r?\nREASON: ([^\r\n]+\.)',content)
    words=re.findall(r"\b[\w'-]+\b",match.group(2)) if match else []
    format_valid=bool(match and 3<=len(words)<=40)
    action=match.group(1) if match else None
    correct=action==expected
    reasons=[]
    if not eos or limited:
        reasons.append('not naturally terminated by EOS')
    if not format_valid:
        reasons.append('incomplete or invalid action-and-sentence format')
    if not correct:
        reasons.append('action violates declared benchmark policy')
    return {'contract':CONTRACT,'terminated_by_eos':eos,'length_limited':limited,
            'format_valid':format_valid,'action':action,'expected_action':expected,
            'policy_correct':correct,'valid':not reasons,'rejection_reasons':reasons,
            'explanation_semantics_scored':False,
            'scope':'format, natural termination and explicit policy compliance; not gameplay optimality'}
