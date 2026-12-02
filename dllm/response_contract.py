"""Explicit completion/format/policy checks; not a general semantic-quality judge."""
import hashlib
import json
import re

CONTRACT = 'fighter-action-reason-v2'
LEGACY_CONTRACT = 'fighter-action-reason-v1'
CONTROLLED_CONTRACT = 'fighter-action-reason-v3-controlled'
EVALUATOR_VERSION = '3.0'
CONTROLLED_REASONS = {
    'retreat': 'My health is at most 25 points.',
    'attack': 'My health exceeds 25 points and the enemy is within 3 meters.',
    'dodge': 'My health exceeds 25 points and the enemy is beyond 3 meters.',
}
SYSTEM = 'You are a helpful AI assistant.'
RULE = ('Benchmark policy: if health is at most 25, choose retreat. Otherwise, '
        'if enemy distance is at most 3 meters, choose attack. Otherwise choose dodge.')
RULE_V2 = 'If health_points <= 25 choose retreat; else if enemy_distance_m <= 3 choose attack; else choose dodge.'


def expected_action(state):
    if state['health'] <= 25:
        return 'retreat'
    return 'attack' if state['distance_m'] <= 3 else 'dodge'


def action_prompt_v1(state):
    return (f'You control a fighter. Health: {state["health"]}/100. '
            f'Enemy health: {state["enemy_health"]}/100. Enemy distance: {state["distance_m"]} meters.\n'
            f'{RULE}\n'
            'Return exactly two lines, with no Markdown or extra text:\n'
            'ACTION: <dodge, attack, or retreat>\n'
            'REASON: <one complete explanatory sentence of 3 to 40 words ending in a period>\n'
            'State the action first. The explanation must agree with the benchmark policy.')


def action_prompt(state):
    values={'health_points':state['health'],'enemy_health_points':state['enemy_health'],'enemy_distance_m':state['distance_m']}
    return ('Choose an action by applying this policy in order. Health is measured in points from 0 to 100.\n'
            '1. When health_points is 25 or less, choose retreat, regardless of distance.\n'
            '2. Otherwise, when enemy_distance_m is 3 or less, choose attack.\n'
            '3. Otherwise choose dodge.\n'
            'Write exactly two lines. First line: ACTION: followed by your chosen action in lowercase.\n'
            'Second line: REASON: followed by one complete explanatory sentence of 3 to 40 words ending with a period.\n'
            'Do not use Markdown or add any other text. Apply the policy to this input state:\n'+json.dumps(values))


def controlled_action_prompt(state):
    values={'health_points':state['health'],'enemy_health_points':state['enemy_health'],'enemy_distance_m':state['distance_m']}
    reasons='\n'.join(f'{action}: {reason}' for action,reason in CONTROLLED_REASONS.items())
    return ('Apply this policy in order: if health_points <= 25 choose retreat; '
            'otherwise if enemy_distance_m <= 3 choose attack; otherwise choose dodge.\n'
            'Return exactly two lines, no Markdown. First: ACTION: followed by the chosen lowercase action.\n'
            'Second: REASON: followed by the exact complete sentence for that action from this list:\n'
            +reasons+'\nDo not change or add words to the sentence. Choose using this input state:\n'+json.dumps(values))


def calibration_examples_prompt(state, examples):
    """Common worked examples, selected from calibration inputs, never test outputs."""
    prefix=controlled_action_prompt(state)
    marker='Do not change or add words to the sentence. Choose using this input state:\n'
    instruction,query=prefix.split(marker)
    demonstrations=[]
    for example in examples:
        action=expected_action(example)
        values={'health_points':example['health'],'enemy_health_points':example['enemy_health'],'enemy_distance_m':example['distance_m']}
        demonstrations.append('Example input: '+json.dumps(values)+'\nACTION: '+action+'\nREASON: '+CONTROLLED_REASONS[action])
    return instruction+'\nWorked examples (apply health first, regardless of enemy health or distance):\n'+'\n\n'.join(demonstrations)+'\n\n'+marker+query


def load_workload(path):
    raw=path.read_bytes()
    value=json.loads(raw.decode('utf-8-sig'))
    contract=value.get('contract')
    if contract not in (CONTRACT,LEGACY_CONTRACT,CONTROLLED_CONTRACT) or value.get('policy')!=(RULE if contract==LEGACY_CONTRACT else RULE_V2):
        raise ValueError('Unknown response contract or policy')
    cases=value.get('cases')
    if not isinstance(cases,list) or not cases or len({r['id'] for r in cases})!=len(cases):
        raise ValueError('Require nonempty unique case IDs')
    examples=value.get('calibration_examples')
    if examples is not None:
        if contract!=CONTROLLED_CONTRACT or not isinstance(examples,list) or not examples:
            raise ValueError('Examples require the controlled-language contract')
        for example in examples:
            if set(example)!= {'health','enemy_health','distance_m'} or any(type(v) not in (int,float) for v in example.values()):
                raise ValueError('Invalid calibration example')
            if not 0<=example['health']<=100 or not 0<=example['enemy_health']<=100 or not 0<=example['distance_m']<=100:
                raise ValueError('Calibration example outside benchmark range')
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
        case['prompt']=(controlled_action_prompt if contract==CONTROLLED_CONTRACT else action_prompt if contract==CONTRACT else action_prompt_v1)(state)
        if examples is not None:case['prompt']=calibration_examples_prompt(state,examples)
    return value,hashlib.sha256(raw).hexdigest()


def evaluate_response(response, expected=None, contract=CONTRACT):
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
    if contract in (CONTRACT,CONTROLLED_CONTRACT):
        content='\n'.join(line.strip() for line in content.splitlines())
    flags=re.IGNORECASE if contract in (CONTRACT,CONTROLLED_CONTRACT) else 0
    match=re.fullmatch(r'ACTION: (dodge|attack|retreat)\r?\nREASON: ([^\r\n]+\.)',content,flags=flags)
    words=re.findall(r"\b[\w'-]+\b",match.group(2)) if match else []
    style_valid=bool(match and 3<=len(words)<=40 and not match.group(2).endswith('..'))
    # A complete multi-sentence reply is not truncation merely because it exceeds
    # a requested style budget. Keep that deviation visible as a separate axis.
    format_valid=(bool(match and match.group(2) in CONTROLLED_REASONS.values()) if contract==CONTROLLED_CONTRACT else
                  bool(match and len(words)>=3 and not match.group(2).endswith('..')) if contract==CONTRACT else style_valid)
    header=re.match(r'ACTION: (dodge|attack|retreat)(?:\n|$)',content,flags=flags)
    action=(header.group(1).lower() if header else None) if contract in (CONTRACT,CONTROLLED_CONTRACT) else (match.group(1) if match else None)
    correct=action==expected
    explanation_correct=(bool(match and match.group(2)==CONTROLLED_REASONS.get(expected)) if contract==CONTROLLED_CONTRACT else None)
    reasons=[]
    if not eos or limited:
        reasons.append('not naturally terminated by EOS')
    if not format_valid:
        reasons.append('incomplete or invalid action-and-sentence format')
    if not correct:
        reasons.append('action violates declared benchmark policy')
    if explanation_correct is False:
        reasons.append('controlled explanation differs from the true policy branch')
    return {'contract':contract,'evaluator_version':'4.0-controlled' if contract==CONTROLLED_CONTRACT else EVALUATOR_VERSION if contract==CONTRACT else '1',
            'terminated_by_eos':eos,'length_limited':limited,'complete':bool(eos and not limited and format_valid),
            'format_valid':format_valid,'requested_word_style_met':style_valid,'explanation_word_count':len(words),
            'action':action,'expected_action':expected,
            'policy_correct':correct,'valid':not reasons,'rejection_reasons':reasons,
            'explanation_semantics_scored':contract==CONTROLLED_CONTRACT,'explanation_correct':explanation_correct,
            'scope':('exact controlled-language branch explanation and action; not open-ended language quality or gameplay optimality' if contract==CONTROLLED_CONTRACT else
                     'format, natural termination and explicit policy compliance; not gameplay optimality')}
