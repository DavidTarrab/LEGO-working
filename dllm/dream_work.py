"""Independent scheduled-pass/actual-forward checks for native Dream responses."""
def expected_work(schedule,policy,probe=False):
    if policy not in ('preserve','skip-no-transfer'):raise ValueError('Unknown forward policy')
    if not schedule or any(type(n) is not int or n<0 for n in schedule):raise ValueError('Nonnegative integer schedule required')
    skipped=[i for i,n in enumerate(schedule) if policy=='skip-no-transfer' and n==0 and not (probe and i==0)]
    executed=[i for i in range(len(schedule)) if i not in skipped]
    forced=[0] if policy=='skip-no-transfer' and probe and schedule[0]==0 else []
    return executed,skipped,forced


def check_work(response,positions,steps,schedule,policy,*,probe=False,verified=False):
    d=response['diffusion'];work=d['work_policy'];executed,skipped,forced=expected_work(schedule,policy,probe)
    if sum(schedule)!=positions or len(schedule)!=steps:raise ValueError('Configured transfer schedule differs')
    if (d['requested_tokens'],d['steps_requested'],d['transfer_counts'])!=(positions,steps,schedule):raise ValueError('Actual budget or transfer schedule differs')
    if (work['forward_policy'],work['executed_forward_step_indices'],work['skipped_zero_transfer_step_indices'],work['diagnostic_forced_forward_step_indices'])!=(policy,executed,skipped,forced):raise ValueError('Actual work ledger differs')
    if d['executed_forwards']!=len(executed):raise ValueError('Executed-forward count differs from ledger')
    for key in ('step_wall_ms','forward_wall_ms','sampling_wall_ms','logits_rows_per_forward'):
        if len(d[key])!=steps:raise ValueError('Logical step arrays changed length')
    for i in skipped:
        if any(d[key][i]!=0 for key in ('forward_wall_ms','sampling_wall_ms','logits_rows_per_forward')):raise ValueError('Skipped model step records work')
    remaining=positions;rows=[]
    for i,n in enumerate(schedule):
        if i in executed:rows.append(remaining)
        remaining-=n
    compact=d['compact_prediction']
    if compact['prediction_rows_per_forward']!=rows:raise ValueError('Actual forward mask rows differ')
    if compact['confidence_backend']!='cpu' and compact['observed_output_callbacks']!=len(executed):raise ValueError('Synchronized output callback count differs')
    if verified and compact['verified_steps']!=len(executed):raise ValueError('Incomplete actual-forward logit verification')
    return dict(success=True,scheduled_passes=steps,actual_forwards=len(executed),skipped_unused_forwards=len(skipped),probe_forced=forced)


def same_output(before,after):
    return before['content']==after['content'] and all(before['diffusion'][key]==after['diffusion'][key] for key in ('canvas_ids','output_ids','stop_reason','unresolved_masks'))
