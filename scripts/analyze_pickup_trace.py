#!/usr/bin/env python3
"""Join a pickup server trace with one robot trace offline. Requires only NumPy."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ARMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
NAMES = [side + '/' + name for side in ('left', 'right') for name in
         ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'gripper')]


def events(path, role):
    with path.open() as src:
        for i, line in enumerate(src, 1):
            if not line.endswith('\n'):
                print(f'{path}: skipping unfinished last line', file=sys.stderr)
                break
            row = json.loads(line)
            if i == 1 and (row.get('role') != role or row.get('schema') != 'aloha.pickup.trace.v1'):
                raise ValueError(f'{path}: expected a {role} trace')
            yield row


def turns(q, columns=ARMS):
    """Count opposite adjacent >0.01 rad steps across the selected motor axes."""
    if q is None or len(q) < 3:
        return None
    d = np.diff(np.asarray(q)[:, columns], axis=0)
    return int(((d[:-1] * d[1:] < 0) & (abs(d[:-1]) > .01) & (abs(d[1:]) > .01)).sum())


def summarize(server, client):
    groups = defaultdict(list)
    sessions, dropped = {}, {}
    for row in events(client, 'client'):
        if row['event'] == 'session':
            sessions['client'] = row
        elif row['event'] == 'end':
            dropped['client'] = row['dropped']
        elif row.get('request_id'):
            groups[row['request_id']].append(row)
    matches = {}
    for row in events(server, 'server'):
        if row['event'] == 'session':
            sessions['server'] = row
        elif row['event'] == 'end':
            dropped['server'] = row['dropped']
        elif row.get('request_id') in groups:
            if row['request_id'] in matches:
                raise ValueError('Ambiguous repeated request_id in server trace')
            matches[row['request_id']] = row
    if len(sessions) != 2 or sessions['server']['model_id'] != sessions['client']['model_id']:
        raise ValueError('Missing session header or different model_id values')
    if not matches and any(r['event'] == 'response' for rows in groups.values() for r in rows):
        raise ValueError('No shared request_id. Check the selected server/client files.')
    report = []
    previous = {}
    for rid, rows in groups.items():
        by_type = {r['event']: r for r in rows}
        pred = matches.get(rid, {})
        query, reply = by_type.get('query', {}), by_type.get('response', {})
        rollout = query.get('rollout')
        plan = by_type.get('plan', {})
        ticks = [r for r in rows if r['event'] == 'tick']
        targets = [r for r in ticks if r['kind'] == 'target']
        sent = [r for r in targets if r['phase'] == 'RUNNING']
        actual = [r['motor_rad'] for r in sent]
        entry = by_type.get('entry_check', {})
        violations = entry.get('diagnostics', {}).get('entry', [])
        result = dict(request_id=rid, rollout=rollout, purpose=query.get('purpose'),
                      chunk=pred.get('chunk'), status=pred.get('status'), matched=bool(pred),
                      http_error=pred.get('error'), round_trip_ms=reply.get('round_trip_ms'),
                      inference_ms=pred.get('inference_ms'), encode_ms=by_type.get('encoded', {}).get('encode_ms'),
                      response_equal=pred['filtered']==reply['actions'] if 'actions' in reply and 'filtered' in pred else None,
                      arm_reversals=dict(raw=turns(pred.get('raw')), filtered=turns(pred.get('filtered')),
                                         planned=turns(plan.get('motor_rad')), sent=turns(actual)),
                      sent_steps=len(sent), entry_steps=sum(r['phase']=='ENTERING' for r in targets),
                      hold_ticks=sum(r['kind']=='hold' for r in ticks),
                      transition_allowed=entry.get('transition_allowed'),
                      largest_entry_violation=max(violations, key=lambda r: abs(r['delta_rad']), default=None),
                      held=by_type.get('held', {}).get('reason'), markers=[r['t'] for r in rows if r['event']=='marker'])
        if 'raw' in pred and 'filtered' in pred:
            raw, filtered = np.asarray(pred['raw']), np.asarray(pred['filtered'])
            result['seed_changes'] = [NAMES[i] for i in ARMS if raw[0, i] != filtered[0, i]]
            result['gripper_filter_edits'] = int(np.count_nonzero(raw[:, 6::7] != filtered[:, 6::7]))
        # The plan and sent targets are already in motor radians, unlike the gripper labels above.
        result['gripper_reversals'] = dict(planned=turns(plan.get('motor_rad'), [6, 13]),
                                            sent=turns(actual, [6, 13]))
        if targets:
            first = targets[0]['command_at']
            if rollout in previous:
                result['target_gap_ms'] = (first - previous[rollout])*1000
            previous[rollout] = targets[-1]['command_at']
        if len(sent) > 1:
            intervals = np.diff([r['command_at'] for r in sent])*1000
            result['sent_interval_ms'] = dict(median=float(np.median(intervals)), maximum=float(intervals.max()))
        if sent and plan:
            result['sent_matches_plan'] = all(t['motor_rad']==plan['motor_rad'][t['index']] for t in sent)
        # Per-tick deviation includes normal servo delay. Never subtract clocks across hosts.
        paired = [r for r in sent if all(r['feedback'])]
        if paired:
            measured = [r['feedback'][0][1]+r['feedback'][1][1] for r in paired]
            diff = np.abs(np.array([r['motor_rad'] for r in paired])-np.array(measured))[:, ARMS]
            k = int(diff.max(axis=0).argmax())
            result['max_unshifted_arm_error'] = dict(joint=NAMES[ARMS[k]], rad=float(diff[:,k].max()))
            result['max_feedback_age_ms'] = max((r['t']-s[0])*1000 for r in paired for s in r['feedback'])
        report.append(result)
    return dict(model_id=sessions['server']['model_id'], alpha=sessions['server'].get('action_lowpass_alpha'),
                arm_seed=sessions['server'].get('arm_seed', 'first'),
                gripper_median3=sessions['server'].get('gripper_median3', False),
                settings=sessions['client'].get('settings'), dropped_at_clean_exit=dropped,
                matched=len(matches), requests=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('client', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.server, args.client), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
