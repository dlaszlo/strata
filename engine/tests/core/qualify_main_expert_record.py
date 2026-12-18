#!/usr/bin/env python3
"""Run one bounded GPU qualification of the native Strata stdin protocol."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from queue import Queue
import re
import subprocess
from threading import Thread
from time import monotonic


WORKTREE = Path(__file__).resolve().parents[3]
MTP_CASES = ('default', 'batch', 'pipeline', 'pipeline-stop')
ADAPT_CASES = ('adapt', 'adapt-overlap')
CASES = ('default', *ADAPT_CASES, 'peer', 'file', 'batch', 'layer-major', 'pipeline', 'pipeline-stop', 'tree')


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def gate_ready_before_exchange(records):
    # AdaptGate reports card readiness before the round commits the matching RAM exchange.
    # The ordinary copy fence commits the exchange first, then reports card readiness.
    pending = {}
    ready = set()
    for record in records:
        if record['type'] == 'movement':
            if record['reason'] == 'adaptive-swap' and 'pending' in record:
                body = tuple(record['pending'])
                pending[record['pool'], record['slot']] = body
                ready.discard(body)
            elif record['reason'] == 'ram-exchange' and tuple(record['evicted']) in ready:
                return True
        elif record['type'] == 'ready':
            body = pending.pop((record['pool'], record['slot']), None)
            if body is not None:
                ready.add(body)
    return False


def run(config):
    case, mode = config.case, config.mode
    out = config.build / 'qualification'
    out.mkdir(exist_ok=True)
    prefix = out / f'review-{case}-{mode}'
    trace = prefix.with_suffix('.jsonl')
    env = dict(os.environ, STRATA_EXPERT_RECORD=str(trace), STRATA_EXPERT_RECORD_MODE=mode,
               STRATA_ROUTE_TAIL_SKIP='0', STRATA_NO_ARENA_THP='1')
    args = ['nice', '-n', '19', str(config.build.resolve() / 'strata'), '--gpu', config.gpu,
            '--pack', str(config.pack), '--native', str(config.model), '--native-dense-gguf', str(config.model),
            '--ple-gguf', str(config.ple), '--expert-profile', str(config.profile), '--prefill', '256', '--max-context', '4096',
            '--kv', 'int8', '--vram-reserve-mib', '768', '--suffix-draft', '0', '--eos-ids', '2147483647']
    if case in ('default', 'batch', 'layer-major', 'pipeline', 'pipeline-stop'):
        args += ['--layer-split', '10', '--expert-cache', 'auto']
    else:
        args += ['--expert-cache', '1800']
    args += ['--ssd-experts' if case == 'file' else '--resident-experts']
    if case in ADAPT_CASES:
        args += ['--adapt-every', '2', '--adapt-min-gain', '0', '--adapt-swaps', '16']
    if case == 'adapt':
        for name in ('STRATA_ADAPT_OVERLAP', 'STRATA_ADAPT_OVERLAP_RESIDENT', 'STRATA_ADAPT_LAG', 'STRATA_ADAPT_NOWAIT'):
            env.pop(name, None)
    if case == 'adapt-overlap':
        env.update(STRATA_ADAPT_OVERLAP='1', STRATA_ADAPT_OVERLAP_RESIDENT='1', STRATA_ADAPT_LAG='1',
                   STRATA_ADAPT_NOWAIT='0', STRATA_DMA_BATCH='0', STRATA_VERIFY_DEVICE_PLAN='0',
                   STRATA_VERIFY_DEVICE_HITS='0', STRATA_EXCHANGE_ROTATE='0', STRATA_DECODE_TIMING='1')
        args += ['--adapt-async', '0', '--pipeline-windows', '0']
    if case == 'peer':
        args += ['--peer-device', '1', '--peer-slots', '2048', '--adapt-every', '2',
                 '--adapt-min-gain', '0', '--adapt-swaps', '16', '--peer-adapt-swaps', '16']
    if case == 'file':
        env.update(STRATA_IO_PREFETCH='1')
    if case in ('batch', 'layer-major'):
        env.update(STRATA_PREFILL_LAYER_MAJOR='1', STRATA_PREFILL_LM_FORCE='1')
    if case == 'batch':
        env.update(STRATA_PIPED_MTP='1')
        args += ['--batch', '2', '--batch-groups', '2', '--batch-mtp', '--prompt-cache', '1']
    if case in ('pipeline', 'pipeline-stop'):
        env.update(STRATA_DECODE_TIMING='1')
        args += ['--pipeline-windows', '2']
    if case in MTP_CASES:
        args += ['--mtp', str(config.mtp), '--spec', '4']
    elif case != 'tree':
        args += ['--spec', '2']
    if case == 'tree':
        env.update(STRATA_UBTREE='1')
        args += ['--draft', 'dflash2', '--draft-model', env['Q4_DFLASH2_PACK'], '--draft-tap', 'block-input',
                 '--draft-fallback', 'none', '--mtp-draft-vocab', str(config.mtp / 'draft_vocab.bin'),
                 '--spec', '8', '--max-new', '32', '--tokens', ','.join(['1'] * 257)]
    else:
        args += ['--serve']  # Native stdin protocol only.

    deadline = monotonic() + 118
    received = Queue()
    done = None
    if case == 'tree':
        with prefix.with_suffix('.out').open('w') as stdout, prefix.with_suffix('.err').open('w') as stderr:
            subprocess.run(args, env=env, stdout=stdout, stderr=stderr, timeout=118, check=True)
    else:
        with prefix.with_suffix('.out').open('w') as stdout, prefix.with_suffix('.err').open('w') as stderr:
            with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=stderr, text=True, bufsize=1) as proc:
                def read_output():
                    for line in proc.stdout:
                        stdout.write(line)
                        received.put(line)
                    received.put(None)

                reader = Thread(target=read_output)
                reader.start()

                def until(predicate):
                    while True:
                        line = received.get(timeout=max(0, deadline - monotonic()))
                        require(line is not None, f'engine exited early; see {prefix}.err')
                        require(not line.startswith('ERR '), line.rstrip())
                        if predicate(line):
                            return line.rstrip()

                def send(*lines):
                    proc.stdin.write('\n'.join(lines) + '\n')
                    proc.stdin.flush()

                try:
                    until(lambda line: line.startswith('READY '))
                    prompt = ','.join(['1'] * (257 if case == 'file' else 513))
                    if case == 'batch':
                        prompt_b = ','.join(['2'] * 513)
                        send(f'BCO 1 rid=t20-b1 {prompt_b}', f'BGEN 0 24 rid=t20-b0 {prompt}',
                             f'BGEN 1 32 rid=t20-b1 {prompt_b}')
                        ended = set()
                        while len(ended) < 2:
                            line = until(lambda line: line.startswith('BDONE ')).split()
                            require(line[3] == 'length', f'batch slot did not finish normally: {line}')
                            ended.add(int(line[1]))
                        require(ended == {0, 1}, 'both batch slots must finish')
                    else:
                        budget = 256 if case == 'pipeline-stop' else 24 if case == 'file' else 64
                        send(f'GEN {budget} rid=t20-{case} {prompt}')
                        if case == 'pipeline-stop':
                            for _ in range(8):
                                until(lambda line: line.startswith('T '))
                            send('STOP')
                        done = until(lambda line: line.startswith('DONE ')).split()
                        require(done[5] == ('cancel' if case == 'pipeline-stop' else 'length'),
                                f'unexpected request finish: {done}')
                    send('QUIT')
                    require(proc.wait(timeout=max(0, deadline - monotonic())) == 0, 'engine returned an error')
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    reader.join(timeout=1)

    tool = WORKTREE / 'terminal/tools/replay_cache_policy.py'
    checker = ['nice', '-n', '19', 'python3', '-IB', str(tool)]
    totals = json.loads(subprocess.check_output([*checker, 'check', str(trace)]))
    require(totals['full_row_assignments'] == 320 and totals['dropped_records'] == 0, 'wrong Qwen4 coverage')
    print(json.dumps(totals, indent=2))
    if mode == 'counters':
        return
    replay = subprocess.check_output([*checker, 'detailed', str(trace), '--policies', 'engine', '--scales', '1'])
    prefix.with_suffix('.replay.json').write_bytes(replay)
    placed = json.loads(replay)['full_capacity'][0]['totals']
    require(placed['checked_card_assignments'] == totals['assignments'] and placed['pending_copies_at_end'] == 0,
            'placement replay left unchecked routes or pending copies')
    with trace.open() as stream:
        records = [json.loads(line) for line in stream]
    moves = [r for r in records if r['type'] == 'movement']
    reasons = Counter(r['reason'] for r in moves)
    routes = [r for r in records if r['type'] == 'route']
    ready = sum(r['type'] == 'ready' for r in records)
    stderr = prefix.with_suffix('.err').read_text()
    if case == 'default':
        require(totals['rows'].get('prompt') == 512 and len({r.get('chunk') for r in routes if r['phase'] == 'prompt'}) > 1,
                'default run did not read a multi-chunk prompt')
    if case in ADAPT_CASES:
        require(reasons['adaptive-swap'] and reasons['ram-exchange'], 'adaptive swaps or RAM exchanges were not reached')
    if case == 'adapt-overlap':
        require('strata serve: adaptive overlap (' in stderr, f'adaptive overlap did not start; see {prefix}.err')
        require(re.search(r'^strata decode adapt overlap: [1-9][0-9]* windows took swaps still landing', stderr, re.M),
                f'no decode window activated AdaptGate; see {prefix}.err')
        require(gate_ready_before_exchange(records), 'no adaptive swap became ready through AdaptGate before its RAM exchange')
    if case == 'peer':
        require(totals['engine_work']['peer'] > 0 and reasons['peer-swap'] and ready,
                'peer execution, swaps or readiness were not reached')
    if case == 'file':
        require(any(r['source'] in ('ssd', 'file') and r['bytes'] > 0 for r in moves), 'no explicit file read was observed')
    if case in ('batch', 'layer-major'):
        require('strata prefill: layer-major (layers ' in stderr and reasons['prompt-stage'],
                'layer-major execution or its copies were not observed')
    if case == 'batch':
        ends = [r for r in records if r['type'] == 'request_end']
        require({r['slot'] for r in ends if r['request'] in ('t20-b0', 't20-b1') and r['engine_work']['drafts'] > 0} == {0, 1},
                'both BGEN slots must record routed MTP drafts')
        require(any(r['request'] == 't20-b1' and r['rows'][0] and not any(r['rows'][1:]) for r in ends),
                'the BCO prompt leg did not keep its rid')
        require('batch (pipelined' in stderr, 'pipelined batch did not run')
    if case in ('pipeline', 'pipeline-stop'):
        require('two verifiers per stage' in stderr and 'strata pipeline:' in stderr and totals['routed_draft_rows'] > 0,
                'the pipelined-window path did not start')
        if case == 'pipeline-stop':
            require(totals['rejected_rows'] > 0, 'STOP did not leave rejected or doomed work')
    if case == 'tree':
        require('STRATA_UBTREE=1 active' in stderr and any(
            row['branch'] > 0 and row['parent'] != row['branch'] - 1
            for route in routes for row in route['row_info'] if row['phase'] == 'verify'),
                'the local DFlash2 configuration did not execute a branching tree')
    if done:
        prompt_copies = sum(r['destination'] == 'card' and r['reason'].startswith('prompt-stage') for r in moves)
        reported_copies = int(next(field.split('=')[1] for field in done if field.startswith('experts_streamed=')))
        require(prompt_copies == reported_copies, f'DONE experts_streamed={reported_copies} vs {prompt_copies} copies')
        require(totals['engine_work']['accepted'] == int(done[6]), 'accepted drafts differ from DONE')
        require(totals['engine_work']['offered'] >= int(done[7]), 'missing offered drafts from DONE')
        print(f'DONE hits/lookup/offload: {done[9]}/{done[10]}/{done[15]}, prompt copies: {reported_copies}')
    print(f'{case} {mode}: {dict(reasons)}, ready={ready}, pending=0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--mode', choices=('counters', 'detailed'), default='detailed')
    parser.add_argument('--build', type=Path, required=True, help='build directory containing the strata executable')
    parser.add_argument('--gpu', required=True, help='CUDA device list in engine order, with the primary first')
    parser.add_argument('--model', type=Path, required=True, help='Qwen4 trunk GGUF')
    parser.add_argument('--ple', type=Path, required=True, help='Qwen4 GGUF shard containing the PLE tensors')
    parser.add_argument('--profile', type=Path, required=True, help='learned expert profile file')
    parser.add_argument('--pack', type=Path, required=True, help='Qwen4 native pack directory')
    parser.add_argument('--mtp', type=Path, help='MTP directory for default, batch, pipeline, pipeline-stop and tree')
    args = parser.parse_args()
    if args.case in ADAPT_CASES and args.mode != 'detailed':
        parser.error(f'{args.case} requires --mode detailed to check the adaptive path')
    for option in ('model', 'ple', 'profile'):
        path = getattr(args, option)
        if not path.is_file():
            parser.error(f'--{option} must point to a file: {path}')
    if not args.pack.is_dir():
        parser.error(f'--pack must point to a directory: {args.pack}')
    engine = args.build / 'strata'
    if not engine.is_file() or not os.access(engine, os.X_OK):
        parser.error(f'--build must contain an executable strata: {engine}')
    if args.case in (*MTP_CASES, 'tree') and (args.mtp is None or not args.mtp.is_dir()):
        parser.error(f'{args.case} requires --mtp pointing to an MTP directory')
    if args.case == 'tree':
        drafter = os.environ.get('Q4_DFLASH2_PACK')
        if not drafter or not Path(drafter).is_file():
            parser.error('tree requires Q4_DFLASH2_PACK pointing to a local Qwen4 DFlash2 pack')
        if not (args.mtp / 'draft_vocab.bin').is_file():
            parser.error(f'tree requires draft_vocab.bin in --mtp: {args.mtp}')
    run(args)
