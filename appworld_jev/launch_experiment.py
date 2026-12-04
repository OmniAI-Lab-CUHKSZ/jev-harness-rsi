"""Acquire available GPUs and supervise an initialized AppWorld experiment."""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path


from optimizer_batches import STAGES
from optimizer_sol import save
from optimizer_tools import ARCHIVE, read


WORKSPACE = Path(__file__).resolve().parents[1]
GPU_LIMIT = 6
LANES_PER_GPU = 2
RESOURCE_INTERVAL = 120
PROGRESS_INTERVAL = 3600


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def idle_devices(node, config):
    commands = [
        ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
    ]
    if 'host' in config:
        query = ' && '.join(map(shlex.join, commands))
        commands = [['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', '-i', config['identity'],
                     '-p', str(config['port']), config['user'] + '@' + config['host'], query]]
    try:
        outputs = [subprocess.run(args, capture_output=True, text=True, timeout=16, check=True).stdout
                   for args in commands]
        rows = [tuple(value.strip() for value in row) for row in csv.reader('\n'.join(outputs).splitlines())]
        busy = {row[0] for row in rows if len(row) == 2}
        devices = [row for row in rows if len(row) == 4]
        return [(node, gpu, int(free)) for gpu, uuid, free, util in devices
                if uuid not in busy and int(free) >= 58000 and int(util) <= 30]
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        print(stamp(), 'GPU query failed', node, type(exc).__name__, flush=True)
        return []


def start_engine(services, device, config):
    from jev_harness.transport import Worker

    node, gpu, free = device
    spec = deepcopy(config)
    args = spec['args']
    args[args.index('--gpu') + 1] = gpu
    args.extend(['--max-num-seqs', str(LANES_PER_GPU), '--cuda-graph'])
    spec['read_timeout'] = 810
    path = services / f'{node}_{gpu}'
    worker = Worker(spec, path.with_suffix('.stderr.log'))
    try:
        info = worker.request('info')
        worker.request('health')
        if (info['profile']['model'] != 'autotrust/JEV-27B' or info['decode_mode'] != 'cuda_graph'
                or info['max_num_seqs'] != LANES_PER_GPU):
            raise RuntimeError('Unexpected official Jev runtime')
        record = {key: info[key] for key in ('port', 'precision', 'max_num_seqs', 'decode_mode')}
        record.update(node=node, gpu=gpu, model=info['profile']['model'], free_mib_at_launch=free,
                      service_pid=info['service_pid'], ready_at=stamp())
        save(path.with_suffix('.json'), record)
        print(stamp(), 'CUDA Graph service ready', node, gpu, info['port'], flush=True)
        return worker, record
    except BaseException:
        close_engine(worker)
        raise


def close_engine(worker):
    try:
        worker.close()
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(stamp(), 'Worker close', type(exc).__name__, flush=True)


def progress(root, plan):
    batch_roots = sorted((root / 'rounds').glob('b[0-9][0-9]'))
    completed = [read(batch / 'completed.json') for batch in batch_roots if (batch / 'completed.json').is_file()]
    info = {'batches_complete': len(completed), 'batches_total': len(plan['batches'])}
    if (root / 'final.json').is_file():
        return {**info, 'step': 'finished', 'result': read(root / 'final.json')}
    if (root / 'selected.json').is_file():
        selected = read(root / 'selected.json')['selected']
        counts = {split: sum(1 for _ in (root / split / selected).glob('*/semantic/*/result.json'))
                  for split in ('test_normal', 'test_challenge')}
        return {**info, 'step': 'test', 'selected': selected, 'test_scored': counts}
    if (root / 'trained.json').is_file():
        candidates = read(root / 'trained.json')['candidates']
        counts = {version: sum(1 for _ in (root / 'dev' / version).glob('*/semantic/*/result.json'))
                  for version in dict.fromkeys(['start', *candidates])}
        return {**info, 'step': 'dev', 'dev_scored': counts}
    batch = root / 'rounds' / f'b{len(completed) + 1:02d}'
    initial = sum(1 for _ in (batch / 'initial').glob('*/semantic/*/result.json'))
    phases = []
    for path in batch.iterdir() if batch.is_dir() else ():
        stage, separator, number = path.name.partition('_category_')
        if path.is_dir() and stage in STAGES and (not separator or number.isdecimal()):
            phases.append((STAGES.index(stage), int(number) if separator else 1, path))
    phase = max(phases, key=lambda item: item[:2])[2] if phases else None
    return {**info, 'step': 'train', 'batch': batch.name, 'initial_scored': initial,
            'phase': phase.name if phase else None,
            'reviewed': sum(1 for _ in (phase / 'reviews').glob('*/review.json')) if phase else 0,
            'phase_turns': sum(1 for _ in phase.glob('turn_*.json')) if phase else 0}


def start_controller(root, archive, services, sol_provider):
    command = [sys.executable, '-X', 'utf8', '-u', str(WORKSPACE / 'appworld_jev/optimizer_campaign.py'),
               'run', '--out', str(root), '--services', str(services), '--archive-root', str(archive),
               '--sol-provider', sol_provider, '--semantic-judge', 'sol']
    with ((root / 'campaign.stdout.log').open('a', encoding='utf8') as stdout,
          (root / 'campaign.stderr.log').open('a', encoding='utf8') as stderr):
        process = subprocess.Popen(command, cwd=WORKSPACE, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr)
    print(stamp(), 'Campaign controller started', process.pid, flush=True)
    return process


def retire_engine(services, key, engines):
    worker, _ = engines.pop(key)
    (services / f'{key[0]}_{key[1]}.json').unlink(missing_ok=True)
    close_engine(worker)


def run(root, archive, sol_provider, *, gpu_limit=GPU_LIMIT):
    sys.path.insert(0, str(archive / 'deployment/src'))
    plan = read(root / 'plan.json')
    if (root / 'final.json').is_file():
        print(json.dumps(read(root / 'final.json'), indent=2, ensure_ascii=False))
        return 0
    nodes = read(archive / 'deployment/connections.json')['model_nodes']
    services = root / 'services'
    services.mkdir(exist_ok=True)
    engines, starting, retry_after = {}, {}, {}
    controller = None
    next_resource_check = next_hour = 0
    state = 'waiting_for_gpu'
    exit_code = None
    stderr_offset = 0
    resumed = 0
    with ThreadPoolExecutor(max_workers=gpu_limit) as boots, ThreadPoolExecutor(max_workers=len(nodes)) as probes:
        try:
            while True:
                now = time.monotonic()
                if controller is not None and controller.poll() is not None:
                    exit_code = controller.returncode
                    if exit_code == 0 and (root / 'final.json').is_file():
                        state = 'completed'
                        break
                    with (root / 'campaign.stderr.log').open('rb') as stderr:
                        end = stderr.seek(0, os.SEEK_END)
                        stderr.seek(max(stderr_offset, end - 24000))
                        failure = stderr.read().decode('utf8', 'replace')
                    transient = any(marker in failure for marker in (
                        'WorkerUnavailable', 'Connection refused', 'Connection reset', 'WinError 10054',
                        'Official environment or model timed out', 'returned non-zero exit status 2',
                    ))
                    if not transient or resumed >= 3:
                        state = 'controller_failed'
                        break
                    resumed += 1
                    controller = None
                    for key, (worker, _) in list(engines.items()):
                        try:
                            worker.request('health')
                        except (RuntimeError, OSError):
                            retire_engine(services, key, engines)
                    next_resource_check = now
                    print(stamp(), 'Resuming from saved runs after infrastructure failure', resumed, flush=True)

                changed = False
                for key, job in list(starting.items()):
                    if not job.done():
                        continue
                    del starting[key]
                    try:
                        engines[key] = job.result()
                    except Exception as exc:
                        retry_after[key] = now + 600
                        print(stamp(), 'Engine startup failed', *key, type(exc).__name__, str(exc), flush=True)
                    changed = True
                for key, (worker, _) in list(engines.items()):
                    if worker.process.poll() is not None:
                        retire_engine(services, key, engines)
                        changed = True

                slots = gpu_limit - len(engines) - len(starting)
                if slots and now >= next_resource_check:
                    available = [device for devices in probes.map(idle_devices, nodes, nodes.values())
                                 for device in devices if device[:2] not in engines and device[:2] not in starting
                                 and retry_after.get(device[:2], 0) <= now]
                    for device in sorted(available, key=lambda d: -d[2])[:slots]:
                        starting[device[:2]] = boots.submit(start_engine, services, device, nodes[device[0]])
                    next_resource_check = now + RESOURCE_INTERVAL
                    changed = True

                if controller is None and engines:
                    stderr = root / 'campaign.stderr.log'
                    stderr_offset = stderr.stat().st_size if stderr.exists() else 0
                    controller = start_controller(root, archive, services, sol_provider)
                    exit_code = None
                    changed = True
                state = 'running' if controller is not None else ('warming_up' if starting else 'waiting_for_gpu')
                hourly = now >= next_hour
                if changed or hourly:
                    status = {'time': stamp(), 'state': state, 'launch_pid': os.getpid(),
                              'controller_pid': controller.pid if controller else None,
                              'gpu_limit': gpu_limit, 'lanes_per_gpu': LANES_PER_GPU, 'decode_mode': 'cuda_graph',
                              'services': [record for _, record in engines.values()],
                              'warming_up': [f'{node}:{gpu}' for node, gpu in starting],
                              'progress': progress(root, plan)}
                    save(root / 'run_status.json', status)
                    if hourly:
                        with (root / 'hourly.jsonl').open('a', encoding='utf8') as log:
                            log.write(json.dumps(status, ensure_ascii=False) + '\n')
                        print(stamp(), 'Hourly progress', state, len(engines), status['progress'], flush=True)
                        next_hour = now + PROGRESS_INTERVAL
                time.sleep(10)
        finally:
            if controller is not None and controller.poll() is None:
                controller.terminate()
                controller.wait()
            for job in starting.values():
                try:
                    worker, record = job.result()
                    engines[record['node'], record['gpu']] = (worker, record)
                except Exception:
                    continue
            for key in list(engines):
                retire_engine(services, key, engines)
            save(root / 'run_status.json', {'time': stamp(), 'state': state, 'controller_exit': exit_code,
                                            'progress': progress(root, plan)})
    return 0 if state == 'completed' else (exit_code or 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Initialized campaign directory')
    parser.add_argument('--archive-root', type=Path, default=ARCHIVE)
    parser.add_argument('--sol-provider', choices=('auto', 'api', 'account'), default='auto')
    parser.add_argument('--gpu-limit', type=int, choices=range(1, GPU_LIMIT + 1), default=GPU_LIMIT)
    args = parser.parse_args()
    sys.exit(run(args.out.resolve(), args.archive_root.resolve(), args.sol_provider, gpu_limit=args.gpu_limit))
