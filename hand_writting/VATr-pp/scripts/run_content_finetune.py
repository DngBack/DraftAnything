"""Matched content-first pilot: frozen writer, old real images versus HAT union."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'runs/weights_upload_261114/component_176500.pth')
    parser.add_argument('--manifest', type=Path, default=ROOT/'files/vietnamese_content_v1/manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/content_first_261117/pilot')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = os.open(args.output/'launcher.lock', os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output/'plan.json').exists():
        raise FileExistsError('Choose a fresh output; do not overwrite a pilot')
    trials = []
    for name, hat in [('A_old_images', False), ('B_hat_images', True)]:
        output = args.output/name
        command = [sys.executable, '-u', str(ROOT/'train_vietnamese.py'), '--stage', 'gan',
                   '--manifest', str(args.manifest.resolve()), '--finetune-from', str(args.source.resolve()),
                   '--output', str(output), '--steps', str(args.steps), '--batch-size', '8',
                   '--num-examples', '15', '--workers', '2', '--lr', '2e-5', '--encoder-lr', '5e-6',
                   '--d-lr', '1e-5', '--ocr-weight', '4', '--freeze-ocr', '--freeze-writer',
                   '--hat-support', 'self-repeat', '--hat-real-fraction', '.35', '--hat-fraction', '.35',
                   '--rare-fraction', '.3', '--text-sampler', 'component', '--expanded-benchmark',
                   '--benchmark-every', '250', '--eval-every', '250', '--save-every', '250',
                   '--log-every', '25', '--keep-checkpoints', '1', '--best-window', '3',
                   '--gpu-memory-gb', '12', '--verify-frozen-state', '--seed', '742']
        if hat:
            command.append('--include-hat-real')
        trials.append({'name': name, 'command': command, 'output': str(output), 'state': 'prepared'})
    plan = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source': str(args.source.resolve()), 'steps_per_trial': args.steps,
            'optimizer_policy': 'Fresh Adam in both trials; same strict pretrained G/D/W/R weights',
            'selection': {'panel': 'fixed expanded validation, 600 images',
                          'gate': 'B endpoint CER below both A endpoint and source; B other-group CER no more than source+0.01; uppercase CER below A and source',
                          'note': 'Proxy gate only; visual inspection still required. No automatic long run or promotion.'},
            'trials': trials}
    write(args.output/'plan.json', plan)
    for relative in ['train_vietnamese.py', 'data/vietnamese.py', 'scripts/prepare_content_finetune.py',
                     'scripts/run_content_finetune.py', 'util/vietnamese_benchmark.py', 'util/vietnamese_longtail.py']:
        destination = args.output/'code'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, destination)
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2)); return
    active = []
    def stop(signum, frame):
        for trial, process, handle in active:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        plan['state'] = 'interrupted'; write(args.output/'status.json', plan)
        raise SystemExit(130)
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    for trial in trials:
        output = Path(trial['output']); output.mkdir()
        shutil.copy2(args.source.parent/'benchmark_ocr.pth', output/'benchmark_ocr.pth')
        handle = (output/'train.log').open('w')
        process = subprocess.Popen(trial['command'], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        trial.update(state='running', pid=process.pid)
        active.append((trial, process, handle))
    plan['state'] = 'running'; write(args.output/'status.json', plan)
    while any(process.poll() is None for _, process, _ in active):
        for trial, process, _ in active:
            code = process.poll()
            if code is not None:
                trial.update(state='complete' if code == 0 else 'failed', exit_code=code)
        write(args.output/'status.json', plan)
        time.sleep(5)
    for trial, process, handle in active:
        handle.close(); code = process.returncode
        trial.update(state='complete' if code == 0 else 'failed', exit_code=code)
    plan['state'] = 'complete' if all(t['exit_code'] == 0 for t in trials) else 'failed'
    write(args.output/'status.json', plan)
    print(json.dumps({'state': plan['state'], 'trials': [{k:t[k] for k in ('name', 'state', 'exit_code')} for t in trials]}))
    if plan['state'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
