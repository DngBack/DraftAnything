"""Throughput/memory sweep over batch sizes for the encoder-matrix GAN fine-tune (smoke only).

Each (arm, batch size) runs the real trainer for a few steps with benchmarks disabled. Reports
steady-state seconds/step, samples/s, data-wait fraction, peak CUDA memory and sampled GPU
utilization. Stops increasing batch size for an arm after the first out-of-memory failure.
Not a quality experiment: batch size also changes optimization and must be fixed per protocol.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from research.glyph_resolution.arms import ENCODER_ARMS

ROOT = Path(__file__).resolve().parents[2]


class GpuSampler(threading.Thread):
    def __init__(self, index=0, interval_ms=250):
        super().__init__(daemon=True)
        self.samples, self.stop_flag = [], threading.Event()
        self.command = ['nvidia-smi', f'--id={index}', '--query-gpu=utilization.gpu,memory.used',
                        '--format=csv,noheader,nounits', f'-lms={interval_ms}']

    def run(self):
        process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
        while not self.stop_flag.is_set():
            line = process.stdout.readline()
            if not line:
                break
            util, memory = (float(x) for x in line.strip().split(','))
            self.samples.append((time.monotonic(), util, memory))
        process.terminate()

    def stop(self):
        self.stop_flag.set()


def trial(args, arm, batch, folder):
    glyph_arm, encoder = ENCODER_ARMS[arm]
    meta = json.loads((args.artifacts/'manifest.json').read_text())
    source_cfg = torch.load(args.source, map_location='cpu', weights_only=False)['config']
    command = [sys.executable, '-u', str(ROOT/'train_vietnamese.py'), '--stage', 'gan', '--manifest', str(args.manifest),
               '--finetune-from', str(args.source), '--glyph-ablation', meta['arms'][glyph_arm]['path'],
               '--glyph-canvas', '128', '--glyph-encoder', encoder,
               '--glyph-init', str(args.align_dir/f'{arm}_seed{args.seed}.pth'), '--output', str(folder),
               '--steps', str(args.steps), '--seed', str(args.seed), '--workers', str(args.workers),
               '--gpu-memory-gb', '0', '--batch-size', str(batch), '--benchmark-every', '0',
               '--eval-every', str(10**9), '--save-every', str(10**9), '--log-every', '1']
    for key in ('num_examples', 'lr', 'encoder_lr', 'd_lr', 'writer_lr', 'ocr_weight', 'writer_weight',
                'hat_fraction', 'rare_fraction', 'text_sampler'):
        if source_cfg.get(key) is not None:
            command += ['--'+key.replace('_', '-'), str(source_cfg[key])]
    for key in ('freeze_ocr', 'freeze_writer', 'no_hat', 'include_hat_real'):
        if source_cfg.get(key):
            command.append('--'+key.replace('_', '-'))
    if not source_cfg['legacy_generator_layout']:
        command.append('--adapt-generator-layout')
    if args.tf32:
        command.append('--tf32')
    sampler = GpuSampler(args.gpu_index)
    sampler.start()
    marks, steps = {}, []
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'train.log').open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            if line.startswith('{"') and '"step"' in line and '"G_OCR"' in line:
                record = json.loads(line)
                steps.append(record)
                if record['step'] == args.warmup:
                    marks['start'] = time.monotonic()
                if record['step'] == args.steps:
                    marks['end'] = time.monotonic()
        process.wait()
    sampler.stop()
    for checkpoint in folder.glob('*.pth'):
        checkpoint.unlink()  # ~1.4 GB each; the sweep only needs logs and profile.json
    text = (folder/'train.log').read_text()
    out_of_memory = 'OutOfMemoryError' in text or 'CUDA out of memory' in text
    result = dict(arm=arm, encoder=encoder, batch_size=batch, workers=args.workers, tf32=args.tf32,
                  exit_code=process.returncode, out_of_memory=out_of_memory)
    if process.returncode or len(steps) < args.steps:
        result['error_tail'] = text[-1500:]
        return result
    steady = [s for s in steps if s['step'] > args.warmup]
    window = steps[-1]['seconds'] - next(s['seconds'] for s in steps if s['step'] == args.warmup)
    seconds_per_step = window/len(steady)
    data = sum(s['data_seconds'] for s in steady)
    util = [u for t, u, _ in sampler.samples if marks.get('start', 0) <= t <= marks.get('end', 0)]
    memory = [m for t, _, m in sampler.samples if marks.get('start', 0) <= t <= marks.get('end', 0)]
    profile = json.loads((folder/'profile.json').read_text())
    result.update(seconds_per_step=seconds_per_step, samples_per_second=batch/seconds_per_step,
                  data_fraction=data/window, gpu_util_mean=sum(util)/len(util) if util else None,
                  gpu_util_samples=len(util), nvidia_smi_memory_mib_max=max(memory) if memory else None,
                  peak_allocated_gib=profile['peak_allocated_bytes']/2**30, peak_reserved_gib=profile['peak_reserved_bytes']/2**30)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, default=ROOT.parent/'artifacts/glyph_resolution_v4')
    p.add_argument('--source', type=Path, default=ROOT/'runs/continuation_200k_v1/best.pth')
    p.add_argument('--manifest', type=Path, default=ROOT/'files/vietnamese/manifest.json')
    p.add_argument('--align-dir', type=Path, default=ROOT/'runs/glyph_cnn_261117/align')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arms', nargs='+', default=['C-V128', 'L-V128'])
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[8, 16, 32, 64, 128, 256])
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--tf32', action='store_true')
    p.add_argument('--seed', type=int, default=742)
    p.add_argument('--gpu-index', type=int, default=0)
    a = p.parse_args()
    if a.warmup >= a.steps:
        p.error('warmup must be smaller than steps')
    for key in ('artifacts', 'source', 'manifest', 'align_dir', 'output'):
        setattr(a, key, getattr(a, key).resolve())
    a.output.mkdir(parents=True, exist_ok=True)
    results_path = a.output/'sweep.jsonl'
    for arm in a.arms:
        for batch in sorted(a.batch_sizes):
            tag = f'{arm}_bs{batch}_w{a.workers}' + ('_tf32' if a.tf32 else '')
            result = trial(a, arm, batch, a.output/tag)
            with results_path.open('a') as f:
                f.write(json.dumps(result, ensure_ascii=False)+'\n')
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items() if k != 'error_tail'}), flush=True)
            if result['exit_code']:
                if not result['out_of_memory']:
                    print(result.get('error_tail', ''), flush=True)
                break


if __name__ == '__main__':
    main()
