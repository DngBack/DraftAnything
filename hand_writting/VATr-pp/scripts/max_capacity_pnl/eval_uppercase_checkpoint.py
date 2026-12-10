"""Run the uppercase benchmark on saved GAN weights while training continues."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import time

import torch

from train_vietnamese import CRNN, Generator, load_manifest, model_args, strLabelConverter
from util.vietnamese_uppercase import UppercaseBenchmark


REPO = Path(__file__).resolve().parents[2]


def evaluate_latest(run_dir, output, device, benchmark_class=UppercaseBenchmark):
    # Pin the complete checkpoint by inode even if training replaces last.pth.
    with tempfile.TemporaryDirectory(prefix='.evaluation-', dir=output) as directory:
        staging = Path(directory)
        snapshot = staging / 'checkpoint.pth'
        os.link(run_dir / 'last.pth', snapshot)
        stat = snapshot.stat()
        state = torch.load(snapshot, map_location='cpu', mmap=True, weights_only=False)
        step = state['step']
        report = f'benchmark_{step:06d}.json'
        if (output / report).exists():
            print(f'{benchmark_class.label.capitalize()} benchmark for step {step} already exists', flush=True)
            return stat.st_ino, stat.st_mtime_ns

        config = state['config']
        manifest_path = REPO / config['manifest']
        fingerprint = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        manifest = load_manifest(manifest_path)
        if state['stage'] != 'gan' or state['manifest_sha256'] != fingerprint or state['alphabet'] != manifest['alphabet']:
            raise ValueError('Checkpoint does not match the GAN manifest')

        legacy_layout = config['legacy_generator_layout']
        cfg = model_args(manifest, device, config.get('query_position', not legacy_layout))
        cfg.correct_style_layout = not legacy_layout
        for name, default in [('hidden_dim', 512), ('nheads', 8), ('dim_feedforward', 512),
                              ('enc_layers', 3), ('dec_layers', 3), ('dropout', .1)]:
            setattr(cfg, name, config.get(name, default))
        if config.get('glyph_ablation'):
            glyph_path = REPO / config['glyph_ablation']
            if hashlib.sha256(glyph_path.read_bytes()).hexdigest() != config['glyph_sha256']:
                raise ValueError('Glyph file has changed since training')
            cfg.glyph_path = str(glyph_path)
            cfg.glyph_canvas = config['glyph_canvas']
            cfg.glyph_encoder = config['glyph_encoder']

        generator = Generator(cfg).to(device).eval()
        generator.load_state_dict(state['model']['G'], strict=True)
        del state
        ocr = CRNN(cfg).to(device).eval()
        ocr.load_state_dict(torch.load(run_dir / 'benchmark_ocr.pth', map_location='cpu', weights_only=True))
        converter = strLabelConverter(manifest['alphabet'])
        print(f'Evaluating saved step {step}', flush=True)
        benchmark = benchmark_class(manifest, config['num_examples'], staging, device)
        benchmark.render(generator, ocr, converter, step)
        for artifact in staging.iterdir():
            if artifact.name not in {report, snapshot.name}:
                artifact.replace(output / artifact.name)
        (staging / report).replace(output / report)
        print(f'Report: {output / report}', flush=True)
        return stat.st_ino, stat.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Training output directory containing last.pth')
    parser.add_argument('--watch', action='store_true', help='Evaluate new saved checkpoints as they appear')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    checkpoint = run_dir / 'last.pth'
    if not checkpoint.is_file():
        parser.error(f'No saved checkpoint at {checkpoint}')
    output = run_dir / 'uppercase_live'
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    signature = None
    with (output / '.eval.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'An uppercase evaluator is already running for {run_dir}')
        try:
            while True:
                stat = checkpoint.stat()
                if signature != (stat.st_ino, stat.st_mtime_ns):
                    signature = evaluate_latest(run_dir, output, 'cpu')
                if not args.watch:
                    break
                time.sleep(20)
        except KeyboardInterrupt:
            return


if __name__ == '__main__':
    main()
