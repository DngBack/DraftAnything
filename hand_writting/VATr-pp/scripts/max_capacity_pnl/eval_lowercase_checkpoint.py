"""Evaluate PnL lowercase gaps once, on CPU, using the latest saved GAN checkpoint."""
import argparse
import fcntl
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Training directory containing last.pth and benchmark_ocr.pth')
    parser.add_argument('--output', type=Path, help='Output directory (default: RUN_DIR/lowercase_offline)')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not (run_dir / 'last.pth').is_file():
        parser.error(f'No saved checkpoint at {run_dir / "last.pth"}')

    # FixedBenchmark also snapshots CUDA RNG when GPUs are visible.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch

    from eval_uppercase_checkpoint import evaluate_latest
    from util.vietnamese_lowercase import LowercaseBenchmark

    output = (args.output or run_dir / 'lowercase_offline').resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (output / '.eval.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'An evaluator is already writing to {output}')
        evaluate_latest(run_dir, output, 'cpu', benchmark_class=LowercaseBenchmark)


if __name__ == '__main__':
    main()
