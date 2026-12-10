"""Stage 0 (plan 261117_plan_03, section 4): align each arm's glyph encoder to the source table.

Teacher: the source checkpoint's U16 Linear table T[c] = W_src u16[c] + b_src, including the
padding row. Student: the arm's encoder (Linear or GlyphCNN) on the arm's glyphs on the
common 128 canvas. Same seed, optimizer and budget for every arm; no augmentation.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models.glyph_encoders import parameter_count
from models.unifont_module import UnifontModule
from research.glyph_resolution.initialization import encoder_digest, reset_glyph_encoder

ROOT = Path(__file__).resolve().parents[2]
GATE = dict(mean_cosine=0.99, max_relative_norm_error=0.05, nearest_neighbor_match=1.0)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def teacher_table(source, manifest, device):
    """Exact embedding table the source decoder was trained with."""
    state = source['model']['G']
    weight, bias = state['query_embed.linear.weight'], state['query_embed.linear.bias']
    module = UnifontModule(weight.shape[0], manifest['alphabet'], device=device, glyph_path=manifest['glyph_path']).to(device)
    module.linear.load_state_dict({'weight': weight, 'bias': bias})
    with torch.no_grad():
        return module.embedding_table().detach()


def table_metrics(student, teacher):
    cosine = F.cosine_similarity(student, teacher, dim=-1)
    relative = (student.norm(dim=-1)-teacher.norm(dim=-1)).abs()/teacher.norm(dim=-1).clamp_min(1e-8)
    # Nearest teacher row for every student row (non-padding rows).
    distances = torch.cdist(student[1:], teacher[1:])
    match = distances.argmin(1) == torch.arange(len(teacher)-1, device=teacher.device)
    return dict(mean_cosine=float(cosine[1:].mean()), min_cosine=float(cosine[1:].min()),
                padding_cosine=float(cosine[0]), max_relative_norm_error=float(relative[1:].max()),
                mean_relative_norm_error=float(relative[1:].mean()), nearest_neighbor_match=int(match.sum())/int(match.numel()),
                relative_mse=float(((student-teacher)**2).sum(-1).div(teacher.pow(2).sum(-1).clamp_min(1e-8)).mean()))


def duplicate_rows(inputs):
    """Mask of non-padding rows whose glyph bitmap is shared with another non-padding row."""
    _, inverse, counts = torch.unique(inputs[1:], dim=0, return_inverse=True, return_counts=True)
    return torch.cat([torch.zeros(1, dtype=torch.bool, device=inputs.device), counts[inverse] > 1])


def distinct_metrics(student, teacher, duplicated):
    keep = ~duplicated
    keep[0] = False
    cosine = F.cosine_similarity(student, teacher, dim=-1)[keep]
    relative = ((student.norm(dim=-1)-teacher.norm(dim=-1)).abs()/teacher.norm(dim=-1).clamp_min(1e-8))[keep]
    nearest = torch.cdist(student[1:], teacher[1:]).argmin(1)
    match = (nearest == torch.arange(len(teacher)-1, device=teacher.device))[keep[1:]]
    return dict(rows=int(keep.sum()), mean_cosine=float(cosine.mean()), min_cosine=float(cosine.min()),
                max_relative_norm_error=float(relative.max()), nearest_neighbor_match=int(match.sum())/int(match.numel()))


def passes(metrics):
    return (metrics['mean_cosine'] >= GATE['mean_cosine'] and
            metrics['max_relative_norm_error'] <= GATE['max_relative_norm_error'] and
            metrics['nearest_neighbor_match'] >= GATE['nearest_neighbor_match'])


def gate_exception(metrics, design_rank, symbols, distinct, duplicate_chars):
    """Structural reasons a gate miss is unavoidable; the arm must still pass the CER@0 gate in training."""
    if passes(metrics):
        return None
    if distinct is not None and passes(distinct):
        return (f'{len(duplicate_chars)} characters share identical glyph bitmaps with another character '
                f'({"".join(duplicate_chars)}); no encoder can separate identical inputs. Gate passes on the '
                f'{distinct["rows"]} distinct rows. This is the information loss the arm is designed to measure.')
    if design_rank is not None and design_rank < symbols:
        return (f'Linear on rank-deficient glyph design ({design_rank}/{symbols}): composed vector glyphs are '
                'additive, so no Linear map reproduces the U16 teacher exactly; this is the least-squares optimum.')
    return None


def align(source_path, manifest_path, glyph_path, encoder, output, seed=742, steps=3000, lr=1e-3,
          canvas=128, device='cuda', log_every=250):
    manifest = json.loads(Path(manifest_path).read_text())
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    if source['alphabet'] != manifest['alphabet']:
        raise ValueError('Source/manifest alphabet mismatch')
    teacher = teacher_table(source, manifest, device)
    student = UnifontModule(teacher.shape[1], manifest['alphabet'], device=device, glyph_path=str(glyph_path),
                            glyph_canvas=canvas, projection=encoder).to(device)
    reset_glyph_encoder(student, seed)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    indices = torch.arange(teacher.shape[0], device=device)
    teacher_norm = teacher.pow(2).sum(-1).clamp_min(1e-8)
    history, begun = [], time.monotonic()
    method = 'relative MSE + (1 - cosine), full batch, Adam + cosine LR'
    design_rank = None
    if encoder == 'linear':
        # The table is exactly reachable: minimum-norm least squares on [glyph, 1] -> teacher.
        method = 'closed-form minimum-norm least squares on [glyph, 1] (float64); Linear has an exact solution'
        with torch.no_grad():
            design = torch.cat([student.symbols_repr[indices].double(),
                                torch.ones(len(indices), 1, device=device, dtype=torch.float64)], 1)
            solution = torch.linalg.pinv(design) @ teacher.double()
            design_rank = int(torch.linalg.matrix_rank(design))
            student.linear.weight.copy_(solution[:-1].T.float())
            student.linear.bias.copy_(solution[-1].float())
        steps = 0
    for step in range(1, steps+1):
        embedding = student.encode_indices(indices)
        loss = ((embedding-teacher)**2).sum(-1).div(teacher_norm).mean() + (1-F.cosine_similarity(embedding, teacher, dim=-1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % log_every == 0 or step == steps:
            history.append(dict(step=step, loss=float(loss.detach()), seconds=time.monotonic()-begun))
    with torch.no_grad():
        student._table_cache = None
        table = student.embedding_table()
        metrics = table_metrics(table, teacher)
        duplicated = duplicate_rows(student.symbols_repr)
        distinct = distinct_metrics(table, teacher, duplicated) if duplicated.any() else None
    duplicate_chars = [manifest['alphabet'][i-1] for i in duplicated.nonzero().flatten().tolist()]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    record = dict(source=str(Path(source_path).resolve()), source_sha256=sha(source_path), source_step=source['step'],
                  glyph_path=str(Path(glyph_path).resolve()), glyph_sha256=sha(glyph_path), encoder=encoder,
                  canvas=canvas, seed=seed, steps=steps, lr=lr, loss=method,
                  parameters=parameter_count(student), encoder_sha256=encoder_digest(student),
                  metrics=metrics, gate=GATE, passed=passes(metrics), history=history,
                  design_rank=design_rank, symbols=int(teacher.shape[0]),
                  duplicate_glyph_chars=''.join(duplicate_chars), distinct_row_metrics=distinct,
                  gate_exception=gate_exception(metrics, design_rank, teacher.shape[0], distinct, duplicate_chars),
                  seconds=time.monotonic()-begun, torch=str(torch.__version__))
    torch.save(dict(state_dict=state, record=record), output)
    output.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return record


def align_matrix(artifacts, output, seeds, **kwargs):
    """Align every encoder-matrix arm for every seed: output/{arm}_seed{seed}.pth."""
    from research.glyph_resolution.arms import ENCODER_ARMS
    meta = json.loads((Path(artifacts)/'manifest.json').read_text())
    rows = []
    for seed in seeds:
        for arm, (glyph_arm, encoder) in ENCODER_ARMS.items():
            target = Path(output)/f'{arm}_seed{seed}.pth'
            record = (torch.load(target, map_location='cpu', weights_only=False)['record'] if target.exists() else
                      align(glyph_path=meta['arms'][glyph_arm]['path'], encoder=encoder, output=target, seed=seed, **kwargs))
            rows.append(dict(arm=arm, seed=seed, passed=record['passed'], gate_exception=record['gate_exception'],
                             design_rank=record['design_rank'], parameters=record['parameters'],
                             seconds=record['seconds'], **record['metrics']))
            print(json.dumps(rows[-1]), flush=True)
    (Path(output)/'alignment_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT/'runs/continuation_200k_v1/best.pth')
    p.add_argument('--manifest', type=Path, default=ROOT/'files/vietnamese/manifest.json')
    p.add_argument('--glyph', type=Path, help='Single arm: glyph pickle')
    p.add_argument('--encoder', choices=['linear', 'cnn'], help='Single arm: encoder')
    p.add_argument('--output', type=Path, required=True, help='Single arm: .pth file; with --matrix: directory')
    p.add_argument('--matrix', type=Path, help='Glyph artifact directory; align all encoder-matrix arms')
    p.add_argument('--seeds', type=int, nargs='+', default=[742])
    p.add_argument('--seed', type=int, default=742)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if a.matrix:
        rows = align_matrix(a.matrix, a.output, a.seeds, source_path=a.source, manifest_path=a.manifest,
                            steps=a.steps, lr=a.lr, device=a.device)
        failed = [r['arm'] for r in rows if not r['passed'] and not r['gate_exception']]
        if failed:
            raise SystemExit(f'Alignment gate G0 failed: {failed}')
        return
    if not (a.glyph and a.encoder):
        p.error('--glyph and --encoder required without --matrix')
    record = align(a.source, a.manifest, a.glyph, a.encoder, a.output, a.seed, a.steps, a.lr, device=a.device)
    print(json.dumps({k: record[k] for k in ('encoder', 'parameters', 'metrics', 'passed', 'design_rank', 'seconds')}, indent=2))
    if not record['passed'] and not record['gate_exception']:
        raise SystemExit('Alignment gate G0 failed')
    if record['gate_exception']:
        print('WARNING:', record['gate_exception'])


if __name__ == '__main__':
    main()
