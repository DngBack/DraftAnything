"""Sequential matched native-GAN pilot; never selects or evaluates natural test."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import signal
import time

import torch
from research.glyph_resolution.prepare import ARMS, sha, write

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--source',type=Path,default=ROOT/'runs/continuation_200k_v1/best.pth')
    p.add_argument('--manifest',type=Path,default=ROOT/'files/vietnamese/manifest.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--eval-every',type=int,default=25)
    p.add_argument('--seeds',type=int,nargs='+',default=[742])
    p.add_argument('--expanded-benchmark',action='store_true')
    p.add_argument('--matrix',choices=['resolution','encoder'],default='resolution',help='resolution: plan_01 six arms; encoder: plan_03 five arms')
    p.add_argument('--align-dir',type=Path,help='Encoder matrix: output directory of align.py --matrix')
    p.add_argument('--arms',nargs='+',help='Subset of arms (default: all arms of the matrix)')
    p.add_argument('--batch-size',type=int,help='Override the source batch size (default: keep source)')
    p.add_argument('--gpu-memory-gb',type=float,default=12.,help='Per-process CUDA cap; 0 disables the cap')
    p.add_argument('--uppercase-benchmark',action='store_true')
    p.add_argument('--tf32',action='store_true')
    p.add_argument('--workers',type=int,default=0,help='DataLoader workers; inputs stay identical across arms (checked by report)')
    p.add_argument('--wall-budget-seconds',type=int,help='Hard wall cap across all GPU children; includes setup time')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    invocation_started=time.monotonic()
    if a.wall_budget_seconds is not None and a.wall_budget_seconds<1:p.error('Positive wall budget required')
    if a.steps<1 or a.eval_every<1 or len(set(a.seeds))!=len(a.seeds):
        p.error('Positive budgets and unique seeds required')
    for k in ('artifacts','source','manifest','output'):setattr(a,k,getattr(a,k).resolve())
    if a.output.exists():raise FileExistsError('Choose a fresh output; never overwrite a trial')
    meta=json.loads((a.artifacts/'manifest.json').read_text())
    if meta['source_manifest_sha256']!=sha(a.manifest):raise ValueError('Audit data manifest mismatch')
    from research.glyph_resolution.arms import ENCODER_ARMS
    matrix={arm:(arm,'linear') for arm in ARMS} if a.matrix=='resolution' else dict(ENCODER_ARMS)
    if a.arms:
        unknown=set(a.arms)-set(matrix)
        if unknown:p.error(f'Unknown arms for {a.matrix} matrix: {sorted(unknown)}')
        matrix={k:v for k,v in matrix.items() if k in a.arms}
    if a.matrix=='encoder':
        if not a.align_dir:p.error('Encoder matrix requires --align-dir')
        a.align_dir=a.align_dir.resolve()
        for seed in a.seeds:
            for arm in matrix:
                record=torch.load(a.align_dir/f'{arm}_seed{seed}.pth',map_location='cpu',weights_only=False)['record']
                if not (record['passed'] or record['gate_exception']):raise ValueError(f'Alignment gate failed: {arm}/{seed}')
    for arm in {g for g,_ in matrix.values()}:
        row=meta['arms'][arm]
        if row['empty_unexpected'] or (arm!='U16' and row['border_contacts']):
            raise ValueError(f'Unresolved blank/clipped glyph audit: {arm}')
        if sha(row['path'])!=row['sha256']:raise ValueError('Glyph artifact changed')
    state=torch.load(a.source,map_location='cpu',weights_only=False)
    cfg=state['config']
    if state['stage']!='gan' or not {'G','D','W','R'}<=state['model'].keys():
        raise ValueError('Complete native GAN checkpoint required')
    if state['manifest_sha256']!=sha(a.manifest):raise ValueError('Checkpoint/data mismatch')
    for key in ('hat_content_weight','paired_feature_weight','paired_pixel_weight'):
        if cfg.get(key,0):raise ValueError('Source uses extra supervision: '+key)
    source_step=state['step'];del state
    a.output.mkdir(parents=True)
    lock=(a.output/'launcher.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    trials=[]
    # Keep native loss/sampler/layout configuration; only glyph representation changes.
    options=['batch_size','num_examples','lr','encoder_lr','d_lr','writer_lr','ocr_weight',
             'writer_weight','hat_fraction','rare_fraction','text_sampler']
    for seed in a.seeds:
        for arm,(glyph_arm,encoder) in matrix.items():
            folder=a.output/f'{arm}_seed{seed}'
            init=(['--reset-glyph-projection'] if a.matrix=='resolution' else
                  ['--glyph-encoder',encoder,'--glyph-init',str(a.align_dir/f'{arm}_seed{seed}.pth')])
            command=[sys.executable,'-u',str(ROOT/'train_vietnamese.py'),'--stage','gan',
                     '--manifest',str(a.manifest),'--finetune-from',str(a.source),
                     '--glyph-ablation',meta['arms'][glyph_arm]['path'],'--glyph-canvas','128',
                     *init,'--output',str(folder),'--steps',str(a.steps),
                     '--seed',str(seed),'--workers',str(a.workers),'--gpu-memory-gb',str(a.gpu_memory_gb),
                     '--eval-every',str(a.eval_every),'--save-every',str(a.eval_every),
                     '--benchmark-every',str(a.eval_every),'--best-window','3',
                     '--log-every','5','--verify-frozen-state','--trace-training-inputs']
            for key in options:
                value=cfg.get(key, 'legacy' if key=='text_sampler' else None)
                if key=='batch_size' and a.batch_size:value=a.batch_size
                if value is not None:command += ['--'+key.replace('_','-'),str(value)]
            for key in ('freeze_ocr','freeze_writer','no_hat','include_hat_real'):
                if cfg.get(key,False):command.append('--'+key.replace('_','-'))
            if not cfg['legacy_generator_layout']:command.append('--adapt-generator-layout')
            if not cfg['gradient_balance']:command.append('--no-gradient-balance')
            if not cfg['crop_discriminator']:command.append('--no-crop-discriminator')
            if a.expanded_benchmark:command.append('--expanded-benchmark')
            if a.uppercase_benchmark:command.append('--uppercase-benchmark')
            if a.tf32:command.append('--tf32')
            trials.append(dict(arm=arm,glyph_arm=glyph_arm,encoder=encoder,seed=seed,output=str(folder),command=command,state='prepared'))
    commit=subprocess.check_output(['git','-c','safe.directory=/home/bachdx2/DraftAnything','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan=dict(created_utc=now(),state='prepared',source=str(a.source),source_sha256=sha(a.source),
              source_step=source_step,manifest_sha256=sha(a.manifest),glyph_manifest_sha256=sha(a.artifacts/'manifest.json'),
              wall_budget_seconds=a.wall_budget_seconds, rng_policy='SHA256(seed, outer_step, batch/phase); native crop; full phase trace',
              commit=commit,torch=str(torch.__version__),python=sys.version,seeds=a.seeds,steps=a.steps,trials=trials,
              matrix=a.matrix,align_dir=str(a.align_dir) if a.align_dir else None,
              selection='Fixed-budget last + best current checkpoint by three-evaluation rolling dev supervisor CER',
              limitation='Pilot feasibility and small development OCR proxy only; no test or human quality conclusion')
    code_files=['train_vietnamese.py','models/model.py','models/unifont_module.py','data/vietnamese.py',
                'util/vietnamese_benchmark.py','research/glyph_resolution/prepare.py',
                'research/glyph_resolution/initialization.py','research/glyph_resolution/run.py',
                'research/glyph_resolution/evaluate.py','research/glyph_resolution/protocol.py',
                'research/glyph_resolution/report.py','research/glyph_resolution/supervise.py',
                'research/glyph_resolution/align.py','research/glyph_resolution/arms.py',
                'models/glyph_encoders.py','util/vietnamese_uppercase.py']
    plan['code_sha256']={f:sha(ROOT/f) for f in code_files}
    for f in code_files:
        target=a.output/'code'/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,target)
    write(a.output/'plan.json',plan)
    if not a.execute:
        print(a.output/'plan.json');return
    for trial in trials:
        remaining=None if a.wall_budget_seconds is None else a.wall_budget_seconds-(time.monotonic()-invocation_started)
        if remaining is not None and remaining<=0:
            plan['state']='budget_exhausted';write(a.output/'status.json',plan);return
        folder=Path(trial['output']);folder.mkdir()
        trial.update(state='running',started_utc=now());plan['state']='running'
        write(a.output/'status.json',plan)
        print(now(),'START',trial['arm'],trial['seed'],flush=True)
        with (folder/'train.log').open('w') as log:
            result=subprocess.Popen(trial['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                result.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                result.send_signal(signal.SIGINT)
                try:result.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    result.kill();result.wait()
                trial.update(state='budget_exhausted',exit_code=result.returncode,finished_utc=now())
                plan['state']='budget_exhausted';write(a.output/'status.json',plan);return
        trial.update(state='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,finished_utc=now())
        write(a.output/'status.json',plan)
        if result.returncode:
            plan['state']='failed';write(a.output/'status.json',plan);raise SystemExit(result.returncode)
        print(now(),'END',trial['arm'],flush=True)
    if sha(a.source)!=plan['source_sha256']:raise RuntimeError('Source changed')
    plan.update(state='completed',finished_utc=now(),source_unchanged=True)
    write(a.output/'status.json',plan)


if __name__=='__main__':main()
