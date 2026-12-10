"""Finish feasibility, then run one matched longer pilot within a hard wall budget."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from research.glyph_resolution.prepare import write
from research.glyph_resolution.report import report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--total-hours',type=float,default=6.)
    p.add_argument('--budget-start-utc',help='Include earlier diagnostic runs in the wall budget')
    a=p.parse_args()
    plan=json.loads((a.initial/'plan.json').read_text())
    started=__import__('datetime').datetime.fromisoformat(a.budget_start_utc or plan['created_utc']).timestamp()
    deadline=started+a.total_hours*3600
    def status(state,**extra):
        write(a.initial/'supervisor_status.json',dict(state=state,deadline_utc=__import__('datetime').datetime.fromtimestamp(deadline,__import__('datetime').timezone.utc).isoformat(),**extra))
    status('waiting_initial_pilot')
    while True:
        if time.time()>=deadline:status('budget_exhausted');return
        current=json.loads((a.initial/'status.json').read_text())
        if current['state']=='completed':break
        if current['state'] in ('failed','budget_exhausted','interrupted'):
            status('initial_pilot_failed',initial_state=current['state']);return
        time.sleep(10)
    report(a.initial)
    checks=json.loads((a.initial/'pilot_report.json').read_text())['checks']
    if checks['completed']!=checks['planned'] or not all(checks[k] for k in ('identical_projection_per_seed','identical_training_inputs_per_seed','identical_dev_references','identical_trainable_G','source_unchanged')):
        status('fairness_check_failed',checks=checks);return
    remaining=deadline-time.time()
    if remaining<=60:status('budget_exhausted');return
    command=[sys.executable,'-u','-m','research.glyph_resolution.run',
             '--artifacts',str(a.artifacts.resolve()),'--output',str(a.output.resolve()),
             '--source',plan['source'],'--steps','1500','--eval-every','250',
             '--expanded-benchmark','--wall-budget-seconds',str(max(1,int(remaining)-30)),'--execute']
    status('long_pilot_running',command=command,feasibility_checks=checks)
    with (a.initial/'long_pilot_launcher.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if (a.output/'status.json').exists():report(a.output)
    status('long_pilot_finished',returncode=result.returncode,
           next_step='Review all six development curves; confirmation budget and B2 remain pending convergence evidence. No test accessed.')


if __name__=='__main__':main()
