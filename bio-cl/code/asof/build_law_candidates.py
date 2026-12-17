"""Collect authentic paired versions of US federal regulations (eCFR point-in-time API).

For substantive section amendments since 2017, fetch the section text the day before and the
day of the amendment, and keep amendments that modify one to three paragraphs (not pure
insertions or deletions). Output: data/asof/law_candidates.jsonl. Run from bio-cl.
"""
import argparse
import difflib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

API = 'https://www.ecfr.gov/api/versioner/v1'
S = requests.Session()
S.headers.update({'Accept-Encoding': 'gzip', 'User-Agent': 'research-client'})


def get(url, tries=4):
    for k in range(tries):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 503):
                time.sleep(5 * (k + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(3 * (k + 1))
    return None


def versions(title, since):
    out, page = [], 1
    while True:
        r = get(f'{API}/versions/title-{title}.json?issue_date%5Bgte%5D={since}&page={page}')
        if r is None:
            break
        d = r.json()
        out += d['content_versions']
        if page >= int(d['meta'].get('total_pages', 1)):
            break
        page += 1
    return out


def paragraphs(xml):
    s = re.sub(r'</(P|FP|HD\d?|HEAD)>', '\n', xml)
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'[ \t]+', ' ', s)
    keep = []
    for line in (l.strip() for l in s.split('\n')):
        if not line or line.startswith('Link to an amendment') or re.match(r'^\[\s*\d+ FR', line) or line.startswith('Editorial Note'):
            continue
        keep.append(line)
    return keep


def section_text(title, part, section, day):
    r = get(f'{API}/full/{day}/title-{title}.xml?part={part}&section={section}')
    return paragraphs(r.text) if r is not None else None


def diff(old, new):
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    changes = [(old[i1:i2], new[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != 'equal']
    return changes


def candidate(v):
    d = date.fromisoformat(v['date'])
    before = (d - timedelta(days=1)).isoformat()
    old = section_text(v['title'], v['part'], v['identifier'], before)
    new = section_text(v['title'], v['part'], v['identifier'], v['date'])
    if not old or not new or old == new:
        return None
    ch = diff(old, new)
    if not 1 <= len(ch) <= 3 or any(not a or not b for a, b in ch):
        return None
    o, n = ' '.join(' '.join(a) for a, _ in ch), ' '.join(' '.join(b) for _, b in ch)
    ratio = difflib.SequenceMatcher(a=o, b=n).ratio()
    if not (60 <= len(o) <= 2000 and 60 <= len(n) <= 2000 and .3 <= ratio <= .985):
        return None
    return dict(domain='law', title=v['title'], part=v['part'], section=v['identifier'], name=v['name'],
                date_old=before, date_new=v['date'], heading=old[0] if old else '', old_changed=[' '.join(a) for a, _ in ch],
                new_changed=[' '.join(b) for _, b in ch], old_full=old, new_full=new, ratio=ratio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--titles', default='7,10,12,14,20,21,29,40,42,47,49')
    ap.add_argument('--since', default='2017-06-01')
    ap.add_argument('--per-title', type=int, default=120)
    ap.add_argument('--out', default='data/asof/law_candidates.jsonl')
    args = ap.parse_args()
    rng = random.Random(2027)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pool = []
    for t in args.titles.split(','):
        vs = [v for v in versions(t, args.since) if v['type'] == 'section' and v.get('substantive') and not v.get('removed')
              and v['date'] >= args.since]
        # One amendment per section, so that items are independent.
        by = {}
        for v in vs:
            by.setdefault(v['identifier'], []).append(v)
        picks = [rng.choice(x) for x in by.values()]
        rng.shuffle(picks)
        pool += picks[:args.per_title * 4]
        print(t, len(vs), 'versions', len(by), 'sections', flush=True)
    kept, per = [], {}
    with ThreadPoolExecutor(6) as ex, open(args.out, 'w') as f:
        for c in ex.map(candidate, pool):
            if c and per.get(c['title'], 0) < args.per_title:
                per[c['title']] = per.get(c['title'], 0) + 1
                f.write(json.dumps(c) + '\n')
                kept.append(c)
    print('kept', len(kept), per)


if __name__ == '__main__':
    main()
