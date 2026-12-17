"""Unchanged-content control: API descriptions identical in two consecutive Python releases.

Both as-of queries must receive the same answer. A model that learned "the two dates need different
answers" fails here. Output: data/asof/unchanged_candidates.jsonl. Run from bio-cl.
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, 'code/asof')
from build_software_candidates import MODULES, RELEASES, fetch, objects  # noqa: E402


def main():
    rng = random.Random(2027)
    vers = list(RELEASES)
    jobs = [(v, m) for v in vers for m in MODULES]
    pages = {}
    with ThreadPoolExecutor(8) as ex:
        for (v, m), html in zip(jobs, ex.map(lambda x: fetch(*x), jobs)):
            if html:
                pages[v, m] = objects(html)
    cands, seen = [], set()
    for m in MODULES:
        for a, b in zip(vers, vers[1:]):
            if (a, m) not in pages or (b, m) not in pages:
                continue
            for oid, (sig, text) in pages[a, m].items():
                if oid in seen or oid not in pages[b, m] or pages[b, m][oid][1] != text or not (200 <= len(text) <= 2500):
                    continue
                seen.add(oid)
                cands.append(dict(domain='software', module=m, object=oid, signature=sig, ver_old=a, ver_new=b,
                                  date_old=RELEASES[a], date_new=RELEASES[b], text=text))
    rng.shuffle(cands)
    with open('data/asof/unchanged_candidates.jsonl', 'w') as f:
        for c in cands[:400]:
            f.write(json.dumps(c) + '\n')
    print(len(cands), 'unchanged objects; kept', min(400, len(cands)))


if __name__ == '__main__':
    main()
