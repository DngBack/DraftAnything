"""Software candidates: Python standard-library documentation across consecutive releases.

For each module page and each consecutive pair of releases, compare the description of every API
object (matched by anchor id). Version notes (versionadded/versionchanged/deprecated) are removed so
that the text carries no explicit version cue. Keep objects whose description was modified
(not only added or removed). Output: data/asof/software_candidates.jsonl. Run from bio-cl.
"""
import difflib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from bs4 import BeautifulSoup

RELEASES = {'3.8': '2019-10-14', '3.9': '2020-10-05', '3.10': '2021-10-04', '3.11': '2022-10-24',
            '3.12': '2023-10-02', '3.13': '2024-10-07', '3.14': '2025-10-07'}
MODULES = ('argparse asyncio base64 bisect calendar collections concurrent.futures configparser contextlib copy csv '
           'dataclasses datetime decimal difflib enum fractions functools gc glob gzip hashlib heapq hmac http.client '
           'http.server importlib inspect io ipaddress itertools json logging math mimetypes multiprocessing operator os '
           'os.path pathlib pickle platform pprint queue random re secrets shlex shutil signal socket sqlite3 ssl '
           'statistics string struct subprocess sys tarfile tempfile textwrap threading time timeit tkinter traceback '
           'typing unittest unittest.mock urllib.parse urllib.request uuid warnings weakref xml.etree.elementtree zipfile zoneinfo').split()
S = requests.Session()
S.headers['User-Agent'] = 'research-client'


def fetch(ver, mod):
    for k in range(3):
        try:
            r = S.get(f'https://docs.python.org/{ver}/library/{mod}.html', timeout=30)
            return r.text if r.status_code == 200 else None
        except requests.RequestException:
            time.sleep(2 * (k + 1))
    return None


def objects(html):
    soup = BeautifulSoup(html, 'lxml')
    out = {}
    for dl in soup.select('dl.py'):
        dt = dl.find('dt', id=True)
        dd = dl.find('dd', recursive=False)
        if not dt or not dd:
            continue
        dd = BeautifulSoup(str(dd), 'lxml')
        for note in dd.select('div.versionadded, div.versionchanged, div.deprecated, div.deprecated-removed, dl.py'):
            note.decompose()
        text = ' '.join(dd.get_text(' ').split())
        sig = ' '.join(dt.get_text(' ').replace('¶', '').split())
        if text:
            out[dt['id']] = (sig, text)
    return out


def main():
    vers = list(RELEASES)
    pages = {}
    jobs = [(v, m) for v in vers for m in MODULES]
    with ThreadPoolExecutor(8) as ex:
        for (v, m), html in zip(jobs, ex.map(lambda x: fetch(*x), jobs)):
            if html:
                pages[v, m] = objects(html)
    out = []
    for m in MODULES:
        for a, b in zip(vers, vers[1:]):
            if (a, m) not in pages or (b, m) not in pages:
                continue
            for oid, (sig, old) in pages[a, m].items():
                if oid not in pages[b, m]:
                    continue
                new = pages[b, m][oid][1]
                if old == new:
                    continue
                ratio = difflib.SequenceMatcher(a=old, b=new).ratio()
                if not (80 <= len(old) <= 3000 and 80 <= len(new) <= 3000 and .3 <= ratio <= .97):
                    continue
                out.append(dict(domain='software', module=m, object=oid, signature=pages[b, m][oid][0], ver_old=a, ver_new=b,
                                date_old=RELEASES[a], date_new=RELEASES[b], old_text=old, new_text=new, ratio=ratio))
    # One change per object (the first with a substantive difference) to keep items independent.
    seen, uniq = set(), []
    for c in out:
        if c['object'] not in seen:
            seen.add(c['object'])
            uniq.append(c)
    Path('data/asof').mkdir(parents=True, exist_ok=True)
    with open('data/asof/software_candidates.jsonl', 'w') as f:
        for c in uniq:
            c.update(source=f"the Python {c['ver_new'].split('.')[0]} standard library documentation for {c['object']}",
                     source_short='the Python documentation', context=f"Module {c['module']}, API object {c['signature'][:200]}")
            f.write(json.dumps(c) + '\n')
    print(len(pages), 'pages', len(out), 'changes', len(uniq), 'objects')


if __name__ == '__main__':
    main()
