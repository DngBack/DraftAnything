"""Shared, deterministic split rules. Historical outputs keep their original split."""
import hashlib


def split_of(pmid):
    return 'dev' if int(hashlib.md5(str(pmid).encode()).hexdigest(), 16) % 3 == 0 else 'test'


def record_split(record, scheme='pmid'):
    if scheme == 'component':
        return split_of(record['component'])
    if scheme == 'pmid':
        return split_of(record['pmid_current'])
    if scheme == 'legacy-evidence':
        passages = record['evidence']['current']
        return split_of(passages[0]['text'][:200] if passages else str(record['idx']))
    raise ValueError(f'Unknown split scheme {scheme}')


def guideline_components(records):
    """Connected components of all current/prior PMID edges, including shared priors."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = root(parent[x])
        return parent[x]

    for r in records:
        a, b = root(r['pmid_current']), root(r['pmid_prior'])
        parent[max(a, b)] = min(a, b)
    return {r['idx']: root(r['pmid_current']) for r in records}
