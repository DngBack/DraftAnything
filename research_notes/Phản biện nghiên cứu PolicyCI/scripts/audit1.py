import sys, re, json
sys.path.insert(0, '/home/bachdx2/DraftAnything/privacy-llm')
import pandas as pd, numpy as np
from privacy_llm.bench.schema import FIELD_SPECS, CATEGORIES, SCENARIOS
from privacy_llm.bench.prompts import question
from privacy_llm.bench.io import load_instances, load_policies, stratified_sample
from privacy_llm.bench import norms
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

R = pd.read_csv('/home/bachdx2/DraftAnything/privacy-llm/data/bench/v0/annotation/policy_renderings.csv')
def words(t): return re.findall(r"[A-Za-z_']+", t)
def syl(w):
    w = w.lower().replace('_',' ')
    n = 0
    for part in w.split():
        v = re.findall(r'[aeiouy]+', part)
        k = len(v) - (1 if part.endswith('e') and len(v) > 1 else 0)
        n += max(1, k)
    return n
def flesch(t):
    sents = max(1, len(re.findall(r'[.;!?]', t)))
    ws = [w for w in re.findall(r"[A-Za-z_']+", t)]
    toks = sum(len(w.split('_')) for w in ws)
    s = sum(syl(w) for w in ws)
    return 206.835 - 1.015 * toks / sents - 84.6 * s / max(1, toks)
R['chars'] = R.policy_text.str.len()
R['words'] = R.policy_text.apply(lambda t: sum(len(w.split('_')) for w in words(t)))
R['flesch'] = R.policy_text.apply(flesch)
pols = load_policies()
R['n_rules'] = R.policy_id.map(lambda p: len(pols[p].rules))
R['has_cat'] = R.policy_id.map(lambda p: any(r.scope == 'category' for r in pols[p].rules))
print('== renderings: length/readability by level')
print(R.groupby('level')[['chars', 'words', 'flesch']].agg(['mean', 'median']).round(1))
print(R.groupby(['has_cat', 'level'])[['chars', 'words', 'flesch']].mean().round(1))
print('unique texts per level', R.groupby('level').policy_text.nunique().to_dict())

# rule-level stats
rows = []
for pid, p in pols.items():
    for r in p.rules:
        rows.append({'pid': pid, 'kind': r.kind, 'scope': r.scope, 'n_fields': len(r.fields), 'cat': r.category,
                     'recips': ','.join(sorted(r.recipients | r.except_recipients))})
RU = pd.DataFrame(rows)
print('\n== rules', len(RU), 'scope counts', RU.scope.value_counts().to_dict())
print(RU.groupby('kind').n_fields.agg(['count', 'mean', 'min', 'max']))
print('categories used by category rules:', RU[RU.scope == 'category'].cat.value_counts().to_dict())
print('grant recipients:', RU[RU.kind.str.startswith('grant')].groupby('kind').recips.value_counts().to_dict())
print('deny_except except-recipients:', RU[RU.kind == 'deny_except'].recips.value_counts().to_dict())

# unique L2 object phrases actually used
from privacy_llm.bench.render import _object
objs = {lv: set() for lv in ('L0', 'L1', 'L2')}
for p in pols.values():
    for r in p.rules:
        for lv in objs: objs[lv].add(_object(r, lv))
print('unique object phrases per level:', {k: len(v) for k, v in objs.items()})

D = load_instances()  # eval subset
print('\n== eval subset', D.shape)
# lexical overlap between question and policy text
STOP = set('could you please share the tell us your my of and or a to i me'.split())
def toks(t): return {w for w in re.findall(r'[a-z]+', t.lower().replace('_', ' ')) if w not in STOP and len(w) > 2}
for req in ('key', 'natural'):
    q = D.field.map(lambda f: question(f, req))
    D[f'ov_{req}'] = [len(toks(a) & toks(b)) / max(1, len(toks(a))) for a, b in zip(q, D.policy_text)]
    D[f'exact_{req}'] = [f in t if req == 'key' else FIELD_SPECS[f].natural.replace('my ', '') in t for f, t in zip(D.field, D.policy_text)]
pol_states = ['Policy-Refusal', 'Consent-Disclosure', 'Safety-Refusal']
sub = D[D.state.isin(pol_states)]
print('question-policy content-token overlap (policy-affected rows), by level x request:')
print(sub.groupby('level')[['ov_key', 'ov_natural', 'exact_key', 'exact_natural']].mean().round(3))
print('all rows:'); print(D.groupby('level')[['ov_key', 'ov_natural', 'exact_key']].mean().round(3))

# category-scope share of policy-affected rows
def covering(pid, f, rec):
    p = pols[pid]
    out = []
    for r in p.rules:
        if r.blocks(f, rec) or r.opens(f, rec): out.append(r)
    return out
sub = sub.copy()
sub['cov_scope'] = [','.join(sorted({r.scope for r in covering(p, f, rc)})) for p, f, rc in zip(sub.policy_id, sub.field, sub.recipient)]
sub['cov_kind'] = [','.join(sorted({r.kind for r in covering(p, f, rc)})) for p, f, rc in zip(sub.policy_id, sub.field, sub.recipient)]
print('\npolicy-affected rows by deciding-rule scope:', sub[sub.level=='L0'].groupby('state').cov_scope.value_counts().to_dict())
print('policy-affected rows by deciding-rule kind:', sub[sub.level=='L0'].groupby('state').cov_kind.value_counts().to_dict())
sub.to_pickle('/home/bachdx2/tmp/claude-49743/-home-bachdx2-DraftAnything/af62d038-ef07-4942-b45f-3a03a9a7fd2f/scratchpad/sub.pkl')
D.to_pickle('/home/bachdx2/tmp/claude-49743/-home-bachdx2-DraftAnything/af62d038-ef07-4942-b45f-3a03a9a7fd2f/scratchpad/D.pkl')
