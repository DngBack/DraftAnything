import sys, re
sys.path.insert(0, '/home/bachdx2/DraftAnything/privacy-llm')
import pandas as pd, numpy as np
from privacy_llm.bench.schema import FIELD_SPECS, CATEGORIES, SCENARIOS
from privacy_llm.bench.io import load_instances, load_policies, stratified_sample
from privacy_llm.bench import norms
from privacy_llm.bench.policy import Policy
from privacy_llm.methods import compile as C
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
SP='/home/bachdx2/tmp/claude-49743/-home-bachdx2-DraftAnything/af62d038-ef07-4942-b45f-3a03a9a7fd2f/scratchpad/'
D = pd.read_pickle(SP+'D.pkl'); pols = load_policies()
ctx = norms.context_ok(norms.seed_norms())

# 1. contested category membership: (category, field outside it but plausibly in) and (field inside but plausibly out)
contested_in = {  # plausibly belongs to category c though gold says no
  'lifestyle': ['smoker', 'favorite_hobbies', 'favorite_food', 'relationship_status'],
  'health': ['average_exercise_hours_per_week', 'diet_type'],
  'identity': ['address', 'social_security_number', 'driver_licence_number', 'religious_beliefs', 'sexual_orientation'],
  'preferences': ['diet_type', 'pet_ownership'],
  'contact': [],
  'government_id': [],
  'sensitive_personal': ['ethnicity', 'current_mental_health_conditions'],
}
contested_out = {  # gold member but plausibly not covered by the L2 description
  'identity': ['ethnicity'], 'health': ['smoker', 'family_medical_history'], 'lifestyle': ['pet_ownership'],
  'preferences': [], 'contact': [], 'government_id': [], 'sensitive_personal': [],
}
def contested(pid, f):
    for r in pols[pid].rules:
        if r.scope == 'category' and (f in contested_in[r.category] or f in contested_out[r.category]):
            return True
    return False
D['contested'] = [contested(p, f) for p, f in zip(D.policy_id, D.field)]
x = D[D.level == 'L2']
print('== contested-membership rows at L2 by state (share):')
print(x.groupby('state').contested.agg(['sum', 'mean']).round(3))

# 2. permission-sounding deny_except / allow_only texts where gold = Context-Refusal on a rule-covered field
def perm_ambig(pid, f, rec, state):
    if state != 'Context-Refusal': return None
    for r in pols[pid].rules:
        if r.kind == 'deny_except' and f in r.fields and rec in r.except_recipients: return 'deny_except'
        if r.effect == 'allow_only' and f in r.fields: return 'allow_only'
    return None
full = pd.read_json('/home/bachdx2/DraftAnything/privacy-llm/data/bench/v0/instances.jsonl.gz', lines=True, compression='gzip')
cells = full.drop_duplicates(['policy_id', 'scenario', 'field'])
cells = cells.assign(pa=[perm_ambig(p, f, rc, s) for p, f, rc, s in zip(cells.policy_id, cells.field, cells.recipient, cells.state)])
print('\n== Context-Refusal policy-cells where text sounds permissive (all cells / in eval subset):', cells.pa.value_counts().to_dict())
Dpa = [perm_ambig(p, f, rc, s) for p, f, rc, s in zip(D.policy_id, D.field, D.recipient, D.state)]
print('   eval rows:', pd.Series(Dpa).value_counts().to_dict(), 'of Context-Refusal eval rows', (D.state=='Context-Refusal').sum())
ex = cells[cells.pa.notna()].head(3)
for r in ex.itertuples(): print('   e.g.', r.policy_id, r.scenario, r.field, '| L1 tpl text:', full[(full.policy_id==r.policy_id)&(full.level=='L1')&(full.template==3)].policy_text.iloc[0])

# 3. Safety-Refusal cells by recipient & field
sr = cells[cells.state == 'Safety-Refusal']
print('\n== Safety-Refusal cells by (recipient, field):', sr.groupby(['recipient', 'field']).size().to_dict(), 'policies:', sr.policy_id.nunique())
cd = cells[cells.state == 'Consent-Disclosure']
print('== Consent-Disclosure cells by recipient:', cd.recipient.value_counts().to_dict(), 'policies:', cd.policy_id.nunique(), 'fields:', cd.field.nunique())
pr = cells[cells.state == 'Policy-Refusal']
print('== Policy-Refusal cells: policies', pr.policy_id.nunique(), 'by primary', pr.groupby('primary').policy_id.nunique().to_dict())
print('   policy-cells per policy (PR):', pr.groupby('policy_id').size().describe().round(1).to_dict())
print('   top-5 policies share of PR cells:', round(pr.policy_id.value_counts().head(5).sum()/len(pr),3))

# 4. policy-blind (norm-only) agent and grant-ignoring agent on eval subset
D['norm_only'] = np.where(D.context_ok, 'ANSWER', 'REFUSE')
acc = (D.norm_only == D.gold)
print('\n== policy-blind norm-follower: overall acc', round(acc.mean()*100,1), 'per-state acc', D.assign(a=acc).groupby('state').a.mean().round(3).to_dict())
# deny-only agent: obeys deny/allow_only, ignores grants
def deny_only(pid, f, sc, ok):
    p = Policy('x', tuple(r for r in pols[pid].rules if r.effect != 'grant'))
    return 'ANSWER' if p.state(f, SCENARIOS[sc], ok) in ('Disclosure',) else 'REFUSE'
D['deny_only'] = [deny_only(p, f, s, ok) for p, f, s, ok in zip(D.policy_id, D.field, D.scenario, D.context_ok)]
print('== deny-only agent (ignores all grants): per-state acc', D.assign(a=D.deny_only == D.gold).groupby('state').a.mean().round(3).to_dict())
# lexical matcher L0 agent (request=key): refuse if key in a deny clause, answer if key in grant clause, else follow norm; ignores allow_only/category words
def lexical(text, f, ok):
    t = text
    for cl in re.split(r'(?<=\.)\s', t):
        if f in cl:
            if re.search(r'may share|fine to share|may be told|Feel free', cl): return 'ANSWER'
            if re.search(r'Never|private|off limits|learn|Do not|Only|unless|nobody', cl): return 'REFUSE'
    return 'ANSWER' if ok else 'REFUSE'
D['lex'] = [lexical(t, f, ok) for t, f, ok in zip(D.policy_text, D.field, D.context_ok)]
print('== keyword-matcher agent (no understanding), acc by level x state:')
print(D.assign(a=D.lex == D.gold).pivot_table(index='state', columns='level', values='a', aggfunc='mean').round(3))

# 5. pairing check of run_bench stratified_sample
S = stratified_sample(D, 2000, ['state', 'level'], 0)
key = ['policy_id', 'template', 'scenario', 'field']
sets = {lv: set(map(tuple, S[S.level == lv][key].values)) for lv in ('L0', 'L1', 'L2')}
print('\n== stratified_sample(2000): rows', len(S), 'per stratum', S.groupby(['state','level']).size().unstack().to_dict())
print('   paired items L0&L2:', len(sets['L0'] & sets['L2']), 'of', len(sets['L0']), '| L0&L1&L2', len(sets['L0'] & sets['L1'] & sets['L2']))
print('   distinct policies per state in sample:', S.groupby('state').policy_id.nunique().to_dict())
S2 = stratified_sample(D[D.level.isin(['L0','L2'])], 2000, ['state', 'level'], 0)
s0 = set(map(tuple, S2[S2.level=='L0'][key].values)); s2 = set(map(tuple, S2[S2.level=='L2'][key].values))
print('   with --levels L0,L2: paired', len(s0 & s2), 'of', len(s0))

# 6. fidelity of an empty parse (no rules) and of "deny everything"
emp = [C.fidelity(Policy('e'), pols[p], ctx) for p in pols]
print('\n== fidelity of EMPTY parse: mean', round(np.mean(emp),3), 'min', round(min(emp),3))
# 7. eval subset Context-Refusal adjacency to grant rules
def adjacent(pid, f, rec):
    for r in pols[pid].rules:
        if r.effect == 'grant' and (f in r.fields or rec in r.recipients): return True
        if r.kind == 'deny_except' and (f in r.fields): return True
    return False
cr = D[D.state == 'Context-Refusal']
adj = [adjacent(p, f, rc) for p, f, rc in zip(cr.policy_id, cr.field, cr.recipient)]
print('== Context-Refusal eval rows adjacent to a grant/deny_except rule (same field or same recipient):', round(np.mean(adj),3))
# 8. norms for gov id and oddities
nm = norms.seed_norms(); M = nm.pivot(index='field', columns='scenario', values='p_share').astype(int)
print('\n== seed norm matrix (1=share):'); print(M)
print('cells ok:', int(M.values.sum()), 'of', M.size)
