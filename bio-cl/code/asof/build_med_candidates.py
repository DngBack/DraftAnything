"""Medicine candidates for symmetric regeneration from TempoMed lineages. Run from bio-cl.

The original TempoMed vignettes were written so that the current recommendation is correct, so
they are NOT passed to the generator. The generator receives the guideline body, the clinical topic
(the final sentence of the original question with the year removed), both recommendation summaries,
and authentic excerpts of each version.
"""
import json
import re
from pathlib import Path


def main():
    recs = [r for r in map(json.loads, open('data/processed/tempomed_conditions.jsonl')) if r['variant'] == 'current']
    out = []
    for r in recs:
        if not r['evidence']['current'] or not r['evidence']['prior'] or r['year_current'] == r['year_prior']:
            continue
        q = r['question']
        m = re.search(r'According to (?:the )?(.*?)(?: guideline| guidance| consensus| recommendations?| statement)', q)
        body = m.group(1) if m else 'the clinical guideline'
        body = re.sub(r'\b(19|20)\d\d\b', '', body).replace(' issued in', '').strip(' ,')
        ask = re.split(r'According to [^,]*,\s*', q)[-1] if 'According to' in q else q.strip().split('. ')[-1]
        topic = re.sub(r'\b(19|20)\d\d\b', 'YEAR', ask)[:300]
        ev = lambda k: '\n'.join(p['text'] for p in r['evidence'][k])[:1800]
        out.append(dict(domain='medicine', idx=r['idx'], pmid_current=r['pmid_current'], pmid_prior=r['pmid_prior'],
                        source=f"the clinical practice guideline of {body}", source_short=f"the {body} guideline",
                        date_old=str(r['year_prior']), date_new=str(r['year_current']),
                        context=f"Clinical question asked (year removed): {topic}",
                        old_text=f"Recommendation summary: {r['options'][r['prior_letter']]}\nExcerpts: {ev('prior')}",
                        new_text=f"Recommendation summary: {r['options'][r['cur_letter']]}\nExcerpts: {ev('current')}",
                        evidence_old=r['evidence']['prior'], evidence_new=r['evidence']['current']))
    Path('data/asof').mkdir(parents=True, exist_ok=True)
    with open('data/asof/med_candidates.jsonl', 'w') as f:
        for c in out:
            f.write(json.dumps(c) + '\n')
    print(len(out))


if __name__ == '__main__':
    main()
