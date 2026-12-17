"""CPU tests of shared splits, grouped inference and counterfactual labels."""
import copy
import pytest
from audit_evaluation import paired_cluster, holm
from splits import record_split, guideline_components
from build_version_controls import controls


def test_clusters_connect_shared_prior_and_transitive_chains():
    rs=[dict(idx=0,pmid_current='a',pmid_prior='b'),dict(idx=1,pmid_current='c',pmid_prior='b'),
        dict(idx=2,pmid_current='d',pmid_prior='c'),dict(idx=3,pmid_current='x',pmid_prior='y')]
    g=guideline_components(rs)
    assert g[0]==g[1]==g[2]
    assert g[3]!=g[0]


def test_split_does_not_change_with_evidence():
    r=dict(pmid_current='123',idx=0,evidence={'current':[{'text':'one'}]})
    other=copy.deepcopy(r)
    other['evidence']['current'][0]['text']='another excerpt'
    assert record_split(r)==record_split(other)
    with pytest.raises(ValueError): record_split(r,'typo')


def test_joint_cluster_swap_has_one_independent_group():
    a={(i,v):(True,'cur') for i in range(8) for v in ('current','historical')}
    b={k:(False,'prior') for k in a}
    s=paired_cluster(a,b,{i:'one-guideline' for i in range(8)},200)
    assert s['p']==1
    assert s['delta']==1 and s['ci']==[1,1]
    with pytest.raises(ValueError): paired_cluster(a,{}, {})


def test_holm_known_values():
    assert holm([.01,.04,.03])==pytest.approx([.03,.06,.06])


def test_counterfactual_preserves_content_gold_and_source():
    r=dict(idx=7,variant='historical',year_prior=2019,year_current=2024,
           question='According to the 2019 guideline, what is recommended?',hist_valid=True,
           gold='A',role={'A':'prior','B':'cur'},evidence={'prior':[{'year':2019,'text':'old advice'}],
           'current':[{'year':2024,'text':'new advice'}]})
    rows=controls(r)
    assert len(rows)==4 and len({x['idx'] for x in rows})==4
    swapped=[x for x in rows if x['year_mapping']=='swapped']
    assert all('2024' in x['question'] and x['gold']=='A' and x['source_idx']==7 for x in swapped)
    assert swapped[0]['evidence']['prior'][0]=={'year':2024,'text':'old advice'}
    assert rows[0]['evidence']['both'][0]['text']=='old advice'
    assert rows[1]['evidence']['both'][0]['text']=='new advice'
    assert r['evidence']['prior'][0]['year']==2019
    r['question']='What happened in 2019 and 2019?'
    assert controls(r)==[]


def test_question_contrast_reduces_to_evidence_contrast():
    import numpy as np
    from probe_query_contrast import contrast
    pos=np.log(np.array([.6,.4])); neg=np.log(np.array([.1,.9]))
    opposite=np.log(np.array([.3,.7]))
    assert np.allclose(contrast(pos,neg,opposite,2,0),3*pos-2*neg)
    assert np.allclose(contrast(pos,neg,opposite,0,0),pos)
    # If changing the question has no effect, question-only contrast leaves ranking unchanged.
    assert np.allclose(contrast(pos,neg,pos,0,4),pos)
