"""Add exact checkpoint Linear embedding comparisons to an existing gallery."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from generate_high_cosine_cases import ROOT, digest, panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/unifont_high_cosine_generation')
    args=parser.parse_args();out=args.output.resolve()
    metadata=json.loads((out/'metadata.json').read_text());cases=json.loads((out/'cases.json').read_text())
    checkpoint=Path(metadata['checkpoint'])
    assert digest(checkpoint)==metadata['checkpoint_sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['step']==metadata['step'] and metadata['glyph_encoder']=='linear'
    weights=state['model']['G']['query_embed.linear.weight'].detach().cpu()
    bias=state['model']['G']['query_embed.linear.bias'].detach().cpu()
    assert weights.shape[1]==256
    manifest=json.loads(Path(state['config']['manifest']).read_text())
    source=Path(manifest['glyph_path'])
    assert digest(source)==manifest['glyph_sha256']
    lookup={int(s['idx'][0]):np.asarray(s['mat'],dtype=np.float32) for s in pickle.loads(source.read_bytes())}
    chars=sorted({c for r in cases for c in (r['a'],r['b'])},key=state['alphabet'].index)
    flat=np.stack([lookup[ord(c)].flatten() for c in chars])
    assert flat.shape==(len(chars),256) and np.isin(flat,[0,1]).all()
    with torch.inference_mode():
        # Same module operation and float32 dtype as UnifontModule.forward.
        layer=torch.nn.Linear(weights.shape[1],weights.shape[0])
        layer.load_state_dict({'weight':weights,'bias':bias},strict=True)
        embeddings=layer(torch.from_numpy(flat)).numpy()
    reference=flat.astype('float64')@weights.numpy().astype('float64').T+bias.numpy().astype('float64')
    max_error=float(np.max(np.abs(embeddings-reference)))
    assert np.allclose(embeddings,reference,atol=2e-5,rtol=2e-5)
    norms=np.linalg.norm(embeddings.astype('float64'),axis=1);assert np.all(norms>0)
    normalized=embeddings.astype('float64')/norms[:,None]
    cosine=np.clip(normalized@normalized.T,-1,1)
    assert np.allclose(cosine,cosine.T,atol=1e-14) and np.allclose(np.diag(cosine),1,atol=1e-14)
    lookup_index={char:i for i,char in enumerate(chars)}
    projection={'vectors':dict(zip(chars,embeddings)),'max_abs':float(np.abs(embeddings).max())}
    images={}
    for word,record in metadata['generated_samples'].items():
        assert digest(out/record['file'])==record['sha256']
        with Image.open(out/record['file']) as im:images[word]=im.copy()
    label_font=json.loads((ROOT/'artifacts/unifont_vowel_binary_vectors/metadata.json').read_text())['label_font']
    for case in cases:
        i,j=lookup_index[case['a']],lookup_index[case['b']]
        score=float(cosine[i,j])
        independent=float(torch.nn.functional.cosine_similarity(torch.from_numpy(embeddings[i]).double(),torch.from_numpy(embeddings[j]).double(),dim=0))
        assert abs(score-independent)<1e-12
        case['embedding_cosine']=score
        case['embedding_cosine_delta']=score-case['cosine_by_resolution']['16']
        case['embedding_norm_a']=float(norms[i]);case['embedding_norm_b']=float(norms[j])
        panel(out/case['panel'],out/'vectors'/f'{case["id"]}.png',case,images,label_font,metadata['writer'],metadata['step'],projection=projection)
        with Image.open(out/case['panel']) as im:im.verify()
    # Raw generated samples and references must remain byte-identical.
    for record in metadata['generated_samples'].values():assert digest(out/record['file'])==record['sha256']
    np.savez_compressed(out/'projected_vectors.npz',chars=np.array(chars),codepoints=np.array([ord(c) for c in chars]),flattened=flat,embeddings=embeddings,cosine=cosine,weight=weights.numpy(),bias=bias.numpy())
    (out/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    columns=['group','char_a','char_b','cosine','embedding_cosine','embedding_cosine_delta','embedding_norm_a','embedding_norm_b','word1_a','word1_b','word2_a','word2_b','panel']
    with (out/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for r in cases:writer.writerow([r['group'],r['a'],r['b'],format(r['cosine_by_resolution']['16'],'.17g'),format(r['embedding_cosine'],'.17g'),format(r['embedding_cosine_delta'],'.17g'),r['embedding_norm_a'],r['embedding_norm_b'],r['contexts'][0]['a'],r['contexts'][0]['b'],r['contexts'][1]['a'],r['contexts'][1]['b'],r['panel']])
    scores={r['id']:r for r in cases}
    page=(out/'index.html').read_text()
    def update_card(match):
        text=match.group(0)
        path=re.search(r'href="(pairs/([^"/]+)\.png)"',text)
        assert path
        r=scores[path.group(2)]
        heading=f'<h2>{r["a"]} / {r["b"]} · cosine glyph {r["cosine_by_resolution"]["16"]:.8f} → embedding {r["embedding_cosine"]:.8f} (Δ {r["embedding_cosine_delta"]:+.8f})</h2>'
        return re.sub(r'<h2>.*?</h2>',heading,text,count=1)
    page,count=re.subn(r'<article\b.*?</article>',update_card,page,flags=re.S);assert count==len(cases)
    note=f'<p id="projection-note"><b>Đã bổ sung cosine sau Linear cho toàn bộ {len(cases)} cặp.</b> Embedding {weights.shape[1]}→{weights.shape[0]} chiều: e = W·x + b, lấy đúng weight và bias của checkpoint component {metadata["step"]}, trước positional encoding và decoder. Mỗi panel có điểm trước/sau, thanh so sánh cùng thang −1…1 và hai vector embedding liên tục (cam âm, trắng 0, xanh dương) dùng chung thang màu. <a href="projected_vectors.npz">Dữ liệu embedding NPZ</a>.</p>'
    if 'id="projection-note"' in page:page=re.sub(r'<p id="projection-note">.*?</p>',note,page,flags=re.S)
    else:page=page.replace('<header>',note+'<header>',1)
    (out/'index.html').write_text(page)
    embedding_metadata=dict(operation='e = W @ x + b',weight_key='query_embed.linear.weight',bias_key='query_embed.linear.bias',input_dim=int(weights.shape[1]),embedding_dim=int(weights.shape[0]),projection_dtype='float32',projection_device='cpu',cosine_dtype='float64',position='after Linear with bias, before positional encoding / transformer decoder',style_dependent=False,checkpoint_sha256=metadata['checkpoint_sha256'],source_glyph_sha256=digest(source),characters=len(chars),pairs=len(cases),embedding_display='continuous signed values, fixed symmetric scale across all selected characters',display_abs_max=projection['max_abs'],data='projected_vectors.npz',max_projection_abs_error_vs_float64_reference=max_error)
    metadata['embedding_comparison']=embedding_metadata
    (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    validation_path=out/'validation.json';validation=json.loads(validation_path.read_text())
    validation['embedding_comparison']=dict(pairs_checked=len(cases),checkpoint_hash_verified=True,bias_included=True,independent_projection_checked=True,independent_cosine_checked=True,original_generated_sample_hashes_preserved=True,all_updated_png_integrity_verified=True)
    validation_path.write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    readme=out/'README.md';text=readme.read_text();text=text.split('\n## Cosine sau Linear\n')[0]
    text+='''\n## Cosine sau Linear

Toàn bộ 120 panel và gallery hiển thị thêm cosine sau phép chiếu `e=W@x+b`,
bao gồm bias, lấy đúng `query_embed.linear.weight/bias` của checkpoint gốc.
Input UniFont 256 chiều, projection float32; cosine trên embedding tính float64.
Điểm này nằm trước positional encoding và decoder, không phụ thuộc style/ngữ cảnh.
Panel thêm thanh so sánh trước/sau trên thang [-1,1] và hai embedding liên tục,
màu cam âm/trắng zero/xanh dương, dùng chung thang đối xứng cho mọi ký tự.
Không nhị phân hóa hay chuẩn hóa từng vector cho mục đích hiển thị.

`cases.csv` / `cases.json` bổ sung embedding_cosine, delta và norms.
`projected_vectors.npz` lưu chars, codepoints, flattened, embeddings,
cosine matrix, weight và bias. `metadata.json` ghi định nghĩa và hash nguồn.
Ảnh handwriting raw và style references giữ nguyên; không inference lại.

Cập nhật lại từ repo root:
`/opt/conda/bin/python scripts/add_projected_cosine.py`
'''
    readme.write_text(text)
    values=np.array([r['embedding_cosine'] for r in cases])
    print(f'Updated {len(cases)} panels and gallery in place; Linear {weights.shape[1]}→{weights.shape[0]}; embedding cosine range {values.min():.6f}…{values.max():.6f}')
    for r in cases[:3]:print(r['a'],r['b'],'glyph',r['cosine_by_resolution']['16'],'embedding',r['embedding_cosine'])


if __name__=='__main__':main()
