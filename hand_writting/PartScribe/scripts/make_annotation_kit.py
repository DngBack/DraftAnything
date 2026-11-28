"""Phase 1.3 (plan 261126_01): blind human-annotation kit to validate pair_ok (RQ4).

Input: eval_holdout records written with --save-images (the exact images that were scored).
Items: every held-out word image of each arm + the real image of the same word, shuffled with a fixed seed,
arm names hidden (key.json holds the mapping and the automatic labels; annotators must not open it).
For each held-out character position the annotator answers, looking only at the image:
  1 dung        the character is written correctly (base and every mark right)
  2 sai_dau     a mark is present but wrong (e.g. ẽ instead of ễ, sắc instead of hỏi)
  3 thieu_dau   a mark is missing
  4 khong_doc   illegible / base letter wrong
The page (index.html, offline, no network) keeps answers in the browser and exports annotations.csv.
Analysis: scripts/analyze_annotation.py.

    python scripts/make_annotation_kit.py --arm nfd runs/annot/v3_350k_nfd/nfd.json \
        --arm char runs/annot/v3_350k_char/char.json --out runs/annot/kit_v1
"""
import argparse
import html
import json
import random
import shutil
from pathlib import Path

from PIL import Image

CHOICES = [('dung', 'Đúng'), ('sai_dau', 'Sai dấu'), ('thieu_dau', 'Thiếu dấu'), ('khong_doc', 'Không đọc được / sai chữ nền')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', nargs=2, action='append', metavar=('NAME', 'RESULT_JSON'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261126)
    ap.add_argument('--scale', type=int, default=4)
    a = ap.parse_args()
    (a.out / 'img').mkdir(parents=True, exist_ok=True)
    items, key = [], {}
    real_done = set()
    for name, res in a.arm:
        res = Path(res)
        recs = [json.loads(l) for l in res.with_name(res.stem + '_records.jsonl').read_text().splitlines()]
        img_dir = res.parent / 'img'
        for n, r in enumerate(recs):
            if r['kind'] != 'heldout':
                continue
            assert 'img' in r, 'records need eval_holdout --save-images'
            pos = [k for k, c in enumerate(r['text']) if any(p['char'] == c for p in r['gen']['pos'])]
            auto = {k: p for k, p in zip(pos, r['gen']['pos'])}
            srcs = [(name, img_dir / r['img']['gen'], {str(k): {'ok': v['ok'], 'pair_ok': v.get('pair_ok')} for k, v in auto.items()})]
            rid = (r['writer'], r['index'])
            if rid not in real_done:
                real_done.add(rid)
                srcs.append(('real', img_dir / r['img']['real'],
                             {str(k): {'ok': p['ok']} for k, p in zip(pos, r['real']['pos'])}))
            for arm, src, labels in srcs:
                items.append({'arm': arm, 'src': src, 'text': r['text'], 'positions': pos, 'writer': r['writer'],
                              'index': r['index'], 'record': n, 'auto': labels})
    random.Random(a.seed).shuffle(items)
    rows = []
    for i, it in enumerate(items):
        iid = f'q{i:04d}'
        im = Image.open(it['src'])
        im.resize((im.width * a.scale // 2, im.height * a.scale // 2), Image.NEAREST).save(a.out / 'img' / f'{iid}.png')
        key[iid] = {k: (str(v) if k == 'src' else v) for k, v in it.items()}
        rows.append((iid, it['text'], it['positions']))
    (a.out / 'key.json').write_text(json.dumps(key, ensure_ascii=False, indent=1))
    (a.out / 'items.json').write_text(json.dumps([{'id': i, 'text': t, 'positions': p} for i, t, p in rows], ensure_ascii=False))
    write_html(a.out / 'index.html', rows)
    (a.out / 'README.md').write_text(README.format(n=len(rows), n_pos=sum(len(p) for _, _, p in rows)))
    print(f'{len(rows)} images, {sum(len(p) for _, _, p in rows)} positions -> {a.out}/index.html')


README = """# Bộ chấm tay `pair_ok` v1 (mù)

- {n} ảnh, {n_pos} vị trí ký tự cần chấm. Ảnh đã xáo trộn; không biết ảnh nào là ảnh sinh hay ảnh thật, của mô hình nào.
- Mở `index.html` bằng trình duyệt (không cần mạng). Câu trả lời lưu trong trình duyệt; bấm **Xuất CSV** để tải `annotations.csv`.
- Phím tắt: 1 Đúng · 2 Sai dấu · 3 Thiếu dấu · 4 Không đọc được / sai chữ nền · ← → chuyển ảnh.
- Chỉ nhìn ký tự được tô đỏ trong nhãn. Chấm theo hình, không đoán theo nghĩa của từ.
- **Không mở `key.json`** trước khi chấm xong (chứa mô hình và nhãn tự động).
- Phân tích: `python scripts/analyze_annotation.py --kit <thư mục này> --csv annotations.csv`.
"""


def write_html(path, rows):
    data = json.dumps([{'id': i, 'text': t, 'pos': p} for i, t, p in rows], ensure_ascii=False)
    choices = json.dumps(CHOICES, ensure_ascii=False)
    path.write_text(f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm tay pair_ok v1</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1d1d1f}}
.card{{border:1px solid #ccc;border-radius:8px;padding:20px;margin:16px 0}}
img{{image-rendering:pixelated;border:1px solid #ddd;background:#fff;max-width:100%}}
.word{{font-size:28px;margin:12px 0}} .word b{{color:#c0392b;text-decoration:underline}}
.q{{margin:10px 0}} button{{font-size:15px;margin:4px;padding:6px 12px;border-radius:6px;border:1px solid #999;background:#f5f5f5;cursor:pointer}}
button.on{{background:#2d6cdf;color:#fff;border-color:#2d6cdf}} .bar{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
progress{{width:300px}}
</style></head><body>
<h1>Chấm tay: ký tự có dấu</h1>
<p>Nhìn ảnh, chấm ký tự tô đỏ. Phím 1–4 chọn đáp án (vị trí đầu tiên chưa chấm), ← → chuyển ảnh.</p>
<div class="bar"><span id="cnt"></span><progress id="prog"></progress>
<button onclick="go(-1)">← Trước</button><button onclick="go(1)">Sau →</button>
<button onclick="nextTodo()">Ảnh chưa chấm</button><button onclick="exportCsv()">Xuất CSV</button></div>
<div class="card" id="card"></div>
<script>
const ITEMS={data}, CH={choices}, KEY='pairok_v1_answers';
let ans=JSON.parse(localStorage.getItem(KEY)||'{{}}'), cur=0;
function esc(s){{return s.replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]))}}
function done(it){{return it.pos.every(p=>ans[it.id+'|'+p])}}
function render(){{
 const it=ITEMS[cur]; let h='<div><img src="img/'+it.id+'.png"></div>';
 for(const p of it.pos){{
  const w=[...it.text].map((c,k)=>k===p?'<b>'+esc(c)+'</b>':esc(c)).join('');
  h+='<div class="q"><div class="word">'+w+'</div>';
  for(const [v,l] of CH) h+='<button class="'+(ans[it.id+'|'+p]===v?'on':'')+'" onclick="pick(\\''+it.id+'\\','+p+',\\''+v+'\\')">'+l+'</button>';
  h+='</div>';
 }}
 document.getElementById('card').innerHTML=h;
 const n=ITEMS.filter(done).length;
 document.getElementById('cnt').textContent='Ảnh '+(cur+1)+'/'+ITEMS.length+' · đã chấm '+n;
 const pr=document.getElementById('prog'); pr.max=ITEMS.length; pr.value=n;
}}
function pick(id,p,v){{ans[id+'|'+p]=v;localStorage.setItem(KEY,JSON.stringify(ans));
 const it=ITEMS[cur]; if(done(it)&&cur<ITEMS.length-1){{cur++;}} render();}}
function go(d){{cur=Math.max(0,Math.min(ITEMS.length-1,cur+d));render();}}
function nextTodo(){{const k=ITEMS.findIndex(it=>!done(it)); if(k>=0){{cur=k;render();}}}}
function exportCsv(){{
 let s='id,position,char,answer\\n';
 for(const it of ITEMS) for(const p of it.pos){{const a=ans[it.id+'|'+p]; if(a) s+=it.id+','+p+','+[...it.text][p]+','+a+'\\n';}}
 const b=new Blob(['\\ufeff'+s],{{type:'text/csv'}}), u=URL.createObjectURL(b), l=document.createElement('a');
 l.href=u; l.download='annotations.csv'; l.click();
}}
document.addEventListener('keydown',e=>{{
 if(e.key==='ArrowRight') go(1); else if(e.key==='ArrowLeft') go(-1);
 else if('1234'.includes(e.key)){{const it=ITEMS[cur]; const p=it.pos.find(p=>!ans[it.id+'|'+p]) ?? it.pos[0];
  pick(it.id,p,CH[+e.key-1][0]);}}
}});
nextTodo(); render();
</script></body></html>
""")


if __name__ == '__main__':
    main()
