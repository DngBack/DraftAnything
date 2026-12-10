"""Score benchmark v2: Claude blind transcriptions and frozen-OCR proxy on the same crops."""
import json, sys, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np, torch
from PIL import Image
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.claude_blind_grading_score import stats, boot, ed
from train_vietnamese import CRNN, load_manifest, model_args, decoded
from util.vietnamese_uppercase import align_errors, is_upper_accented

def main(out):
    out = Path(out)
    key = {k['id']: k for k in json.loads((out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').read_text())}
    for line in (out/'transcripts.tsv').read_text(encoding='utf-8').splitlines():
        i, t = line.split('\t'); key[int(i)]['claude'] = unicodedata.normalize('NFC', t.strip())
    manifest = load_manifest(Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json'))
    ocr = CRNN(model_args(manifest, 'cpu', False)).eval()
    ocr.load_state_dict(torch.load(REPO/'runs/component176500_pnl_bs8_img50_query50_100000steps/train/benchmark_ocr.pth', map_location='cpu', weights_only=True))
    rows = list(key.values())
    for r in rows:
        im = np.asarray(Image.open(out/'crops'/f"{r['id']}.png"), dtype=np.float32)/127.5-1
        with torch.no_grad():
            r['ocr'] = decoded(ocr(torch.tensor(im)[None, None]), [16*len(r['reference'])], manifest['alphabet'])[0].upper()
    res = {}
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    for part in ('all', 'real_unseen', 'pseudo'):
        sel = lambda r: part == 'all' or r['part'] == part
        res[part] = {}
        for src in ('step0', 'step100k'):
            sub = [r for r in rows if r['source'] == src and sel(r)]
            res[part][src] = {'claude': stats(sub, 'claude'), 'ocr_proxy': stats(sub, 'ocr'),
                              'claude_vs_ocr_agree_exact': sum(r['claude'] == r['ocr'] for r in sub)/len(sub)}
        a = {(r['part'], r['reference']): r for r in rows if r['source'] == 'step0' and sel(r)}
        b = {(r['part'], r['reference']): r for r in rows if r['source'] == 'step100k' and sel(r)}
        res[part]['delta_claude'] = {'n_pairs': len(a), 'exact': ex(b.values())-ex(a.values()), 'exact_95ci': boot(a, b, ex),
                                     'cer': cer(b.values())-cer(a.values()), 'cer_95ci': boot(a, b, cer)}
    # pseudo: was the designated target glyph rendered correctly?
    tgt = {}
    for src in ('step0', 'step100k'):
        for who in ('claude', 'ocr'):
            ok = n = 0
            for r in rows:
                if r['source'] != src or r['part'] != 'pseudo': continue
                for ref_c, good, _ in align_errors(r['reference'], r[who]):
                    if ref_c == r['target']:
                        ok += good; n += 1; break
            tgt[f'{src}_{who}'] = ok/n
    res['pseudo_target_glyph_acc'] = tgt
    (out/'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'graded_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    brief = {p: {s: {k: (round(v['claude'][k], 3), round(v['ocr_proxy'][k], 3)) for k in ('exact', 'cer', 'cer_no_diacritics', 'accented_char_acc')} | {'groups_claude': v['claude']['groups'], 'agree': round(v['claude_vs_ocr_agree_exact'], 3)}
                 for s, v in res[p].items() if s.startswith('step')} | {'delta': res[p]['delta_claude']} for p in ('all', 'real_unseen', 'pseudo')}
    brief['pseudo_target_glyph_acc'] = tgt
    print(json.dumps(brief, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main(sys.argv[1])
