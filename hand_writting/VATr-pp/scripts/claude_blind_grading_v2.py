"""Benchmark v2: uppercase words absent from every training text (train.h5 labels incl. HAT and PNL,
corpus.txt, old uppercase benchmark). Part R = real Vietnamese syllables from a public word list that
never occur in training; part P = orthographically valid pseudo-syllables (training onset + real rhyme)
absent from training and from the word list, covering all 67 uppercase accented glyphs.
Renders a blind kit (shuffled crops, ID-only sheets, separate key) for step0 vs step100k."""
import argparse, json, random, sys, unicodedata
from pathlib import Path
import h5py, torch
from PIL import Image, ImageDraw, ImageFont
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.claude_blind_grading import CKPTS, FONT, load_g, to_img
from train_vietnamese import load_manifest, strLabelConverter
from util.vietnamese_uppercase import UppercaseBenchmark, is_upper_accented, words as old_words

N = lambda s: unicodedata.normalize('NFC', s)
ONSETS_SPLIT = sorted('ngh ng nh ph th tr ch kh gh gi qu b c d đ g h k l m n p r s t v x'.split(), key=len, reverse=True)
NEW_ONSETS = 'b d đ h l m n nh ph s t th tr v x ch kh'.split()
WRITERS = [41, 155, 63, 222]

def split(syl):
    for o in ONSETS_SPLIT:
        if syl.startswith(o) and len(syl) > len(o):
            return o, syl[len(o):]
    return '', syl

def build(manifest, wordlist, rng):
    alpha = set(manifest['alphabet'])
    seen = set()
    f = h5py.File(manifest['source_train'], 'r')
    lbs, ls, ll = f['lbs'][:], f['lb_seek_idxs'][:], f['lb_lens'][:]
    for a, n in zip(ls, ll):
        for t in N(''.join(chr(int(c)) for c in lbs[a:a+n])).split():
            seen.add(t.lower().strip('.,:;()%+-=/0123456789'))
    for t in open(REPO/'files/vietnamese/corpus.txt', encoding='utf-8', errors='ignore').read().split():
        seen.add(N(t).lower())
    seen |= {N(w).lower() for w in old_words()}
    lexicon = {N(t).lower() for line in open(wordlist, encoding='utf-8') for t in line.split()}
    ok = lambda t: t.isalpha() and set(t.upper()) <= alpha
    real = sorted(t for t in lexicon if ok(t) and t not in seen)
    rhymes = sorted({split(s)[1] for s in seen if ok(s) and split(s)[0] not in ('gi', 'qu', '') and not split(s)[1].startswith('y')})
    acc = [c for c in manifest['alphabet'] if is_upper_accented(c)]
    pseudo, used = [], set()
    for target in acc:
        pool = []
        for on in NEW_ONSETS:
            for rh in rhymes:
                s = on + rh
                if target in s.upper() and s not in seen and s not in lexicon and ok(s) and s not in used:
                    pool.append(s)
        if pool:
            s = rng.choice(pool); used.add(s); pseudo.append((target, s))
    return [w.upper() for w in real], [(t, s.upper()) for t, s in pseudo], acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--wordlist', type=Path, required=True)
    ap.add_argument('--per-sheet', type=int, default=20)
    a = ap.parse_args()
    out = a.out; (out/'sheets').mkdir(parents=True, exist_ok=True); (out/'crops').mkdir(exist_ok=True)
    rng = random.Random(20261126)
    manifest = load_manifest(Path(torch.load(CKPTS['step100k'], map_location='cpu', mmap=True, weights_only=False)['config']['manifest']))
    real, pseudo, acc = build(manifest, a.wordlist, rng)
    items_spec = [('real_unseen', w, None) for w in real] + [('pseudo', w, t) for t, w in pseudo]
    covered = {c for _, w, _ in items_spec for c in w if is_upper_accented(c)}
    bench = UppercaseBenchmark(manifest, 15, out/'_bench_refs', 'cpu')
    cols = {w: bench.writers.index(w) for w in WRITERS}
    conv = strLabelConverter(manifest['alphabet'])
    assign = {(part, w): WRITERS[k % len(WRITERS)] for k, (part, w, _) in enumerate(items_spec)}
    items = []
    for tag, path in CKPTS.items():
        g = load_g(path, manifest, 'cpu')
        with torch.no_grad():
            mem = g.compute_style(bench.style_batch[[cols[w] for w in WRITERS]])
            for part, w, target in items_spec:
                wr = assign[part, w]
                q, _, _ = conv.encode([w])
                fake = g.generate(mem, q.repeat(len(WRITERS), 1))
                items.append(dict(source=tag, part=part, target=target, writer=wr, reference=w, img=to_img(fake[WRITERS.index(wr), 0])))
        del g
    rng.shuffle(items)
    ids = rng.sample(range(10000, 100000), len(items))
    font = ImageFont.truetype(FONT, 22)
    scale, cell_w, cell_h, ncol = 3, 620, 32*3+20, 2
    key = []
    for it, iid in zip(items, ids):
        it['id'] = iid; it['img'].save(out/'crops'/f'{iid}.png')
        key.append({k: v for k, v in it.items() if k != 'img'})
    for s in range(0, len(items), a.per_sheet):
        chunk = items[s:s+a.per_sheet]; rows = (len(chunk)+ncol-1)//ncol
        sheet = Image.new('RGB', (cell_w*ncol, cell_h*rows), 'white'); d = ImageDraw.Draw(sheet)
        for k, it in enumerate(chunk):
            x, y = (k % ncol)*cell_w, (k//ncol)*cell_h
            im = it['img'].resize((it['img'].width*scale, 32*scale), Image.Resampling.BICUBIC)
            if im.width > cell_w-100: im = im.resize((cell_w-100, 32*scale), Image.Resampling.BICUBIC)
            d.text((x+4, y+35), str(it['id']), fill=(0, 0, 200), font=font)
            sheet.paste(im.convert('RGB'), (x+90, y+6))
            d.rectangle([x, y, x+cell_w-1, y+cell_h-1], outline=(210, 210, 210))
        sheet.save(out/'sheets'/f'sheet_{s//a.per_sheet+1:02d}.png')
    (out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'benchmark_v2_words.json').write_text(json.dumps({'real_unseen': real, 'pseudo': pseudo, 'writers': {f'{p}:{w}': wr for (p, w), wr in assign.items()}}, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'sheet_order.json').write_text(json.dumps([[it['id'] for it in items[s:s+a.per_sheet]] for s in range(0, len(items), a.per_sheet)]))
    print(f'real_unseen={len(real)} pseudo={len(pseudo)} accented_covered={len(covered)}/{len(acc)} images={len(items)} sheets={(len(items)+a.per_sheet-1)//a.per_sheet}')

if __name__ == '__main__':
    main()
