"""Source isolation for R35. No model or answer scores used in sampling."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image

from . import r33_data as pairs, r34_data as last
from .r33_data import GQA, LAST, check, key, load, lock, norm, picture

ROOT = Path('data/r35')
OUT = Path('runs/r35')
PUBLIC = Path('examples/retention')
N = 192


def history():
    old = last.history()
    for r in last.read():
        for x in r['images']:
            old[x['name']] = x['sha']
    check(len(old) == len(set(old.values())) == 2424, 'Incomplete history')
    return old


def decode(source, root=ROOT):
    raw = (root / (source['name'] + '.jpg')).read_bytes()
    check(sha256(raw).hexdigest() == source['sha'], 'Image changed')
    return Image.open(BytesIO(raw)).convert('RGB')


def developer():
    for r in load(LAST/'image.json')['parts']['dev']:
        for q in r['questions'][:2]:
            yield LAST/'image', r, q['question'], q['id'], int(q['options'][q['answer_id']] == 'yes')
    for r in pairs.read('dev'):
        for x in r['images']:
            yield pairs.ROOT, x, r['question'], x['qid'], x['y']


def dev_record(x, q, qid, y):
    return dict(sha=x['sha'], source=key(x['name']), stem=key(norm(q)), qid=key(qid), y=y)


def screen(rows, old, seen):
    bases = (GQA, Path('data/r27/image'), LAST/'image', pairs.ROOT, last.ROOT)
    paths = {p.stem:p for base in bases for p in base.rglob('*.jpg')}
    sig = [picture(paths[n]) for n in old]
    names, hashes = set(old), set(old.values())
    excluded = set(seen)
    chosen = []
    minimum = 64
    for r in rows:
        if norm(r['question']) in excluded or any(x['name'] in names for x in r['images']):
            continue
        data = yield r
        (a, u), (b, v) = data
        dist = min([(u ^ v).bit_count()] + [(s ^ t).bit_count() for s in (u, v) for t in sig])
        if len({a, b} - hashes) != 2 or dist <= 3:
            continue
        minimum = min(minimum, dist)
        sig.extend((u, v))
        hashes.update((a, b))
        excluded.add(norm(r['question']))
        for x, h in zip(r['images'], (a,b)):
            x['sha'] = h
            names.add(x['name'])
        chosen.append(r)
        if len(chosen) == N:
            yield chosen, minimum
            return
    raise ValueError('Insufficient disjoint pairs')


def prepare(offline=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    old = history()
    pool, seen = pairs.candidates(old)
    audit = dict(old=len(old), stems=len(seen), candidates=len(pool))
    print('Pool', audit, flush=True)
    original = pairs.ROOT
    stream = screen(pool, old, seen)
    row = next(stream)
    try:
        pairs.ROOT = ROOT
        if offline:
            def get(n):
                path = ROOT/(n+'.jpg')
                return sha256(path.read_bytes()).hexdigest(), picture(path)
        else:
            get = pairs.downloader()
        count = 0
        with ThreadPoolExecutor(2) as ex:
            while isinstance(row, dict):
                row = stream.send(list(ex.map(get, [x['name'] for x in row['images']])))
                count += 1
                if count % 12 == 0:
                    print('Checked', count, flush=True)
    finally:
        pairs.ROOT = original
    rows, minimum = row
    audit.update(minimum=minimum, excluded=count-N)
    lock(ROOT/'confirm.json', rows)
    lock(PUBLIC/'inputs.json', dict(screen=audit, rows=list(map(last.record, rows))))
    print('Verified', audit)


def read():
    rows = load(ROOT/'confirm.json')
    check(len(rows) == N and list(map(last.record,rows)) == load(PUBLIC/'inputs.json')['rows'], 'Manifest drift')
    return rows


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true')
    prepare(parser.parse_args().offline)
