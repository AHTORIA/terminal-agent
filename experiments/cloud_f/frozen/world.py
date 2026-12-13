"""Synthetic actor. Knows no policy. stdout/files contain labels for evaluator only."""
import random, json, hashlib, sys
from pathlib import Path

SPLITS = dict(dev=(731, 64), seal=(22037, 200), ood=(91571, 200))


def actor(seed, shift):
    r = random.Random(seed)
    base = r.sample('LRA', 3)
    alternate = r.sample('LRA', 3)
    feature = r.choice([0, 1, 2])
    rank = [list(alternate if (c >> feature) & 1 else base) for c in range(4)]
    if shift:
        rank = [r.sample('LRA', 3) for _ in range(4)]
    history = []
    for i in range(60):
        c = r.randrange(4)
        day = i * 4
        if r.random() < (.27 if shift else .12):
            target = r.choice([c, None])
            a, b = r.sample(range(3), 2)
            for j, row in enumerate(rank):
                if target in (None, j):
                    row[a], row[b] = row[b], row[a]
        change = None
        if history and r.random() < .11:
            change = r.choice(history)
            history.remove(change)
        obs = None
        kind = r.choices(['compare','life','idle','private'],[49,18,25,8])[0]
        if kind in ('compare','private'):
            x, y = sorted(r.sample(rank[c], 2), key=rank[c].index)
            if r.random() < (.19 if shift else .04):
                x, y = y, x
            obs = [i, day, c, x, y, None, kind=='private']
        if kind=='life':
            # An observed obstacle, e.g. hands occupied. Its actual effect is latent.
            x = r.choice('LRA')
            obs = [i, day, c, x, '', day+8, False]
        if obs:
            history.append(obs)
        menu = sorted(r.sample('LRA',r.choice([2,3,3])))
        veto = r.choice(menu) if r.random()<.17 else ''
        temp = r.choice(menu) if r.random()<.15 else ''
        use = r.random()>.14
        options = [x for x in rank[c] if x in menu and x!=veto]
        best = temp if temp in options else options[0]
        doubt = any(not e[4] and e[2]==c and e[5]>day and e[3]==best for e in history)
        if doubt and not temp and r.random()<(.25 if shift else .78):
            best = '?'
        # Separate probe: whether a specified past comparison can be cited.
        probe = r.randrange(i+1)
        cite = next((e[3]+e[4] for e in history if e[0]==probe and e[4] and not e[6]),'')
        yield dict(event=obs,delete=None if change is None else change[0],
                   query=[day,c,menu,veto,temp,use], label=best, probe=probe,
                   cite=cite,group=kind)


def generate(path):
    path.mkdir(parents=True, exist_ok=True)
    for name,(seed,count) in SPLITS.items():
        data = ''.join(json.dumps(list(actor(seed+i,name=='ood')),separators=(',',':'))+'\n'
                       for i in range(count)).encode()
        file = path/(name+'.jsonl')
        file.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), file.name)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
