import sys, collections
# audit.py au/a.* : bucket every non-tetris clear in completed games
SC = {0: 0, 1: 40, 2: 100, 3: 300, 4: 1200}
games = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('A '): continue
        _, seed, pos, piece, h, holes, lb, n, n0, best, c = l.split()
        games[int(seed)].append(tuple(map(int, (pos, piece, h, holes, lb, n, n0, best, c))))
B = collections.OrderedDict((k, [0, 0, 0, 0, 0]) for k in ['endgame (lines 110+)', 'forced (no non-clearing placement)', 'hole repair (holes > 0)', 'stack 10-15, no holes', 'stack < 10, no holes'])
# per bucket: clears, lines, points scored, points lost vs tetrises, next-I-distance sum
done = 0; tet = 0; score = 0; endpts = 0; endlines = 0; restpts = 0; restlines = 0; waitok = 0
for seed, mv in games.items():
    final = mv[-1][4] + mv[-1][8]
    if final < 130: continue
    done += 1
    for i, (pos, piece, h, holes, lb, n, n0, best, c) in enumerate(mv):
        score += SC[c]
        if lb >= 110: endpts += SC[c]; endlines += c
        else: restpts += SC[c]; restlines += c
        if c == 4: tet += 1
        if c in (1, 2, 3):
            nextI = next((j - i for j in range(i + 1, len(mv)) if mv[j][1] == 0), 99)
            k = ('endgame (lines 110+)' if lb >= 110 else 'forced (no non-clearing placement)' if n0 == 0 else
                 'hole repair (holes > 0)' if holes > 0 else 'stack 10-15, no holes' if h >= 10 else 'stack < 10, no holes')
            b = B[k]; b[0] += 1; b[1] += c; b[2] += SC[c]; b[3] += 300 * c - SC[c]; b[4] += min(nextI, 30)
print(f'{done} completed games, mean score {score/done:.0f}, tetrises {tet/done:.2f}')
print(f'points per line: lines 110+ {endpts/endlines:.1f}, before line 110 {restpts/restlines:.1f}')
print('| bucket | clears a game | lines a game | points lost a game (vs tetrises) | mean pieces to next I |')
print('|---|---|---|---|---|')
for k, b in B.items():
    print(f'| {k} | {b[0]/done:.2f} | {b[1]/done:.2f} | {b[3]/done:.0f} | {b[4]/max(b[0],1):.1f} |')
