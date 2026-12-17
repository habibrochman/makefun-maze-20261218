"""Fastest Python 3.13 Maze Shortest-Path Solver.

Hybrid exact solver, chosen per maze by wall density:
- no walls: the Manhattan distance is the answer;
- a monotone path (only moves toward E) of Manhattan length, found by
  row-bitset DP over the S-E rectangle, is optimal when it exists;
- sparse/medium walls: bucket A* (Dial buckets, LIFO tie-break) with an
  expansion budget, falling back when the budget is spent;
- otherwise bidirectional BFS expanding the smaller frontier over a
  padded flat bytearray (newline and pad rows act as walls, so neighbour
  steps need no bounds checks).
Reads one /input/<id>.in file holding several mazes and writes one
answer per maze to /output/<id>.out.
"""

import os

T = bytes(1 if i in b'.SE' else 0 for i in range(256))
TA = bytes(49 if i in b'.SE' else 48 for i in range(256))


def bidir(m, W, s, e):
    g = bytearray(b'\0' * W + m.translate(T) + b'\0' * W)
    s += W; e += W
    g[s] = 2; g[e] = 3
    fa = [s]; fb = [e]; da = 0; db = 0
    while fa and fb:
        if len(fb) < len(fa):
            db += 1; nxt = []; ap = nxt.append; tot = da + db
            for idx in fb:
                n = idx - 1; v = g[n]
                if v == 1: g[n] = 3; ap(n)
                elif v == 2: return tot
                n = idx + 1; v = g[n]
                if v == 1: g[n] = 3; ap(n)
                elif v == 2: return tot
                n = idx - W; v = g[n]
                if v == 1: g[n] = 3; ap(n)
                elif v == 2: return tot
                n = idx + W; v = g[n]
                if v == 1: g[n] = 3; ap(n)
                elif v == 2: return tot
            fb = nxt
        else:
            da += 1; nxt = []; ap = nxt.append; tot = da + db
            for idx in fa:
                n = idx - 1; v = g[n]
                if v == 1: g[n] = 2; ap(n)
                elif v == 3: return tot
                n = idx + 1; v = g[n]
                if v == 1: g[n] = 2; ap(n)
                elif v == 3: return tot
                n = idx - W; v = g[n]
                if v == 1: g[n] = 2; ap(n)
                elif v == 3: return tot
                n = idx + W; v = g[n]
                if v == 1: g[n] = 2; ap(n)
                elif v == 3: return tot
            fa = nxt
    return -1


def mono_dp(m, W, s, e, sr, sc, er, ec):
    dman = abs(sr - er) + abs(sc - ec)
    rows = m.split(b'\n')
    # only rows/cols in the S-E rectangle can lie on a monotone path
    clo = sc if sc < ec else ec
    chi = (ec if sc < ec else sc) + 1
    rlo = sr if sr < er else er
    rhi = (er if sr < er else sr) + 1
    masks = [int(r[clo:chi].translate(TA)[::-1], 2) for r in rows[rlo:rhi]]
    sc -= clo; ec -= clo
    C = chi - clo
    dr = 1 if er > sr else -1
    dc = 1 if ec > sc else (-1 if ec < sc else 0)
    reach = 0; r = sr
    while True:
        open_r = masks[r - rlo]
        x = ((1 << sc) if r == sr else reach) & open_r
        if dc > 0:
            if C > 800:
                mk = open_r; k = 1
                while k <= C:
                    x |= (x << k) & mk
                    mk &= mk << k
                    k <<= 1
            else:
                while True:
                    y = x | ((x << 1) & open_r)
                    if y == x: break
                    x = y
        elif dc < 0:
            if C > 800:
                mk = open_r; k = 1
                while k <= C:
                    x |= (x >> k) & mk
                    mk &= mk >> k
                    k <<= 1
            else:
                while True:
                    y = x | ((x >> 1) & open_r)
                    if y == x: break
                    x = y
        reach = x
        if r == er:
            break
        r += dr
    return dman if (reach >> ec) & 1 else None


def bucket_astar(m, W, s, e, sr, sc, er, ec, budget):
    g = bytearray(b'\0' * W + m.translate(T) + b'\0' * W)
    s += W; e += W; sr += 1; er += 1  # pad row shifts row indices
    dman = abs(sr - er) + abs(sc - ec)
    dist = [-1] * len(g); dist[s] = 0
    buckets = [[s]]
    bi = 0; exp = 0
    while bi < len(buckets):
        bucket = buckets[bi]
        f = dman + 2 * bi
        while bucket:
            idx = bucket.pop()
            gg = dist[idx]
            r, c = divmod(idx, W)
            h = abs(r - er) + abs(c - ec)
            if gg + h != f:
                continue
            if idx == e:
                return gg
            exp += 1
            if exp > budget:
                return None
            ng = gg + 1
            n = idx - 1
            if g[n] and (dist[n] < 0 or ng < dist[n]):
                dist[n] = ng
                hh = h + 1 if c <= ec else h - 1
                j = (ng + hh - dman) // 2
                while j >= len(buckets): buckets.append([])
                buckets[j].append(n)
            n = idx + 1
            if g[n] and (dist[n] < 0 or ng < dist[n]):
                dist[n] = ng
                hh = h - 1 if c < ec else h + 1
                j = (ng + hh - dman) // 2
                while j >= len(buckets): buckets.append([])
                buckets[j].append(n)
            n = idx - W
            if g[n] and (dist[n] < 0 or ng < dist[n]):
                dist[n] = ng
                hh = h + 1 if r <= er else h - 1
                j = (ng + hh - dman) // 2
                while j >= len(buckets): buckets.append([])
                buckets[j].append(n)
            n = idx + W
            if g[n] and (dist[n] < 0 or ng < dist[n]):
                dist[n] = ng
                hh = h - 1 if r < er else h + 1
                j = (ng + hh - dman) // 2
                while j >= len(buckets): buckets.append([])
                buckets[j].append(n)
        bi += 1
    return -1


def solve(m):
    nl = m.find(b'\n')
    C = nl if nl >= 0 else len(m)
    W = C + 1
    s = m.find(b'S'); e = m.find(b'E')
    sr, sc = divmod(s, W); er, ec = divmod(e, W)
    walls = m.count(b'#')
    if walls == 0:
        return abs(sr - er) + abs(sc - ec)
    cells = len(m) - m.count(b'\n')
    if cells <= 3000:
        return bidir(m, W, s, e)
    dens = walls / cells
    if dens < 0.45:
        r = mono_dp(m, W, s, e, sr, sc, er, ec)
        if r is not None:
            return r
        if 0.05 <= dens <= 0.28:
            ans = bucket_astar(m, W, s, e, sr, sc, er, ec, budget=cells // 8)
            if ans is not None:
                return ans
    return bidir(m, W, s, e)


def main():
    names = os.listdir('/input')
    with open('/input/' + names[0], 'rb') as f:
        data = f.read()
    mazes = data.rstrip(b'\n').split(b'\n\n')
    out = '\n'.join(str(solve(m)) for m in mazes) + '\n'
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + names[0][:-3] + '.out', 'w') as f:
        f.write(out)


if __name__ == '__main__':
    main()
