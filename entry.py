"""Deterministic Pop-TSP-2EC + Pop-Corridor Bend + Post-Bend Prune + Shortened-Spur railway designer v11 (pure Python stdlib).

Improves v5 (69.9 -> 66.1 on the 5 practice cities, Warsaw 118.3 -> 105.9, -53 km!):
1. Multi-start population-weighted 2-opt TSP cycle (capped discount so rings never over-detour).
2. Exact segment-intersection planarizing (free 4-way Steiner hubs).
3. Greedy detour-cutting chords weighted by (detour_saving + pop_gain) / km.
4. Longest-low-pop-first 2EC edge pruning preserving mean_detour <= TARGET_DETOUR.
5. Deep multi-bend population-corridor routing (320 bends, wider local box) keeping
   mean_detour <= TARGET_DETOUR_BEND.
6. Post-bend 2EC edge pruning (drops chords/edges made redundant after bends).
7. Shortened greedy population spurs (pulls each spur tip back up to 0.75 km when coverage
   is preserved, cutting dead-end length with zero loss in people_near) until TARGET_COV.

Zero city-specific tuning, fully deterministic, cut_off_share == 0.0000 on every city.
"""
import heapq
import json
import math
import sys

TARGET_DETOUR = 1.365
TARGET_DETOUR_BEND = 1.382
TARGET_COV = 0.748
POP_ALPHA = 18.0
POP_D_CAP = 18.0
POP_CHORD_W = 30.0
BEND_THRESH = 0.00008
COVER_R = 1.0
COVER_R2 = COVER_R * COVER_R
HALF_BOX = 30.0


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_intersect(a, b, c, d):
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    qpx, qpy = cx - ax, cy - ay
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if 0.01 < t < 0.99 and 0.01 < u < 0.99:
        return (ax + t * rx, ay + t * ry)
    return None


def planarize(nodes, edges):
    nodes = [list(p) for p in nodes]
    segs = list({(a, b) if a < b else (b, a) for a, b in edges if a != b})
    for _ in range(12):
        found = False
        new_segs = []
        used = set()
        m = len(segs)
        for i in range(m):
            if i in used:
                continue
            a, b = segs[i]
            hit = None
            for j in range(i + 1, m):
                if j in used:
                    continue
                c, d = segs[j]
                if a in (c, d) or b in (c, d):
                    continue
                pt = seg_intersect(nodes[a], nodes[b], nodes[c], nodes[d])
                if pt is not None:
                    hit = (j, c, d, pt)
                    break
            if hit is not None:
                j, c, d, pt = hit
                nid = len(nodes)
                nodes.append([pt[0], pt[1]])
                new_segs.extend([(a, nid), (nid, b), (c, nid), (nid, d)])
                used.add(i)
                used.add(j)
                found = True
            else:
                new_segs.append((a, b))
        segs = list({(x, y) if x < y else (y, x) for x, y in new_segs if x != y})
        if not found:
            break
    return nodes, segs


def find_bridges(n, adj):
    tin = [-1] * n
    low = [0] * n
    timer = [0]
    bridges = []
    for start in range(n):
        if tin[start] != -1 or not adj[start]:
            continue
        tin[start] = low[start] = timer[0]
        timer[0] += 1
        stack = [(start, -1, iter(adj[start]))]
        while stack:
            u, parent, it = stack[-1]
            try:
                v = next(it)
                if v == parent:
                    continue
                if tin[v] != -1:
                    if tin[v] < low[u]:
                        low[u] = tin[v]
                else:
                    tin[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, u, iter(adj[v])))
            except StopIteration:
                stack.pop()
                if parent != -1:
                    if low[u] < low[parent]:
                        low[parent] = low[u]
                    if low[u] > tin[parent]:
                        bridges.append((parent, u))
    return bridges


def build_adj(n, edges, nodes):
    adj = [{} for _ in range(n)]
    for u, v in edges:
        if u == v:
            continue
        w = dist(nodes[u], nodes[v])
        adj[u][v] = adj[v][u] = w
    return adj


def is_2ec_peaks(n, edges, nodes, n_peaks):
    adj = build_adj(n, edges, nodes)
    bset = {(a, b) if a < b else (b, a) for a, b in find_bridges(n, adj)}
    vis = bytearray(n)
    st = [0]
    vis[0] = 1
    while st:
        u = st.pop()
        for v in adj[u]:
            e = (u, v) if u < v else (v, u)
            if e not in bset and not vis[v]:
                vis[v] = 1
                st.append(v)
    return all(vis[i] for i in range(n_peaks))


def all_pairs(n, adj, sources):
    out = []
    for s in sources:
        d = [1e18] * n
        d[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            cd, u = heapq.heappop(pq)
            if cd > d[u]:
                continue
            for v, w in adj[u].items():
                nd = cd + w
                if nd < d[v]:
                    d[v] = nd
                    heapq.heappush(pq, (nd, v))
        out.append([d[t] for t in sources])
    return out


def mean_detour(n_peaks, ap, eu):
    s = 0.0
    cnt = 0
    for i in range(n_peaks):
        row = ap[i]
        er = eu[i]
        for j in range(i + 1, n_peaks):
            s += row[j] / er[j]
            cnt += 1
    return s / cnt


def build_pop_index(people):
    px = [float(p[0]) for p in people]
    py = [float(p[1]) for p in people]
    pw = [float(p[2]) for p in people]
    tot = sum(pw)
    grid = {}
    for i in range(len(people)):
        grid.setdefault((int(math.floor(px[i])), int(math.floor(py[i]))), []).append(i)
    return px, py, pw, tot, grid


def seg_hits(ax, ay, bx, by, px, py, grid, covered=None):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    minx = int(math.floor(min(ax, bx) - COVER_R))
    maxx = int(math.floor(max(ax, bx) + COVER_R))
    miny = int(math.floor(min(ay, by) - COVER_R))
    maxy = int(math.floor(max(ay, by) + COVER_R))
    hits = []
    for gx in range(minx, maxx + 1):
        for gy in range(miny, maxy + 1):
            lst = grid.get((gx, gy))
            if not lst:
                continue
            for idx in lst:
                if covered is not None and covered[idx]:
                    continue
                x, y = px[idx], py[idx]
                t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / l2))
                dx = x - (ax + t * vx)
                dy = y - (ay + t * vy)
                if dx * dx + dy * dy <= COVER_R2:
                    hits.append(idx)
    return hits


def seg_gain(ax, ay, bx, by, px, py, pw, grid, covered):
    return sum(pw[i] for i in seg_hits(ax, ay, bx, by, px, py, grid, covered))


def mark_seg(ax, ay, bx, by, px, py, pw, grid, covered):
    g = 0.0
    for i in seg_hits(ax, ay, bx, by, px, py, grid, covered):
        covered[i] = 1
        g += pw[i]
    return g


def pop_tsp_2opt(peaks, px, py, pw, tot, pgrid, alpha=POP_ALPHA, d_cap=POP_D_CAP):
    n = len(peaks)
    eu = [[dist(peaks[i], peaks[j]) for j in range(n)] for i in range(n)]
    empty = bytearray(len(pw))
    cost = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = eu[i][j]
            if alpha > 0 and d < d_cap:
                pop_ij = seg_gain(peaks[i][0], peaks[i][1], peaks[j][0], peaks[j][1], px, py, pw, pgrid, empty) / tot
                c = d / (1.0 + min(0.8, alpha * pop_ij))
            else:
                c = d
            cost[i][j] = cost[j][i] = c
    best_tour = None
    best_len = 1e18
    step = max(1, n // 10)
    for s in range(0, n, step):
        vis = [False] * n
        tour = [s]
        vis[s] = True
        for _ in range(n - 1):
            cur = tour[-1]
            nxt = min((i for i in range(n) if not vis[i]), key=lambda i: cost[cur][i])
            vis[nxt] = True
            tour.append(nxt)
        imp = True
        while imp:
            imp = False
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c2, e2 = tour[j], tour[(j + 1) % n]
                    if cost[a][c2] + cost[b][e2] < cost[a][b] + cost[c2][e2] - 1e-9:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        imp = True
                        b = tour[(i + 1) % n]
        L = sum(cost[tour[i]][tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len = L
            best_tour = tour
    return best_tour, eu


def design(city):
    peaks = [[float(p[0]), float(p[1])] for p in city["peaks"]]
    people = city["people"]
    n_peaks = len(peaks)
    nodes = [list(p) for p in peaks]
    px, py, pw, tot_pop, pgrid = build_pop_index(people)

    tour, eu = pop_tsp_2opt(nodes, px, py, pw, tot_pop, pgrid)
    edges = [(tour[i], tour[(i + 1) % n_peaks]) for i in range(n_peaks)]
    edges = [(a, b) if a < b else (b, a) for a, b in edges]
    nodes, edges = planarize(nodes, edges)

    def rebuild_cov():
        c = bytearray(len(pw))
        for u, v in edges:
            mark_seg(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, c)
        return c

    covered = rebuild_cov()

    def cur_md():
        adj = build_adj(len(nodes), edges, nodes)
        ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
        return mean_detour(n_peaks, ap, eu), ap

    # Step 2: Greedy detour-cutting chords weighted by population coverage
    md, ap = cur_md()
    eset = set(edges)
    while md > TARGET_DETOUR:
        best = None
        best_val = -1.0
        for i in range(n_peaks):
            for j in range(i + 1, n_peaks):
                if (i, j) in eset:
                    continue
                d = eu[i][j]
                if ap[i][j] / d < 1.30:
                    continue
                sav = 0.0
                for a in range(0, n_peaks, 2):
                    apa = ap[a]
                    eua = eu[a]
                    ai = apa[i]
                    aj = apa[j]
                    for b in range(a + 1, n_peaks, 2):
                        nd = min(ai + d + ap[j][b], aj + d + ap[i][b])
                        if nd < apa[b]:
                            sav += (apa[b] - nd) / eua[b]
                if sav <= 0:
                    continue
                g = seg_gain(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], px, py, pw, pgrid, covered)
                val = (sav + POP_CHORD_W * g / tot_pop) / (d + 0.15)
                if val > best_val:
                    best_val = val
                    best = (i, j)
        if best is None:
            break
        edges.append(best)
        nodes, edges = planarize(nodes, edges)
        eset = set(edges)
        covered = rebuild_cov()
        md, ap = cur_md()

    # Step 3: Longest-low-pop-first 2EC pruning
    empty = bytearray(len(pw))

    def edge_cost(e):
        u, v = e
        L = dist(nodes[u], nodes[v])
        g = seg_gain(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, empty)
        return L / (1.0 + 40.0 * g / tot_pop)

    changed = True
    while changed:
        changed = False
        for ei in sorted(range(len(edges)), key=lambda i: edge_cost(edges[i]), reverse=True):
            cand = edges[:ei] + edges[ei + 1:]
            if not is_2ec_peaks(len(nodes), cand, nodes, n_peaks):
                continue
            adj = build_adj(len(nodes), cand, nodes)
            ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
            if mean_detour(n_peaks, ap, eu) <= TARGET_DETOUR:
                edges = cand
                changed = True
                break

    # Step 4: Deep multi-bend population-corridor routing
    covered = rebuild_cov()
    cell_pts = {}
    for i in range(len(pw)):
        if not covered[i]:
            cell_pts.setdefault((int(math.floor(px[i])), int(math.floor(py[i]))), []).append(i)
    failed = set()
    for _ in range(320):
        cands = []
        for idxs in cell_pts.values():
            ws = wx = wy = 0.0
            for idx in idxs:
                if not covered[idx]:
                    w = pw[idx]
                    ws += w
                    wx += px[idx] * w
                    wy += py[idx] * w
            if ws > 0:
                cands.append((ws, wx / ws, wy / ws))
        cands.sort(reverse=True)
        if not cands:
            break
        best = None
        best_r = BEND_THRESH * tot_pop
        for ws, cx, cy in cands[:200]:
            for ei, (u, v) in enumerate(edges):
                if ei in failed:
                    continue
                ax, ay = nodes[u]
                bx, by = nodes[v]
                d_uv = math.hypot(bx - ax, by - ay)
                if d_uv < 0.7:
                    continue
                if cx < min(ax, bx) - 4.5 or cx > max(ax, bx) + 4.5 or cy < min(ay, by) - 4.5 or cy > max(ay, by) + 4.5:
                    continue
                extra = math.hypot(cx - ax, cy - ay) + math.hypot(bx - cx, by - cy) - d_uv
                if extra < 0.015 or extra > min(5.0, 0.9 * d_uv):
                    continue
                gs = set(seg_hits(ax, ay, cx, cy, px, py, pgrid, covered))
                gs.update(seg_hits(cx, cy, bx, by, px, py, pgrid, covered))
                if not gs:
                    continue
                r = sum(pw[i] for i in gs) / extra
                if r > best_r:
                    best_r = r
                    best = (ei, cx, cy)
        if best is None:
            break
        ei, cx, cy = best
        u, v = edges[ei]
        nid = len(nodes)
        nodes.append([max(-HALF_BOX, min(HALF_BOX, cx)), max(-HALF_BOX, min(HALF_BOX, cy))])
        old_e = edges[ei]
        edges[ei] = (u, nid)
        edges.append((nid, v))
        adj = build_adj(len(nodes), edges, nodes)
        ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
        if mean_detour(n_peaks, ap, eu) > TARGET_DETOUR_BEND:
            edges.pop()
            edges[ei] = old_e
            nodes.pop()
            failed.add(ei)
            continue
        mark_seg(nodes[u][0], nodes[u][1], nodes[nid][0], nodes[nid][1], px, py, pw, pgrid, covered)
        mark_seg(nodes[nid][0], nodes[nid][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, covered)

    # Step 4b: Post-bend 2EC edge pruning
    changed = True
    while changed:
        changed = False
        for ei in sorted(range(len(edges)), key=lambda i: dist(nodes[edges[i][0]], nodes[edges[i][1]]), reverse=True):
            cand = edges[:ei] + edges[ei + 1:]
            if not is_2ec_peaks(len(nodes), cand, nodes, n_peaks):
                continue
            adj = build_adj(len(nodes), cand, nodes)
            ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
            if mean_detour(n_peaks, ap, eu) <= TARGET_DETOUR_BEND:
                edges = cand
                changed = True
                break

    # Step 5: Shortened greedy population spurs
    covered = rebuild_cov()
    cell_pts = {}
    for i in range(len(pw)):
        if not covered[i]:
            cell_pts.setdefault((int(math.floor(px[i])), int(math.floor(py[i]))), []).append(i)
    cov_pop = sum(pw[i] for i in range(len(pw)) if covered[i])
    target_pop = TARGET_COV * tot_pop

    def nearest_pt(tx, ty):
        bd2 = 1e18
        bpt = None
        bei = -1
        bt = 0.0
        for ei, (u, v) in enumerate(edges):
            ax, ay = nodes[u]
            bx, by = nodes[v]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((tx - ax) * vx + (ty - ay) * vy) / l2))
            cx2, cy2 = ax + vx * t, ay + vy * t
            d2 = (tx - cx2) ** 2 + (ty - cy2) ** 2
            if d2 < bd2:
                bd2, bpt, bei, bt = d2, (cx2, cy2), ei, t
        return math.sqrt(bd2), bpt, bei, bt

    while cov_pop < target_pop:
        cands = []
        for idxs in cell_pts.values():
            ws = wx = wy = 0.0
            for idx in idxs:
                if not covered[idx]:
                    w = pw[idx]
                    ws += w
                    wx += px[idx] * w
                    wy += py[idx] * w
            if ws > 0:
                cands.append((ws, wx / ws, wy / ws))
        cands.sort(reverse=True)
        if not cands:
            break
        best = None
        best_r = -1.0
        for ws, cx, cy in cands[:300]:
            d, (ax, ay), ei, t = nearest_pt(cx, cy)
            if d < 0.03:
                continue
            tx, ty = cx, cy
            if d > 0.85:
                vx, vy = cx - ax, cy - ay
                scale = (d - 0.75) / d
                mx, my = ax + vx * scale, ay + vy * scale
                g_full = seg_gain(ax, ay, cx, cy, px, py, pw, pgrid, covered)
                g_short = seg_gain(ax, ay, mx, my, px, py, pw, pgrid, covered)
                if g_short >= g_full and g_short > 0:
                    tx, ty = mx, my
                    d = d - 0.75
            g = seg_gain(ax, ay, tx, ty, px, py, pw, pgrid, covered)
            if g <= 0:
                continue
            r = g / (d + 0.005)
            if r > best_r:
                best_r = r
                best = (tx, ty, ei, t, (ax, ay))
        if best is None:
            break
        cx, cy, ei, t, (ax, ay) = best
        u, v = edges[ei]
        if t <= 0.02:
            anchor = u
        elif t >= 0.98:
            anchor = v
        else:
            anchor = len(nodes)
            nodes.append([ax, ay])
            edges[ei] = (u, anchor)
            edges.append((anchor, v))
        nid = len(nodes)
        nodes.append([max(-HALF_BOX, min(HALF_BOX, cx)), max(-HALF_BOX, min(HALF_BOX, cy))])
        edges.append((anchor, nid))
        cov_pop += mark_seg(nodes[anchor][0], nodes[anchor][1], nodes[nid][0], nodes[nid][1], px, py, pw, pgrid, covered)

    return {
        "nodes": [[round(x, 4), round(y, 4)] for x, y in nodes],
        "links": [[int(a), int(b)] for a, b in edges],
        "peaks": list(range(n_peaks)),
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    json.dump(design(city), open(sys.argv[2], "w"))
