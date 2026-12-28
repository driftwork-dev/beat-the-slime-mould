"""Beat the Slime Mould — entry.py (v21)

Pure Python stdlib, deterministic, zero city-specific tuning, ~7-13s/city,
strictly 2-edge-connected across all peaks (cut_off_share == 0.000).

Pipeline:
1. Population-attracted multi-start nearest-neighbor + 2-opt TSP cycle over all peaks.
2. Exact segment-intersection planarization (free 4-way Steiner hubs) + greedy
   detour-cutting chords weighted by population coverage until mean_detour <= TARGET_DETOUR.
3. Longest-first 2EC edge pruning preserving mean_detour <= TARGET_DETOUR.
4. Strict 2EC-preserving Fermat-Weber Y-junction Steiner splits + Weiszfeld smoothing
   on acute angles (never splitting a degree-2 peak, preserving cut_off_share == 0.0).
5. Deep multi-bend population-corridor routing (mean_detour <= TARGET_DETOUR_BEND)
   followed by post-bend 2EC pruning.
6. Fine 0.5km-cell rim-hugging population spurs with 8-direction local tip refinement
   and 7-step binary-search ray trimming (exact marginal-gain preservation) until
   people_near >= TARGET_COV.
"""
import json
import math
import sys

HALF_BOX = 30.0
TARGET_DETOUR = 1.380
TARGET_DETOUR_BEND = 1.398
TARGET_COV = 0.745
POP_ALPHA = 12.0
POP_D_CAP = 18.0
POP_CHORD_W = 15.0
BEND_THRESH = 0.00008
MIN_FERMAT_SAV = 0.08
SPUR_CELL = 0.5
SPUR_EPS = 0.002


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
    if 1e-6 < t < 1.0 - 1e-6 and 1e-6 < u < 1.0 - 1e-6:
        return (ax + t * rx, ay + t * ry, t, u)
    return None


def planarize(nodes, edges):
    nodes = [list(p) for p in nodes]
    edges = [(min(a, b), max(a, b)) for a, b in edges if a != b]
    edges = list(dict.fromkeys(edges))
    changed = True
    iters = 0
    while changed and iters < 30:
        changed = False
        iters += 1
        m = len(edges)
        for i in range(m):
            u, v = edges[i]
            a, b = nodes[u], nodes[v]
            for j in range(i + 1, m):
                x, y = edges[j]
                if u == x or u == y or v == x or v == y:
                    continue
                res = seg_intersect(a, b, nodes[x], nodes[y])
                if res is None:
                    continue
                ix, iy, _, _ = res
                nid = -1
                for k, p in enumerate(nodes):
                    if math.hypot(p[0] - ix, p[1] - iy) < 1e-4:
                        nid = k
                        break
                if nid == -1:
                    nid = len(nodes)
                    nodes.append([max(-HALF_BOX, min(HALF_BOX, ix)), max(-HALF_BOX, min(HALF_BOX, iy))])
                edges[i] = (min(u, nid), max(u, nid))
                edges[j] = (min(x, nid), max(x, nid))
                edges.append((min(nid, v), max(nid, v)))
                edges.append((min(nid, y), max(nid, y)))
                changed = True
                break
            if changed:
                break
        if changed:
            edges = [(a, b) for a, b in edges if a != b]
            edges = list(dict.fromkeys(edges))
    return nodes, edges


def find_bridges(n, adj):
    tin = [-1] * n
    low = [0] * n
    timer = 0
    bridges = []
    for start in range(n):
        if tin[start] != -1:
            continue
        tin[start] = low[start] = timer
        timer += 1
        stack = [(start, -1, 0)]
        while stack:
            u, p, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, p, idx + 1)
                v = adj[u][idx]
                if v == p:
                    continue
                if tin[v] != -1:
                    if tin[v] < low[u]:
                        low[u] = tin[v]
                else:
                    tin[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, 0))
            else:
                stack.pop()
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > tin[p]:
                        bridges.append((p, u))
    return bridges


def build_adj(n, edges, nodes):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        d = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        adj[u].append((v, d))
        adj[v].append((u, d))
    return adj


def is_2ec_peaks(n, edges, nodes, n_peaks):
    adj_i = [[] for _ in range(n)]
    for u, v in edges:
        adj_i[u].append(v)
        adj_i[v].append(u)
    br = {(min(u, v), max(u, v)) for u, v in find_bridges(n, adj_i)}
    seen = [False] * n
    seen[0] = True
    q = [0]
    while q:
        u = q.pop()
        for v in adj_i[u]:
            if not seen[v] and (min(u, v), max(u, v)) not in br:
                seen[v] = True
                q.append(v)
    return all(seen[i] for i in range(n_peaks))


def all_pairs(n, adj, sources):
    import heapq
    res = {}
    for s in sources:
        d = [1e18] * n
        d[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u] + 1e-12:
                continue
            for v, w in adj[u]:
                nd = du + w
                if nd < d[v]:
                    d[v] = nd
                    heapq.heappush(pq, (nd, v))
        res[s] = d
    return res


def mean_detour(n_peaks, ap, eu):
    tot = 0.0
    cnt = 0
    for i in range(n_peaks):
        ai = ap[i]
        ei = eu[i]
        for j in range(i + 1, n_peaks):
            tot += ai[j] / ei[j]
            cnt += 1
    return tot / cnt


def build_pop_index(people):
    px = [float(p[0]) for p in people]
    py = [float(p[1]) for p in people]
    pw = [float(p[2]) for p in people]
    tot = sum(pw)
    grid = {}
    for i in range(len(pw)):
        k = (int(math.floor(px[i])), int(math.floor(py[i])))
        grid.setdefault(k, []).append(i)
    return px, py, pw, tot, (grid,)


def seg_hits(ax, ay, bx, by, px, py, pgrid, covered=None):
    grid = pgrid[0]
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    x0 = int(math.floor(min(ax, bx) - 1.0))
    x1 = int(math.floor(max(ax, bx) + 1.0))
    y0 = int(math.floor(min(ay, by) - 1.0))
    y1 = int(math.floor(max(ay, by) + 1.0))
    hits = []
    for gx in range(x0, x1 + 1):
        for gy in range(y0, y1 + 1):
            lst = grid.get((gx, gy))
            if not lst:
                continue
            for i in lst:
                if covered is not None and covered[i]:
                    continue
                x, y = px[i], py[i]
                if l2 < 1e-12:
                    t = 0.0
                else:
                    t = ((x - ax) * vx + (y - ay) * vy) / l2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                dx = x - (ax + vx * t)
                dy = y - (ay + vy * t)
                if dx * dx + dy * dy <= 1.0:
                    hits.append(i)
    return hits


def seg_gain(ax, ay, bx, by, px, py, pw, pgrid, covered):
    return sum(pw[i] for i in seg_hits(ax, ay, bx, by, px, py, pgrid, covered))


def mark_seg(ax, ay, bx, by, px, py, pw, pgrid, covered):
    g = 0.0
    for i in seg_hits(ax, ay, bx, by, px, py, pgrid, covered):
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
            if alpha > 0.0 and d <= d_cap:
                g = seg_gain(peaks[i][0], peaks[i][1], peaks[j][0], peaks[j][1], px, py, pw, pgrid, empty)
                c = d / (1.0 + alpha * g / tot)
            else:
                c = d
            cost[i][j] = cost[j][i] = c
    best_tour = None
    best_len = 1e18
    for s in range(n):
        used = [False] * n
        used[s] = True
        tour = [s]
        cur = s
        for _ in range(n - 1):
            bn = -1
            bd = 1e18
            ci = cost[cur]
            for j in range(n):
                if not used[j] and ci[j] < bd:
                    bd = ci[j]
                    bn = j
            used[bn] = True
            tour.append(bn)
            cur = bn
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[(i + 1) % n]
                cab = cost[a][b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if cost[a][c] + cost[b][d] < cab + cost[c][d] - 1e-9:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
                        break
                if improved:
                    break
        tl = sum(cost[tour[i]][tour[(i + 1) % n]] for i in range(n))
        if tl < best_len:
            best_len = tl
            best_tour = tour
    return best_tour, eu


def shorten_angles_2ec(nodes, edges, n_peaks, eu, td_lim, min_sav=MIN_FERMAT_SAV, max_it=120):
    ns = [list(p) for p in nodes]
    es = list(edges)
    for _ in range(max_it):
        adj_i = [[] for _ in range(len(ns))]
        for ei, (a, b) in enumerate(es):
            adj_i[a].append((b, ei))
            adj_i[b].append((a, ei))
        cands = []
        for u in range(len(ns)):
            nbs = adj_i[u]
            if len(nbs) < 2:
                continue
            if u < n_peaks and len(nbs) == 2:
                continue
            ux, uy = ns[u]
            for a_i in range(len(nbs)):
                v, e1 = nbs[a_i]
                vx, vy = ns[v]
                d1 = math.hypot(vx - ux, vy - uy)
                if d1 < 0.5:
                    continue
                for b_i in range(a_i + 1, len(nbs)):
                    w, e2 = nbs[b_i]
                    wx, wy = ns[w]
                    d2 = math.hypot(wx - ux, wy - uy)
                    if d2 < 0.5:
                        continue
                    cos_a = ((vx - ux) * (wx - ux) + (vy - uy) * (wy - uy)) / (d1 * d2)
                    if cos_a <= -0.45:
                        continue
                    sx, sy = (ux + vx + wx) / 3.0, (uy + vy + wy) / 3.0
                    for _k in range(12):
                        nx = ny = den = 0.0
                        for px_, py_ in ((ux, uy), (vx, vy), (wx, wy)):
                            dd = math.hypot(sx - px_, sy - py_)
                            if dd < 1e-4:
                                dd = 1e-4
                            wt = 1.0 / dd
                            nx += px_ * wt
                            ny += py_ * wt
                            den += wt
                        sx, sy = nx / den, ny / den
                    sx = max(-HALF_BOX, min(HALF_BOX, sx))
                    sy = max(-HALF_BOX, min(HALF_BOX, sy))
                    new_l = math.hypot(sx - ux, sy - uy) + math.hypot(sx - vx, sy - vy) + math.hypot(sx - wx, sy - wy)
                    sav = (d1 + d2) - new_l
                    if sav > min_sav:
                        cands.append((sav, u, v, w, e1, e2, sx, sy))
        if not cands:
            break
        cands.sort(reverse=True)
        applied = False
        for _, u, v, w, e1, e2, sx, sy in cands[:20]:
            sid = len(ns)
            ns.append([sx, sy])
            hi_e, lo_e = max(e1, e2), min(e1, e2)
            cand = es[:lo_e] + es[lo_e + 1:hi_e] + es[hi_e + 1:] + [(u, sid), (v, sid), (w, sid)]
            if not is_2ec_peaks(len(ns), cand, ns, n_peaks):
                ns.pop()
                continue
            adj2 = build_adj(len(ns), cand, ns)
            ap2 = all_pairs(len(ns), adj2, list(range(n_peaks)))
            if mean_detour(n_peaks, ap2, eu) <= td_lim:
                es = cand
                applied = True
                break
            ns.pop()
        if not applied:
            break

    # Weiszfeld smoothing of Steiner nodes (idx >= n_peaks)
    for _ in range(15):
        adj_i = [[] for _ in range(len(ns))]
        for a, b in es:
            adj_i[a].append(b)
            adj_i[b].append(a)
        moved = False
        for u in range(n_peaks, len(ns)):
            nbs = adj_i[u]
            if len(nbs) < 3:
                continue
            ox, oy = ns[u]
            sx, sy = ox, oy
            for _k in range(8):
                nx = ny = den = 0.0
                for v in nbs:
                    dd = math.hypot(sx - ns[v][0], sy - ns[v][1])
                    if dd < 1e-4:
                        dd = 1e-4
                    wt = 1.0 / dd
                    nx += ns[v][0] * wt
                    ny += ns[v][1] * wt
                    den += wt
                sx, sy = nx / den, ny / den
            if math.hypot(sx - ox, sy - oy) < 0.04:
                continue
            ns[u] = [max(-HALF_BOX, min(HALF_BOX, sx)), max(-HALF_BOX, min(HALF_BOX, sy))]
            adj2 = build_adj(len(ns), es, ns)
            ap2 = all_pairs(len(ns), adj2, list(range(n_peaks)))
            if mean_detour(n_peaks, ap2, eu) > td_lim:
                ns[u] = [ox, oy]
            else:
                moved = True
        if not moved:
            break
    return ns, es


def add_rim_spurs(nodes, edges, px, py, pw, tot_pop, pgrid, target_cov=TARGET_COV, top_k=160):
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    covered = bytearray(len(pw))
    cov_pop = 0.0
    for u, v in edges:
        cov_pop += mark_seg(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, covered)
    target_pop = target_cov * tot_pop

    cs = 2.0
    eg = {}

    def add_e(eidx):
        uu, vv = edges[eidx]
        x0 = int(math.floor(min(nodes[uu][0], nodes[vv][0]) / cs)) - 1
        x1 = int(math.floor(max(nodes[uu][0], nodes[vv][0]) / cs)) + 1
        y0 = int(math.floor(min(nodes[uu][1], nodes[vv][1]) / cs)) - 1
        y1 = int(math.floor(max(nodes[uu][1], nodes[vv][1]) / cs)) + 1
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                eg.setdefault((gx, gy), []).append(eidx)

    for eidx in range(len(edges)):
        add_e(eidx)

    def nearest_pt(tx, ty):
        gx0, gy0 = int(math.floor(tx / cs)), int(math.floor(ty / cs))
        bd2 = 1e18
        bpt = None
        bei = -1
        bt = 0.0
        seen = set()
        for r in (1, 2, 4, 16):
            for gx in range(gx0 - r, gx0 + r + 1):
                for gy in range(gy0 - r, gy0 + r + 1):
                    for ei in eg.get((gx, gy), ()):
                        if ei in seen:
                            continue
                        seen.add(ei)
                        u, v = edges[ei]
                        ax, ay = nodes[u]
                        bx, by = nodes[v]
                        vx, vy = bx - ax, by - ay
                        l2 = vx * vx + vy * vy
                        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((tx - ax) * vx + (ty - ay) * vy) / l2))
                        cx2, cy2 = ax + vx * t, ay + vy * t
                        d2 = (tx - cx2) ** 2 + (ty - cy2) ** 2
                        if d2 < bd2:
                            bd2, bpt, bei, bt = d2, (cx2, cy2), ei, t
            if bd2 <= ((r - 1) * cs) ** 2:
                break
        if bei == -1:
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

    pcells = {}
    for i in range(len(pw)):
        if not covered[i]:
            pcells.setdefault((int(math.floor(px[i] / SPUR_CELL)), int(math.floor(py[i] / SPUR_CELL))), []).append(i)

    cos8 = [math.cos(k * math.pi / 4.0) for k in range(8)]
    sin8 = [math.sin(k * math.pi / 4.0) for k in range(8)]

    while cov_pop < target_pop:
        cands = []
        dead = []
        for k, idxs in pcells.items():
            ws = wx = wy = 0.0
            alive = []
            for idx in idxs:
                if not covered[idx]:
                    w = pw[idx]
                    ws += w
                    wx += px[idx] * w
                    wy += py[idx] * w
                    alive.append(idx)
            if ws > 0:
                pcells[k] = alive
                cands.append((ws, wx / ws, wy / ws))
            else:
                dead.append(k)
        for k in dead:
            del pcells[k]
        if not cands:
            break
        cands.sort(reverse=True)
        best = None
        best_r = -1.0
        for _, cx, cy in cands[:top_k]:
            d, (ax, ay), ei, t = nearest_pt(cx, cy)
            if d < 0.008:
                continue
            vx, vy = (cx - ax) / d, (cy - ay) / d
            for b in (0.98, 0.78, 0.55, 0.28, 0.0):
                td = d - b
                if td < 0.008:
                    continue
                tx, ty = ax + vx * td, ay + vy * td
                if abs(tx) > HALF_BOX or abs(ty) > HALF_BOX:
                    continue
                g = seg_gain(ax, ay, tx, ty, px, py, pw, pgrid, covered)
                if g <= 0:
                    continue
                r = g / (td + SPUR_EPS)
                if r > best_r:
                    best_r = r
                    best = (ax, ay, tx, ty, ei, t, g)
        if best is None:
            break
        ax, ay, tx, ty, ei, t, g = best
        # 8-direction local tip refinement
        for k in range(8):
            ca, sa = cos8[k], sin8[k]
            for step in (0.18, 0.38):
                nx, ny = tx + ca * step, ty + sa * step
                if abs(nx) > HALF_BOX or abs(ny) > HALF_BOX:
                    continue
                nd = math.hypot(nx - ax, ny - ay)
                if nd < 0.008:
                    continue
                ng = seg_gain(ax, ay, nx, ny, px, py, pw, pgrid, covered)
                if ng > 0 and ng / (nd + SPUR_EPS) > best_r:
                    best_r = ng / (nd + SPUR_EPS)
                    tx, ty, g = nx, ny, ng
        # Binary-search trim along ray with zero coverage loss
        lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = (lo + hi) * 0.5
            if seg_gain(ax, ay, ax + (tx - ax) * mid, ay + (ty - ay) * mid, px, py, pw, pgrid, covered) >= g - 1e-12:
                hi = mid
            else:
                lo = mid
        tx = max(-HALF_BOX, min(HALF_BOX, ax + (tx - ax) * hi))
        ty = max(-HALF_BOX, min(HALF_BOX, ay + (ty - ay) * hi))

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
            add_e(ei)
            add_e(len(edges) - 1)
        nid = len(nodes)
        nodes.append([tx, ty])
        edges.append((anchor, nid))
        add_e(len(edges) - 1)
        cov_pop += mark_seg(nodes[anchor][0], nodes[anchor][1], tx, ty, px, py, pw, pgrid, covered)

    return nodes, edges, cov_pop / tot_pop


def design(city):
    peaks = [[float(p[0]), float(p[1])] for p in city["peaks"]]
    people = city["people"]
    n_peaks = len(peaks)
    nodes = [list(p) for p in peaks]
    px, py, pw, tot_pop, pgrid = build_pop_index(people)

    # Step 1: Pop-weighted multi-start TSP-2EC planarized backbone
    tour, eu = pop_tsp_2opt(nodes, px, py, pw, tot_pop, pgrid)
    edges = [(min(tour[i], tour[(i + 1) % n_peaks]), max(tour[i], tour[(i + 1) % n_peaks])) for i in range(n_peaks)]
    nodes, edges = planarize(nodes, edges)

    # Step 2: Greedy detour-cutting chords weighted by population coverage
    covered = bytearray(len(pw))
    for u, v in edges:
        mark_seg(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, covered)
    eset = set(edges)
    while True:
        adj = build_adj(len(nodes), edges, nodes)
        ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
        if mean_detour(n_peaks, ap, eu) <= TARGET_DETOUR:
            break
        best = None
        best_val = -1.0
        for i in range(n_peaks):
            for j in range(i + 1, n_peaks):
                if (i, j) in eset:
                    continue
                d = eu[i][j]
                if ap[i][j] / d < 1.25:
                    continue
                sav = 0.0
                for a in range(n_peaks):
                    ai, aj = ap[a][i], ap[a][j]
                    apa, eua = ap[a], eu[a]
                    for b in range(a + 1, n_peaks):
                        nd = ai + d + ap[j][b]
                        nd2 = aj + d + ap[i][b]
                        if nd2 < nd:
                            nd = nd2
                        if nd < apa[b]:
                            sav += (apa[b] - nd) / eua[b]
                if sav <= 0:
                    continue
                g = seg_gain(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], px, py, pw, pgrid, covered)
                val = (sav + POP_CHORD_W * g / tot_pop) / (d + 0.1)
                if val > best_val:
                    best_val = val
                    best = (i, j)
        if best is None:
            break
        edges.append(best)
        eset.add(best)
    nodes, edges = planarize(nodes, edges)

    # Step 3: Longest-first 2EC edge pruning
    changed = True
    while changed:
        changed = False
        for ei in sorted(range(len(edges)), key=lambda i: dist(nodes[edges[i][0]], nodes[edges[i][1]]), reverse=True):
            cand = edges[:ei] + edges[ei + 1:]
            if not is_2ec_peaks(len(nodes), cand, nodes, n_peaks):
                continue
            adj = build_adj(len(nodes), cand, nodes)
            ap = all_pairs(len(nodes), adj, list(range(n_peaks)))
            if mean_detour(n_peaks, ap, eu) <= TARGET_DETOUR:
                edges = cand
                changed = True
                break

    # Step 4: Strict 2EC-preserving Fermat-Weber Steiner Y-junction splits + smoothing
    nodes, edges = shorten_angles_2ec(nodes, edges, n_peaks, eu, TARGET_DETOUR, MIN_FERMAT_SAV, 120)
    nodes, edges = planarize(nodes, edges)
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

    # Step 5: Deep multi-bend population-corridor routing
    covered = bytearray(len(pw))
    for u, v in edges:
        mark_seg(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, pgrid, covered)
    cell_pts = {}
    for i in range(len(pw)):
        if not covered[i]:
            cell_pts.setdefault((int(math.floor(px[i])), int(math.floor(py[i]))), []).append(i)
    failed = set()
    for _ in range(250):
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
        for _, cx, cy in cands[:180]:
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

    # Step 6: Fine 0.5km rim-hugging spurs with 8-dir refinement and binary-search trim
    nodes, edges, _ = add_rim_spurs(nodes, edges, px, py, pw, tot_pop, pgrid, TARGET_COV, 160)

    return {
        "nodes": [[round(x, 4), round(y, 4)] for x, y in nodes],
        "links": [[int(a), int(b)] for a, b in edges],
        "peaks": list(range(n_peaks)),
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    json.dump(design(city), open(sys.argv[2], "w"))
