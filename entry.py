"""Shenxun's entry for Beat the Slime Mould (Taskmarket, Dec 2026).

Input: city.json with only 'people' and 'peaks'. Output: network.json.
Method, deterministic and city-agnostic:
  1. Build a short Euclidean TSP cycle over all peaks (2-edge-connected, no bridges).
  2. Greedily add chords with the largest reduction in mean all-pairs detour per km,
     then prune redundant edges while keeping the graph bridgeless and detour <= 1.32.
  3. Cover population with short leaf spurs attached to the densified robust core.
     A spur carries no counted peak, so it adds no counted single-edge cut exposure.
Only numpy, scipy and networkx are used. No files other than argv[2] are written.
"""
import json, math, sys
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

TARGET_DETOUR = 1.32
COVER_TARGET = 0.76
PRUNE_TARGET = 0.7595
CAND_N = 150
DENSITY = 0.5


def tsp(points):
    P = np.array(points, float); n = len(P)
    Dm = np.linalg.norm(P[:, None] - P[None], axis=2)
    best = None; bestL = 1e99
    for start in range(n):
        unvis = set(range(n)); cur = start; tour = [cur]; unvis.remove(cur)
        while unvis:
            nxt = min(unvis, key=lambda j: Dm[cur, j])
            tour.append(nxt); unvis.remove(nxt); cur = nxt
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    a, b = tour[i - 1], tour[i]; c, d = tour[j], tour[(j + 1) % n]
                    if Dm[a, c] + Dm[b, d] < Dm[a, b] + Dm[c, d] - 1e-9:
                        tour[i:j + 1] = reversed(tour[i:j + 1]); improved = True
        L = sum(Dm[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < bestL - 1e-9:
            bestL = L; best = tour
    return best, bestL


def core(c):
    P = np.array(c['peaks'], float); n = len(P)
    Dm = np.linalg.norm(P[:, None] - P[None], axis=2)
    tour, L = tsp(P)
    edges = set(tuple(sorted((tour[i], tour[(i + 1) % n]))) for i in range(n))
    G = nx.Graph()
    for i in range(n):
        G.add_edge(tour[i], tour[(i + 1) % n], weight=Dm[tour[i], tour[(i + 1) % n]])
    dist = np.array([[nx.shortest_path_length(G, i, j, weight='weight') for j in range(n)] for i in range(n)], float)
    Dinv = np.where(Dm > 0, 1 / np.where(Dm > 0, Dm, 1), 0)
    while np.mean(dist * Dinv) > TARGET_DETOUR:
        best = None
        for u in range(n):
            for v in range(u + 1, n):
                if (u, v) in edges:
                    continue
                w = Dm[u, v]
                cand = np.minimum(dist, np.minimum(dist[:, [u]] + w + dist[[v]], dist[:, [v]] + w + dist[[u]]))
                gain = np.mean((dist - cand) * Dinv)
                if gain <= 1e-12:
                    continue
                ratio = gain / w
                if best is None or ratio > best[0]:
                    best = (ratio, u, v, cand, w)
        if best is None:
            break
        _, u, v, dist, w = best
        edges.add((u, v)); G.add_edge(u, v, weight=w); L += w
    # Remove edges that are no longer needed, keeping a bridgeless graph and detour bound.
    for u, v in sorted(list(edges), key=lambda e: -Dm[e[0], e[1]]):
        if len(edges) <= n:
            break
        H = nx.Graph(); H.add_nodes_from(range(n))
        for a, b in edges:
            if (a, b) != (u, v):
                H.add_edge(a, b, weight=Dm[a, b])
        if not nx.is_connected(H) or len(list(nx.bridges(H))) > 0:
            continue
        dd = np.array([[nx.shortest_path_length(H, i, j, weight='weight') for j in range(n)] for i in range(n)], float)
        if int(np.sum((dd - dist) > 1e-7)) == 0:
            continue
        if np.mean(dd * Dinv) <= TARGET_DETOUR + 1e-9:
            edges.remove((u, v)); dist = dd; L -= Dm[u, v]
    return P, sorted(edges), L


def add_chain(nodes, edges, start_id, end_xy, spacing=DENSITY, end_id=None):
    s = nodes[start_id]; e = np.array(end_xy, float); d = float(np.linalg.norm(e - s))
    if d < 1e-9:
        return start_id
    k = max(1, int(math.ceil(d / spacing)))
    prev = start_id
    for j in range(1, k + 1):
        if j == k and end_id is not None:
            edges.append((prev, int(end_id))); prev = int(end_id)
        else:
            p = s + (e - s) * (j / k) if j < k else e
            nodes.append(p); idx = len(nodes) - 1; edges.append((prev, idx)); prev = idx
    return prev


def solve(c):
    Ppeaks, core_edges, Lcore = core(c)
    nodes = [np.array(p, float) for p in Ppeaks]; edges = []
    for u, v in core_edges:
        add_chain(nodes, edges, u, Ppeaks[v], end_id=v)
    arr = np.array(c['people'], float); X = arr[:, :2]; W = arr[:, 2]; totalW = float(W.sum())

    def covered_by(a, b, pts):
        v = b - a; vv = float(v @ v)
        if vv < 1e-18:
            return np.linalg.norm(pts - a, axis=1) <= 1.0
        t = np.clip(((pts - a) @ v) / vv, 0, 1)
        return np.linalg.norm(pts - (a + t[:, None] * v), axis=1) <= 1.0

    covered = np.zeros(len(X), bool)
    for u, v in edges:
        covered |= covered_by(nodes[u], nodes[v], X)
    while float(W[covered].sum()) / totalW < COVER_TARGET:
        unc = ~covered
        idx = np.where(unc)[0]
        order = idx[np.argsort(-W[idx], kind='stable')]
        cand = []
        for i in order:
            if all(np.linalg.norm(X[i] - X[j]) > 1.0 for j in cand):
                cand.append(i)
            if len(cand) >= CAND_N:
                break
        nodeXY = np.array(nodes); tree = cKDTree(nodeXY)
        best = None
        for i in cand:
            _, ni = tree.query(X[i]); a = nodes[int(ni)]; b = X[i]
            length = float(np.linalg.norm(b - a))
            if length < 0.05:
                continue
            gainmask = unc & covered_by(a, b, X); gain = float(W[gainmask].sum())
            val = gain / max(length, 0.2)
            if best is None or val > best[0]:
                best = (val, int(ni), i, length, gainmask)
        if best is None:
            break
        _, ni, i, length, gainmask = best
        add_chain(nodes, edges, ni, X[i].copy()); covered |= gainmask
    net = {'nodes': [[float(x), float(y)] for x, y in nodes],
           'links': [[int(a), int(b)] for a, b in edges],
           'peaks': list(range(len(Ppeaks)))}
    return prune_leaf_spurs(net, arr)


def prune_leaf_spurs(net, people, target=PRUNE_TARGET):
    """Shave non-peak leaf edges with the least unique population coverage."""
    nodes_arr = np.array(net['nodes'], float); E = np.array(net['links'], int)
    peaks = set(net['peaks']); n = len(nodes_arr); m = len(E)
    X = people[:, :2]; W = people[:, 2]; total = float(W.sum())
    masks = []
    for a, b in E:
        p, q = nodes_arr[a], nodes_arr[b]; v = q - p; vv = float(v @ v)
        if vv < 1e-18:
            mask = np.linalg.norm(X - p, axis=1) <= 1.0
        else:
            t = np.clip(((X - p) @ v) / vv, 0, 1)
            mask = np.linalg.norm(X - (p + t[:, None] * v), axis=1) <= 1.0
        masks.append(mask)
    masks = np.array(masks, bool)
    deg = np.zeros(n, int)
    for a, b in E:
        deg[a] += 1; deg[b] += 1
    active = np.ones(m, bool); counts = masks.astype(np.int16).sum(axis=0)
    covered = float(W[counts > 0].sum()); need = target * total
    while covered - need > 1e-7:
        best = None
        for i, (a, b) in enumerate(E):
            if not active[i]:
                continue
            leaf = b if deg[b] == 1 and a != b else (a if deg[a] == 1 else -1)
            if leaf < 0 or leaf in peaks:
                continue
            loss = float(W[(counts == 1) & masks[i]].sum())
            if loss <= covered - need + 1e-8:
                if best is None or loss < best[0]:
                    best = (loss, i)
        if best is None:
            break
        loss, i = best; active[i] = False
        a, b = map(int, E[i]); deg[a] -= 1; deg[b] -= 1; counts -= masks[i].astype(np.int16); covered -= loss
    return {'nodes': net['nodes'], 'links': [list(map(int, E[i])) for i in range(m) if active[i]], 'peaks': net['peaks']}


if __name__ == '__main__':
    city = json.load(open(sys.argv[1], encoding='utf-8'))
    net = solve(city)
    json.dump(net, open(sys.argv[2], 'w', encoding='utf-8'))
