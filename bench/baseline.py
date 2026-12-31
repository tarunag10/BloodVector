#!/usr/bin/env python3
"""Python baselines for BloodVector.

Two honest comparisons on the same generated dataset as `bloodvector bench`:

  * ``hnsw``  - pure-stdlib HNSW with the same parameters and heuristics as the Blood
                engine (M=16, M0=32, efConstruction=200, same deterministic level function,
                same diversity selection and backlink re-selection, binary heaps, greedy
                descent + ef-bounded search on layer 0, exact f32 rerank).
  * ``brute`` - numpy brute force: cosine distances of the query against the full matrix
                (one matrix-vector product per query) then argpartition for top-k. This is
                the "fast exact ceiling" on this host, not an approximate index.

The clustered dataset generator is a bit-for-bit port of `dataset.blood` (xorshift64
stream, centres in [-1,1]^dims, points = centre + 0.125 * uniform noise, all in f32).
Both baselines print a JSON object with the same field names as `bloodvector bench`,
including ``dataset_checksum`` which bench.py asserts equals the Blood checksum.

Usage:
    baseline.py hnsw  [n] [dims]      # default n=20000 dims=64 clusters=64 nq=100
    baseline.py brute [n] [dims]
"""
import heapq
import json
import math
import resource
import struct
import sys
import time

import numpy as np

M = 16
M0 = 32
EF_CONSTRUCTION = 200
MAX_LEVELS = 24
K = 10
EF = 64
NQ = 100
SEED = 7777
MASK64 = (1 << 64) - 1
FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211


def xorshift(x: int) -> int:
    x ^= (x << 13) & MASK64
    x ^= x >> 7
    x ^= (x << 17) & MASK64
    return x & MASK64


def raw_stream(seed: int, count: int):
    """The `next_u32()` stream of dataset.blood's Gen as a numpy uint32 array."""
    state = seed | 1
    out = [0] * count
    for i in range(count):
        state ^= (state << 13) & MASK64
        state ^= state >> 7
        state ^= (state << 17) & MASK64
        state &= MASK64
        out[i] = (state >> 32) & 0xFFFFFFFF
    return np.array(out, dtype=np.uint32)


def f32_from_raw(raw) -> np.ndarray:
    """next_f32(): ((u & 0xffffff) / 2^23) - 1, exact in f32."""
    u = (raw & np.uint32(0xFFFFFF)).astype(np.float32)
    return (u / np.float32(8388608.0) - np.float32(1.0)).astype(np.float32)


def gen_dataset(n, dims, clusters, nq, seed=SEED):
    """Bit-identical port of gen_dataset() in dataset.blood."""
    centers_draws = clusters * dims
    point_draws = n * (dims + 1)
    query_draws = nq * (dims + 1)
    raw = raw_stream(seed, centers_draws + point_draws + query_draws)
    centers = f32_from_raw(raw[:centers_draws]).reshape(clusters, dims)
    off = centers_draws
    pblock = raw[off:off + point_draws].reshape(n, dims + 1)
    groups = (pblock[:, 0].astype(np.uint64) % clusters).astype(np.int64)
    noise = (f32_from_raw(pblock[:, 1:]) * np.float32(0.125)).astype(np.float32)
    data = (centers[groups] + noise).astype(np.float32)
    off += point_draws
    qblock = raw[off:off + query_draws].reshape(nq, dims + 1)
    qgroups = (qblock[:, 0].astype(np.uint64) % clusters).astype(np.int64)
    qnoise = (f32_from_raw(qblock[:, 1:]) * np.float32(0.125)).astype(np.float32)
    queries = (centers[qgroups] + qnoise).astype(np.float32)
    return data, groups, queries, centers


def data_checksum(data: np.ndarray) -> int:
    h = FNV_OFFSET
    bits = data.astype(np.float32).view(np.uint32).ravel()
    for x in bits.tolist():
        h = ((h ^ int(x)) * FNV_PRIME) & MASK64
    return h


def level_for(node_id: int) -> int:
    seed = (node_id * 6364136223846793005 + 1442695040888963407) & MASK64
    h = xorshift(seed)
    lvl = 0
    while lvl + 1 < MAX_LEVELS:
        if (h & 65535) < 23552:
            lvl += 1
            h = xorshift(h)
        else:
            break
    return lvl


def l2_sq(a, b):
    s = 0.0
    for i in range(len(a)):
        d = a[i] - b[i]
        s += d * d
    return s


class Hnsw:
    """Same algorithm as hnsw.blood, written for a pure-Python baseline."""

    def __init__(self, data, dims):
        self.dims = dims
        self.n = 0
        self.vecs = []
        self.inv = []
        self.levels = []
        self.links0 = []
        self.up = []      # per node: list of neighbour lists, index 0 == layer 1
        self.entry = 0
        self.max_level = 0
        self._sumprod = math.sumprod

    # --- distance ---------------------------------------------------------
    def dist_q(self, q, inside, inv_q, node):
        s = self._sumprod(q, self.vecs[node]) * inv_q * self.inv[node]
        d = 1.0 - s
        return 0.0 if d < 0.0 else d

    def dist_ab(self, a, b):
        s = self._sumprod(self.vecs[a], self.vecs[b]) * self.inv[a] * self.inv[b]
        d = 1.0 - s
        return 0.0 if d < 0.0 else d

    # --- heaps ------------------------------------------------------------
    def search_layer(self, q, qinv, ep, epd, ef, layer):
        # returns (sorted candidates [(d, id)], evals)
        visited = {ep}
        cand = [(epd, ep)]
        res = [(-epd, -ep)]  # max-heap keyed by (-d, -id): root is the worst kept pair
        evals = 0
        while cand:
            cd, cid = heapq.heappop(cand)
            worst_d = -res[0][0]
            worst_i = -res[0][1]
            if len(res) >= ef and (cd > worst_d or (cd == worst_d and cid > worst_i)):
                break
            nbrs = self.links0[cid] if layer == 0 else self.up[cid][layer - 1]
            for nb in nbrs:
                if nb in visited:
                    continue
                visited.add(nb)
                evals += 1
                d2 = self.dist_q(q, None, qinv, nb)
                worst_d = -res[0][0]
                worst_i = -res[0][1]
                if len(res) < ef or d2 < worst_d or (d2 == worst_d and nb < worst_i):
                    heapq.heappush(cand, (d2, nb))
                    if len(res) < ef:
                        heapq.heappush(res, (-d2, -nb))
                    elif d2 < worst_d or (d2 == worst_d and nb < worst_i):
                        heapq.heapreplace(res, (-d2, -nb))
        out = sorted((-d, -i) for d, i in res)
        return out, evals

    def greedy_layer(self, q, qinv, ep, epd, layer):
        cur, cd = ep, epd
        while True:
            improved = False
            nbrs = self.links0[cur] if layer == 0 else self.up[cur][layer - 1]
            for nb in nbrs:
                d = self.dist_q(q, None, qinv, nb)
                if d < cd or (d == cd and nb < cur):
                    cd, cur = d, nb
                    improved = True
            if not improved:
                break
        return cur, cd

    def select_neighbors(self, cands, max_deg):
        selected = []
        for d, cid in cands:
            if len(selected) >= max_deg:
                break
            good = True
            for s in selected:
                if self.dist_ab(cid, s) < d:
                    good = False
                    break
            if good:
                selected.append(cid)
        if len(selected) < max_deg:
            present = set(selected)
            for d, cid in cands:
                if len(selected) >= max_deg:
                    break
                if cid not in present:
                    selected.append(cid)
                    present.add(cid)
        return selected

    def add_link(self, a, b, layer, cap):
        nbrs = self.links0[a] if layer == 0 else self.up[a][layer - 1]
        if b in nbrs:
            return
        if len(nbrs) < cap:
            nbrs.append(b)
            return
        pairs = sorted([(self.dist_ab(a, x), x) for x in nbrs] + [(self.dist_ab(a, b), b)])
        keep = self.select_neighbors(pairs, cap)
        if layer == 0:
            self.links0[a] = keep
        else:
            self.up[a][layer - 1] = keep

    def insert(self, values):
        node_id = self.n
        v = values.tolist() if hasattr(values, 'tolist') else list(values)
        self.vecs.append(v)
        n2 = self._sumprod(v, v)
        self.inv.append(1.0 / math.sqrt(n2) if n2 > 0.0 else 0.0)
        lvl = level_for(node_id)
        self.levels.append(lvl)
        self.links0.append([])
        self.up.append([[] for _ in range(lvl)])
        self.n += 1
        if node_id == 0:
            self.entry = 0
            self.max_level = lvl
            return node_id
        qinv = self.inv[node_id]
        ep = self.entry
        epd = self.dist_q(v, None, qinv, ep)
        lc = self.max_level
        while True:
            if lc <= lvl:
                cap = M0 if lc == 0 else M
                cands, _ = self.search_layer(v, qinv, ep, epd, EF_CONSTRUCTION, lc)
                selected = self.select_neighbors(cands, cap)
                if lc == 0:
                    self.links0[node_id] = selected
                else:
                    self.up[node_id][lc - 1] = selected
                for nb in selected:
                    self.add_link(nb, node_id, lc, cap)
                if cands:
                    ep, epd = cands[0][1], cands[0][0]
            else:
                ep, epd = self.greedy_layer(v, qinv, ep, epd, lc)
            if lc == 0:
                break
            lc -= 1
        if lvl > self.max_level:
            self.max_level = lvl
            self.entry = node_id
        return node_id

    def search(self, q, k, ef):
        qv = q.tolist() if hasattr(q, 'tolist') else list(q)
        n2 = self._sumprod(qv, qv)
        qinv = 1.0 / math.sqrt(n2) if n2 > 0.0 else 0.0
        if self.n == 0 or k == 0:
            return [], 0
        ef = max(ef, k)
        ep = self.entry
        epd = self.dist_q(qv, None, qinv, ep)
        lc = self.max_level
        while lc > 0:
            ep, epd = self.greedy_layer(qv, qinv, ep, epd, lc)
            lc -= 1
        cands, visited = self.search_layer(qv, qinv, ep, epd, ef, 0)
        reranked = []
        for _c, cid in cands:
            reranked.append((self.dist_q(qv, None, qinv, cid), cid))
        reranked.sort()
        return reranked[:k], visited


def exact_hits(queries, data, inv_data, k=K):
    """numpy exact cosine top-k for recall checks."""
    out = []
    for q in queries:
        qv = q.astype(np.float64)
        qn = np.linalg.norm(qv)
        sims = (data @ qv) * (inv_data / (qn if qn > 0 else 1.0))
        d = 1.0 - sims
        d = np.maximum(d, 0.0)
        idx = np.argpartition(d, k - 1)[:k]
        idx = idx[np.argsort(d[idx], kind="stable")]
        out.append(set(int(i) for i in idx))
    return out


def percentile(sorted_vals, pct):
    n = len(sorted_vals)
    if n == 0:
        return 0
    i = (n * pct) // 100
    return int(sorted_vals[min(i, n - 1)])


def run_hnsw(n, dims, clusters=64):
    data, groups, queries, _c = gen_dataset(n, dims, clusters, NQ)
    checksum = data_checksum(data)
    t0 = time.perf_counter_ns()
    h = Hnsw(data, dims)
    for row in data:
        h.insert(row)
    build_ns = time.perf_counter_ns() - t0
    inv_data = 1.0 / np.sqrt(np.maximum((data.astype(np.float64) ** 2).sum(axis=1), 1e-30))
    exact = exact_hits(queries, data.astype(np.float64), inv_data)
    lat = []
    qtotal = 0
    ok = 0
    for qi, q in enumerate(queries):
        tq = time.perf_counter_ns()
        hits, _vis = h.search(q, K, EF)
        dt = time.perf_counter_ns() - tq
        lat.append(dt)
        qtotal += dt
        ids = set(hits[i][1] for i in range(len(hits)))
        ok += len(ids & exact[qi])
    lat_sorted = sorted(lat)
    recall = ok / (NQ * K)
    print(json.dumps({
        "impl": "python-hnsw",
        "n": n, "dims": dims, "clusters": clusters, "nq": NQ, "k": K, "ef": EF,
        "metric": "cosine", "dataset_checksum": checksum,
        "build_ns": build_ns, "query_ns_total": qtotal,
        "qps": (NQ * 1e9) / qtotal if qtotal else 0.0,
        "p50_ns": percentile(lat_sorted, 50), "p95_ns": percentile(lat_sorted, 95),
        "recall_at_10": recall, "vectors": h.n, "max_level": h.max_level,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }))


def run_brute(n, dims, clusters=64):
    data, groups, queries, _c = gen_dataset(n, dims, clusters, NQ)
    checksum = data_checksum(data)
    t0 = time.perf_counter_ns()
    mat = data.astype(np.float32)
    norms = np.sqrt((mat.astype(np.float64) ** 2).sum(axis=1)).astype(np.float32)
    inv = np.where(norms > 0, 1.0 / np.maximum(norms, 1e-30), 0.0).astype(np.float32)
    build_ns = time.perf_counter_ns() - t0
    lat = []
    qtotal = 0
    exact = exact_hits(queries, data.astype(np.float64), 1.0 / np.sqrt(np.maximum((data.astype(np.float64) ** 2).sum(axis=1), 1e-30)))
    ok = 0
    for qi, q in enumerate(queries):
        tq = time.perf_counter_ns()
        qf = q.astype(np.float32)
        qn = float(np.sqrt(float(np.dot(qf.astype(np.float64), qf.astype(np.float64)))))
        qinv = np.float32(1.0 / qn) if qn > 0 else np.float32(0.0)
        sims = (mat @ qf) * inv * qinv
        d = np.maximum(np.float32(1.0) - sims, np.float32(0.0))
        idx = np.argpartition(d, K - 1)[:K]
        idx = idx[np.argsort(d[idx], kind="stable")]
        dt = time.perf_counter_ns() - tq
        lat.append(dt)
        qtotal += dt
        ok += len(set(int(i) for i in idx) & exact[qi])
    lat_sorted = sorted(lat)
    print(json.dumps({
        "impl": "numpy-brute",
        "n": n, "dims": dims, "clusters": clusters, "nq": NQ, "k": K, "ef": EF,
        "metric": "cosine", "dataset_checksum": checksum,
        "build_ns": build_ns, "query_ns_total": qtotal,
        "qps": (NQ * 1e9) / qtotal if qtotal else 0.0,
        "p50_ns": percentile(lat_sorted, 50), "p95_ns": percentile(lat_sorted, 95),
        "recall_at_10": ok / (NQ * K), "vectors": n, "max_level": 0,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "hnsw"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    dims = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    clusters = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    if mode == "hnsw":
        run_hnsw(n, dims, clusters)
    elif mode == "brute":
        run_brute(n, dims, clusters)
    elif mode == "checksum":
        data, groups, queries, centers = gen_dataset(n, dims, clusters, NQ)
        print(json.dumps({"n": n, "dims": dims, "clusters": clusters, "dataset_checksum": data_checksum(data)}))
    else:
        print("usage: baseline.py hnsw|brute|checksum [n] [dims] [clusters]", file=sys.stderr)
        sys.exit(2)
