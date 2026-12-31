# BloodVector architecture

BloodVector is a single-binary approximate nearest-neighbour vector index written in Blood
0.0.28. The engine is pure (`*.blood`, no effects), the binary wraps it in a CLI, an HTTP API
and an inline browser UI. This document describes the data layout, the graph algorithms, the
persistence format and the trade-offs behind each choice.

## 1. Module map

| file | role |
|---|---|
| `engine.blood` | `Index` struct, structure-of-arrays metadata, exact L2 / cosine distances, binary heaps, exact brute force, int8 quantization |
| `hnsw.blood` | deterministic levels, greedy layer descent, ef-bounded layer search, diversity heuristic, insert / link maintenance / search, tombstone delete |
| `dataset.blood` | xorshift64 generator, clustered dataset, `build_index`, `recall_at_k` |
| `persist.blood` | binary encode/decode (`to_bytes` / `from_bytes`) + atomic `save_index` / `load_index` |
| `project.blood` | sampled 2D PCA (two power-iteration axes) and projection of stored vectors and query vectors |
| `server.blood` | `http.App` layer, routes, JSON request/response structs, shared mutex state |
| `web_ui.blood` | inline dark HTML/CSS/JS console (raw string constant `INDEX_HTML`) |
| `main.blood` | CLI: `bench`, `serve`, `info`, `help`; seeding on first start |
| `engine_tests.blood` | distance values, graph invariants, recall, delete, filter, persistence, projection |
| `server_tests.blood` | every endpoint through `http.call(.Get|.Post|.Delete, ...)` |
| `bench/baseline.py` | bit-identical dataset generator, pure-stdlib HNSW baseline, numpy brute force |
| `bench/bench.py` | 3-run medians, checksum verification, markdown + `results.json` |

## 2. Data layout

All vectors live in one flat `Vec<f32>` of length `count * dims`. Vector `i` starts at
`i * dims`; ids are dense `u32` values in insertion order and never reused. Parallel arrays:

* `inv_norms: Vec<f32>` – `1 / ||v||` for cosine (precomputed once per insert);
* `q_scale: Vec<f32>` and `quant: Vec<i8>` – per-vector absmax int8 codes;
* `labels: Vec<str>`, `groups: Vec<i64>`, `scores: Vec<f32>` – structure-of-arrays metadata;
* `deleted: Vec<u8>` – tombstone flags;
* `levels: Vec<u8>` – node height;
* `links0: Vec<u32>` (`count * M0`) + `deg0: Vec<u8>` – layer 0 adjacency, fixed slots per node;
* `up_base: Vec<u64>`, `up_links: Vec<u32>`, `up_deg: Vec<u8>` – upper layers (level >= 1),
  `M` slots per level, addressed by `up_base[node] + (level - 1) * M`;
* `visited: Vec<u32>` + `stamp: u32` – search-scratch stamps so no `HashSet` allocation is
  needed per query (wrap-around clears the array).

Because adjacency uses fixed slots, the struct is trivially serialisable and there is no
per-node `Vec` allocation; the cost is `M0 * 4 = 128` bytes of reserved layer-0 slots per
node regardless of its current degree.

## 3. Distances

* `l2_sq(a, b)` – squared L2, no sqrt (monotone, cheaper).
* `cosine_dist(a, b, inv_a, inv_b) = max(0, 1 - (a·b) * inv_a * inv_b)`, default metric.
* `dist_query_off(index, q, q_off, q_inv, metric, node, use_quant)` is the single hot distance
  used by traversal; `use_quant = true` reads the int8 codes scaled by `q_scale[node]`, while
  the candidate rerank always uses exact f32.

Identical vectors give cosine distance `0` (tested) and L2 `0`; orthogonal vectors give
cosine `1`. Ties are broken by smaller id everywhere (`pair_less`) so every run is
deterministic.

## 4. HNSW

Parameters: `M = 16`, `M0 = 32`, `efConstruction = 200`, `efSearch` default 64 (per-request),
max 24 levels.

* **Levels** – `level_for(id)` seeds an xorshift64 stream from
  `id * 6364136223846793005 + 1442695040888963407` and advances while `h & 0xffff < 23552`
  (`23552 / 65536 = 0.3594 = 1 / ln(16)`), so the expected distribution matches the
  `1/ln(M)` HNSW invariant without a global RNG. Levels depend only on `id`.
* **Search on a layer** (`search_layer`) – best-first search with a min-heap of candidates
  and a max-heap of at most `ef` results (both explicit array heaps over `(dist, id)`), no
  recursion. It stops when the closest unexplored candidate is farther than the worst kept
  result. A visited stamp prevents re-expansion. Every node is expanded as a routing hop, but
  only live (and group-matching) nodes enter the result heap. Tombstones therefore keep the
  graph navigable after deletes.
* **Insert** – descend greedily (ef = 1) from the entry point through layers above the new
  node's level; on each level `<= level` run `search_layer(efConstruction)`, select at most
  `M` (or `M0` at layer 0) neighbours with the diversity heuristic, set the new node's
  links and add a back-link from every selected neighbour.
* **Diversity heuristic** (`select_neighbors`) – candidates sorted by distance to the base
  node; keep a candidate only when it is closer to the base than to every already-kept
  neighbour; fill remaining slots with the closest leftovers. When a neighbour's list is
  full during back-link insertion, its `cap + 1` candidates are re-selected with the same
  heuristic rather than dropping the farthest. This keeps cross-cluster bridges: with plain
  farthest-drop pruning the early implementation fragmented into per-cluster components
  (a 300-node / 6-cluster test searched only 53 nodes and a group filter returned 0 hits).
* **Search** – greedy descent through layers `max_level..1`, then `search_layer(ef, layer 0)`,
  then exact f32 rerank of the returned candidates and top-k extraction. `visited` counts
  distance evaluations on layer 0 and is returned to the API.

Trade-off: the heuristic costs more distance evaluations during build (`O(cap * candidates)`
per selection) and is the main reason the native build is much slower than the query path.

## 5. Quantization

`quantize` uses a per-vector absmax scale (`max_abs / 127`) and rounds to nearest int8.
`quant` stores the codes; `q_scale` rebuilds an approximation `code * scale`. With
`use_quant = true` the traversal distances use the int8 approximation and the final top-k is
reranked with exact f32 distances, so quantization changes which candidates are proposed
(recall) but not the reported distance precision. Codes add `dims` bytes per vector.

## 6. Filtering

Metadata filtering (`group == g`) is applied **during** traversal (pre-filter on the result
heap, rerank after): only matching live nodes enter the `ef`-sized result set, while
non-matching nodes still route the search. This returns exact top-k within the group when
the traversal reaches them; it has no recall loss for reachable nodes, unlike naive
post-filtering which can return fewer than `k` results. The cost is latency: when the group
is small, the search must explore until `ef` matching nodes are found, which on 2000 seeded
vectors visited 1999 nodes for a rare group. Post-filtering would be cheaper but can
underfill `k`; a per-group sub-index would be the next step.

## 7. Persistence

Little-endian binary image, magic `BVEC`, version 1:

```
"BVEC" | version u32 | dims u32 | count u32 | metric u8 | entry u32 | max_level u32
| default_ef u32 | up_len u32 | up_deg_len u32
vectors count*dims f32 | inv_norms count f32 | q_scale count f32 | quant count*dims i8
labels: [len u32, bytes]* | groups count i64 | scores count f32 | deleted count u8
levels count u8 | links0 count*M0 u32 | deg0 count u8 | up_base count u64
up_links up_len u32 | up_deg up_deg_len u8
```

`from_bytes` bounds-checks every block and fails `std.Malformed` with the offending offset
on a short or trailing-byte buffer; round-trip tests compare search results id-for-id and
distance-for-distance. `save_index` writes with `write_atomic`. On the server every insert
and delete re-serialises the whole index and rewrites the file (a snapshot per mutation);
there is no write-ahead log or compaction.

## 8. 2D projection

`projected_sample(n, seed)` picks up to `n` live ids with a stride, mean-centres the sample
and runs two power iterations (16 steps each): first axis from a seeded xorshift start
vector, second axis deflated against the first (Gram–Schmidt). This approximates PCA without
a covariance matrix; it is deterministic per (sample, seed) and O(sample * dims * 16). The
projection is refit per `/api/sample` request (twice when a `q` query vector is supplied);
the UI highlights the query and top-k on the canvas.

## 9. HTTP server

`pub layer App(move index: Index, move data_path: str): http.App needs { std.sys.Fs }` owns
`std.sync.Shared<std.sync.Mutex<Index>>`. `handle` dispatches on `req.route_id()`; all state
access goes through `with_mutex`, so searches and mutations are serialised by one mutex.
Mutation endpoints snapshot `s.to_bytes()` under the lock and write the file after releasing
it. Query parameters are parsed with `std.text.split`/`split_once`; request bodies with
`std.json.decode_bytes` (derived structs with defaults and `Option` fields). Errors are JSON
`{"code","message"}` objects: 400 invalid JSON / dims / metric / k / id, 404 unknown id or
route, 500 persist failure.

`GET /api/sample?n=&seed=&q=` fits the projection, returns up to 1000 sampled points and,
when `q` parses to `dims` floats, the projected query point. `GET /api/vectors/{id}` returns
tombstoned vectors with `deleted: true`; `DELETE` is idempotent only once (second delete is
404).

The server binds `127.0.0.1` via `http.serve(port)`, seeds 2000 x 32d / 16 clusters on first
start when the data file is missing, and logs the URL to stderr.

## 10. Memory accounting

`Index.memory_bytes()` sums vectors, inverse norms, quantized codes and scales, adjacency
slots, levels/flags, scratch visited stamps, metadata scalars and label payload (+24 bytes
per label). Measured 11.0 MB for 20,000 x 64d: 5.12 MB vectors, 1.28 MB int8 codes, 1.22 MB
layer-0 links, ~2.6 MB upper links and metadata. The Python HNSW baseline stores Python
lists/floats and reports process peak RSS instead (not directly comparable).

## 11. Benchmarks

`bench/bench.py` runs Blood `bench 20000 64` three times, the pure-Python HNSW port three
times (separate processes, started concurrently, one core each on the 8-core host) and numpy
brute force three times, reports medians and writes `bench/results.json`. The dataset
generator in `baseline.py` reproduces the xorshift stream and f32 arithmetic of
`dataset.blood`; both sides print a FNV-1a checksum over the raw f32 bits and `bench.py`
checks they are equal (they are, at 2000 and 20000 vectors).

Known limits: Python HNSW has the same algorithm, so its distance loop (~2-3 µs per 64-dim
pair via `math.sumprod` in CPython 3.14) is the bottleneck, not the graph logic; numpy brute
force is exact, vectorised and faster than HNSW for small n or when ef is large relative to
log n, but its cost grows linearly with n and it has no metadata filter or int8 mode.
