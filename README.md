# BloodVector

A single-binary approximate nearest-neighbour vector index written in [Blood](https://github.com/anomalyco/blood)
0.0.28. `Index` stores flat `f32` vectors with structure-of-arrays metadata, an HNSW graph
(M=16 / M0=32, efConstruction=200, configurable efSearch), per-vector int8 quantization with
exact f32 rerank, cosine and squared-L2 distances, metadata group filtering, tombstone
deletes, and a binary persistence format. On top of the pure engine sit a CLI, an HTTP API
and a dark browser console with a 2D PCA scatter of sampled vectors, the query and its top-k.

## Status

**Works**

- HNSW build, search, recall@10 verified against exact brute force in the test suite and in
  `bloodvector bench` (20,000 x 64d clustered dataset: recall@10 1.000 at ef=64).
- Cosine and squared-L2 distances; identical vectors give cosine distance 0 / L2 0.
- Diversity-heuristic neighbour selection and heuristic backlink re-selection; layer 0 is
  connected from the entry point (BFS assertion in `engine_tests.blood`).
- int8 absmax quantization with exact rerank (measured recall@10 1.000 on the 20k benchmark
  dataset and 0.9975 on the 5k x 32d test set; tests assert >= 0.85).
- Group filter applied during traversal (returns only matching group; tests cover full and
  empty groups).
- Tombstone delete (removed from ANN and exact results; live count updated).
- Binary persistence (`BVEC` v1), atomic write, round-trip preserves search results exactly;
  truncated/foreign buffers fail `std.Malformed`.
- CLI: `bench`, `info`, `serve` (`--port`, `--data`), `help`; seeds 2000 x 32d / 16 clusters
  on first start when the data file is missing.
- HTTP API (all endpoints below) + inline dark UI with canvas 2D scatter, query/top-k
  highlight, search/insert/delete, stats cards; verified in a real browser.
- 21 Blood tests green (`blood test`, native engine), engine + HTTP (`http.call`).
- Benchmarks vs pure-stdlib Python HNSW and numpy brute force (3-run medians, matching
  dataset checksum) in `bench/results.json`.

**Partial**

- Deletes are tombstones: nodes stay in the graph as routing hops and memory/link slots are
  never reclaimed; no compaction or re-insert.
- Persistence rewrites the whole snapshot on every insert/delete (`O(n)` per mutation).
- Filtered search is exact for reachable nodes but can visit most of the graph when the
  group is rare (measured 1999 of 2000 nodes visited for a rare group on the seed data); no
  per-group sub-index.
- The 2D view is a two-axis power-iteration PCA over a sample, refit per `/api/sample`
  request (twice when a query vector is supplied), not an exact full covariance PCA.
- All requests share one `std.sync.Mutex<Index>`; mutations are serialised and block
  searches.
- Benchmark Python HNSW runs execute concurrently (3 processes, one core each) to bound
  wall time; see methodology.

**Not done yet**

- No hnswlib / C++ HNSW comparison (hnswlib is not installable in the bench venv; numpy
  brute force is the exact ceiling instead).
- No vector update endpoint (PUT), no batch delete, no id reuse or compaction after delete.
- No write-ahead log; crash between API mutation and snapshot write loses that mutation
  (the file is written atomically after each mutation, so it is never corrupt).
- No per-group or boolean metadata indexes; filter is a group equality only.
- No product/binary quantization or SIMD kernels; distances are scalar loops.
- Server binds `127.0.0.1` only, no TLS, no auth, no CORS configuration.
- `M`, `M0`, `efConstruction` are compile-time constants (only `ef`, `k`, `metric`, `group`,
  quantized on/off are per request).
- The updated GitHub Actions workflow (`.github/workflows/ci.yml`) was not executed on
  GitHub from this host; it runs the same `check` / `test` / `build` / `bench` commands
  locally verified here.

## Quickstart

Requirements: Blood 0.0.28 (`blood --version`), Clang 18 (`BLOOD_CC`), Linux x86_64.

```sh
export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC=$HOME/.local/clang18/bin/clang

blood pkg lock          # resolve package.lock (http, tls)
blood check             # -> ok: check
blood test              # 21 tests, native engine
blood build blood_vector.main -o app
./app help
```

CLI:

```sh
./app bench 20000 64                 # JSON: build/query/p50/p95/recall/memory
./app bench 2000 32                  # smaller run
./app serve --port 8112 --data data/vectors.bin   # seeds 2000 x 32d on first start
./app info --data data/vectors.bin   # JSON stats from the persisted file
```

Open <http://127.0.0.1:8112/> for the console.

Benchmarks (venv has numpy 2.6.0):

```sh
python3 bench/bench.py        # -> bench/results.json, markdown table
python3 bench/baseline.py hnsw 2000 64
python3 bench/baseline.py brute 2000 64
```

## HTTP API

| method | path | body / query | response |
|---|---|---|---|
| GET | `/` | – | inline dark UI (HTML) |
| GET | `/api/health` | – | `{"ok":true,"vectors":2000,"dims":32}` |
| GET | `/api/stats` | – | counts, dims, metric, M/M0, efConstruction, efSearch, max_level, entry, upper_nodes, memory_bytes, data_path |
| GET | `/api/sample` | `n` (default 200, max 1000), `seed` (42), optional `q` (comma-separated vector) | `{"projection","points":[{id,label,group,x,y}],"query":{x,y}\|null,"total","query_error"}` |
| POST | `/api/vectors` | `{"vectors":[{"label":"doc-1","group":1,"values":[...]}]}` | 201 `{"inserted":n,"ids":[...]}` |
| POST | `/api/search` | `{"vector":[...],"k":10,"metric":"cosine"\|"l2","group":null\|int,"ef":64,"quantized":false}` | `{"results":[{id,label,group,score,distance}],"visited","ms","k","ef","metric","quantized"}` |
| GET | `/api/vectors/{id}` | – | stored vector + meta (`deleted` true for tombstones), 404 unknown, 400 bad id |
| DELETE | `/api/vectors/{id}` | – | 204, 404 unknown/already deleted, 400 bad id |

Errors are `{"code":"...","message":"..."}` with 400 (malformed JSON, wrong dims/metric/k/id),
404 (unknown id/route) or 500 (persist failure).

Curl transcript (server started with `./app serve --port 8112 --data data/vectors.bin`,
2000 seeded 32d vectors):

```sh
$ curl -s http://127.0.0.1:8112/api/health
{"ok":true,"vectors":2000,"dims":32}

$ curl -s http://127.0.0.1:8112/api/stats
{"vectors":2000,"live":2000,"deleted":0,"dims":32,"metric":"cosine","m":16,"m0":32,"ef_construction":200,"ef_search":64,"max_level":8,"entry":73,"upper_nodes":737,"memory_bytes":784030,"data_path":"data/vectors.bin"}

$ curl -s -X POST http://127.0.0.1:8112/api/search -H 'content-type: application/json' \
  -d '{"vector":[0.65607154,-0.19961676,-0.16825116,-0.42497998,0.4791712,-0.72519153,-0.1379839,-0.43635955,-0.62230444,-0.70870435,-0.2038601,0.18749204,-0.3769725,0.49568903,-0.15279864,-0.5080553,0.8672855,0.44341075,0.40323567,-0.35528213,-0.02117391,0.34287047,1.0052717,-0.8871826,0.9876887,-0.98406076,0.55408764,0.19652727,1.0323606,-0.7782814,0.29508883,0.123],"k":5}'
{"results":[{"id":0,"label":"doc-0","group":13,"score":0.0,"distance":0.002506435},{"id":1963,"label":"doc-1963","group":13,"score":0.0,"distance":0.00997746},...],"visited":150,"ms":1.343175,"k":5,"ef":64,"metric":"cosine","quantized":false}

$ curl -s -X POST http://127.0.0.1:8112/api/search -H 'content-type: application/json' \
  -d '{"vector":[0,...,0],"k":3,"metric":"l2","group":3,"ef":64}'
{"results":[{"id":1675,"label":"doc-1675","group":3,"score":0.0,"distance":13.579521},...],"visited":1999,"ms":1.050957,"k":3,"ef":64,"metric":"l2","quantized":false}

$ curl -s -w " [%{http_code}]\n" http://127.0.0.1:8112/api/vectors/999999
{"code":"not_found","message":"vector 999999 not found"} [404]

$ curl -s -w " [%{http_code}]\n" -X POST http://127.0.0.1:8112/api/search -H 'content-type: application/json' -d '{broken'
{"code":"invalid_json","message":"body must be {\"vector\":[...],\"k\":10,\"metric\":\"cosine\",\"group\":null,\"ef\":64}"} [400]

$ curl -s -w " [%{http_code}]\n" -X POST http://127.0.0.1:8112/api/search -H 'content-type: application/json' -d '{"vector":[1,2,3],"k":3}'
{"code":"dimension_mismatch","message":"vector must have exactly 32 values"} [400]

$ curl -s -w " [%{http_code}]\n" -X POST http://127.0.0.1:8112/api/vectors -H 'content-type: application/json' \
  -d '{"vectors":[{"label":"test-1","group":9,"values":[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}]}'
{"inserted":1,"ids":[2000]} [201]

$ curl -s -o /dev/null -w "%{http_code}\n" -X DELETE http://127.0.0.1:8112/api/vectors/2000
204

$ curl -s -w " [%{http_code}]\n" -X DELETE http://127.0.0.1:8112/api/vectors/2000
{"code":"not_found","message":"vector 2000 not found"} [404]

$ ./app info --data data/vectors.bin
{"path":"data/vectors.bin","vectors":2001,"live":2000,"deleted":1,"dims":32,"metric":"cosine","m":16,"m0":32,"ef_construction":200,"ef_search":64,"max_level":8,"entry":73,"upper_nodes":737,"memory_bytes":784383}
```

## Web UI

`GET /` serves `web_ui.blood` (plain HTML/CSS/JS, no CDN, no build step):

- stats cards: vectors (live, tombstones), dims, M/M0, efSearch, max level, memory;
- search panel: comma-separated vector textarea, **Pick random stored id**, k slider (1–50),
  ef slider (16–256), metric toggle, group filter, int8 rerank checkbox;
- results table: rank, label, group, distance with bar, id, delete button;
- insert panel (label, group, vector) and canvas click-to-pick a stored vector;
- `<canvas>` 2D PCA scatter: sampled vectors coloured by group, gold query crosshair, red
  highlighted top-k, per-group legend.

Verified in a headless Chromium session: pick random → search returned 10 results in
0.18–0.89 ms with 150–163 distance evals, the canvas showed ~15 group clusters with the query
marker and top-k results highlighted.

## Architecture

```
                    ┌──────────────────────────────────────────┐
  CLI (main.blood)  │ bench   info   serve [--port] [--data]   │
                    └───────────────┬──────────────────────────┘
                                    │
              ┌─────────────────────▼─────────────────────┐
              │           Index (engine.blood)            │
              │ vectors[count*dims] │ metadata SoA │ tombstones
              │ quant int8 + scales │ inv_norms    │ visited stamps
              └───────┬───────────────┬─────────────┬─────┘
                      │               │             │
        hnsw.blood ───┘   persist.blood (BVEC)   project.blood (PCA-2)
        levels, greedy,   to_bytes / from_bytes   power-iteration axes
        search_layer,     save_index / load_index
        heuristic insert
                      │
        server.blood (http.App, Shared<Mutex<Index>>)
           GET /  GET /api/health  GET /api/stats  GET /api/sample
           POST /api/vectors  POST /api/search
           GET /api/vectors/{id}  DELETE /api/vectors/{id}
                      │
        web_ui.blood (inline dark HTML/JS, canvas scatter)
```

Deep design (data layout, heuristics, persistence byte layout, trade-offs):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Measured on this host

Dataset: clustered synthetic vectors (64 clusters, seed 7777), n=20,000, dims=64,
nq=100, k=10, ef=64, cosine; dataset checksum `9480589133954909083` identical in all three
implementations. Host: AMD EPYC (IBPB), 8 vCPU, 23.5 GB RAM, Linux 6.8.0-163-generic;
Blood 0.0.28 (`#de7e0ab5`), Python 3.14.9, numpy 2.6.0. Median of 3 runs
(`bench/results.json`):

| implementation | build (s) | query QPS | p50 (ms) | p95 (ms) | recall@10 | memory |
|---|---:|---:|---:|---:|---:|---:|
| Blood HNSW (native) | 20.98 | 3791 | 0.205 | 0.362 | 1.000 | 10.5 MB (engine) |
| Python HNSW (stdlib) | 1084.93 | 90 | 10.275 | 17.529 | 1.000 | 136.7 MB (RSS) |
| numpy brute force (exact) | 0.01 | 1323 | 0.256 | 3.771 | 1.000 | 90.5 MB (RSS) |

Blood int8 quantized mode on the same queries: recall@10 1.000, 100 queries in 36.0 ms.
Blood's own exact scalar brute force inside the binary: 189.9 ms for 100 queries (526 QPS).

Crossing point at dims=64, same generator and parameters (median of 3 runs; files
`bench/results_tiny.json` and `bench/results_small.json`):

| n | Blood HNSW QPS (build) | Python HNSW QPS (build) | numpy brute QPS (build) |
|---:|---:|---:|---:|
| 500 | 20017 (0.22 s) | 539 (7.37 s) | 24648 (0.00 s) |
| 2,000 | 13579 (1.35 s) | 184 (60.15 s) | 12757 (0.00 s) |
| 20,000 | 3791 (20.98 s) | 90 (1084.93 s) | 1323 (0.01 s) |


**Methodology.** `bench/bench.py` runs `./app bench 20000 64` three times sequentially,
`bench/baseline.py hnsw` in three independent processes (started concurrently, one core
each on the 8-core host) and `baseline.py brute` three times, checks the dataset checksums
agree, prints the table and writes `bench/results.json`. `baseline.py`'s generator is a
bit-for-bit port of `dataset.blood` (xorshift64 stream, f32 arithmetic) and the pure-Python
HNSW uses the same M/M0/efConstruction, level function, diversity selection, backlink
re-selection, heaps, descent and rerank as `hnsw.blood`. `nq=100` measured queries; p50/p95
are per-query nanosecond latencies converted to ms.

**Where Blood wins.** Query throughput at 20k: 3791 QPS vs 1323 for numpy brute force and
90 for pure-Python HNSW (42x Python, 2.9x numpy). Tail latency: p95 0.36 ms vs 3.77 ms
(numpy) and 17.5 ms (Python). Build: 21 s vs 1085 s for the Python port (52x). Memory: 10.5 MB
engine bytes vs 136.7 MB peak RSS for Python HNSW. Plus metadata filter, int8 mode and
tombstone delete, which brute force does not have.

**Where Blood loses.**
- *Small n*: at n=500 numpy brute force beats Blood HNSW on QPS (24648 vs 20017) and p50
  (0.034 vs 0.045 ms), with no build time; at n=2000 they are tied (12757 vs 13579 QPS).
  A linear sweep is the right tool below a few thousand 64-d vectors.
- *Build time*: numpy "build" is a 0.01 s matrix load, so brute force starts answering queries
  ~2000x sooner than Blood can build the graph; the graph's 21 s build only pays off in query
  throughput above ~2k vectors.
- *p50 at 20k*: numpy brute force p50 (0.256 ms) is only 1.25x slower than Blood (0.205 ms);
  the QPS gap is larger because numpy and Blood runs both varied on this shared host (numpy
  medians were 1323/3521/386 QPS across runs, Blood 3265/5243/3791).
- *Exact scalar brute force*: Blood's own brute force (526 QPS) is 2.5x slower than numpy's
  vectorised one (1323 QPS).
- *Recall*: all three hit recall@10 = 1.000 here because the clustered generator (noise 0.125)
  is easy; this benchmark measures latency and not hard-data recall. The test suite asserts
  recall@10 >= 0.90 (5k x 32d clustered) and >= 0.85 with int8, not higher.

## Tests

`blood test` runs the full suite on the native engine (`blood test --engine vm` also works
for the pure tests but the 5k HNSW insert exceeds the VM step budget; the native suite is the
reference).

```sh
blood test
ok listed=0 picked=21 executed=6 passed=21 failed=0 skipped=0 refused=0 cached=15
```

`blood lint` reports 22 advisory warnings (exit code 1: unwired public helpers, silent
catch-all fallbacks, copy advice); no errors. `blood check` prints `ok: check` and
`blood build blood_vector.main -o app` prints `ok: built blood_vector.main -> app`.

Covered in `engine_tests.blood`:

- distance known values; identical cosine = 1 / L2 = 0; stored-node distances agree;
- HNSW invariants: entry point, max level = max node level, degree <= M/M0, no self links, no
  duplicate neighbours, every node reachable from the entry point at layer 0;
- recall@10 >= 0.90 on 5k x 32d clustered data (16 clusters, 40 queries): measured 1.000 f32
  and 0.9975 with int8 (test asserts >= 0.85); L2 recall >= 0.90;
- delete removes a node from ANN and exact results; double delete is false;
- group filter returns only the requested group (and 0 for an absent group);
- persistence round trip preserves ids and distances exactly; malformed/truncated buffer fails;
- 2D projection deterministic, non-degenerate.

Covered in `server_tests.blood` (all via `http.call`, `provide { App(...) }`): `/` HTML;
health/stats JSON; insert → get → search → delete → 404; group filter; `/api/sample` with and
without `q`; 400 on broken JSON, empty batch, wrong dims, bad metric, k=0, bad id; 404 on
unknown id, double delete and unknown route.

## Roadmap

1. Compaction / re-insert for tombstones, vector update + batch delete endpoints.
2. Optional per-group adjacency or sub-indexes; filtered search benchmark.
3. Append-only WAL + periodic snapshot instead of a full rewrite per mutation; load only
   changed sections.
4. SIMD distance kernels (`std.simd`) and `f16`/binary quantization options; recall/latency
   curves for efSearch and quantization.
5. Expose M / M0 / efConstruction per index and per request; multi-index registry.
6. hnswlib comparison on a host where it installs; uniform (non-clustered) dataset recall
   curve where HNSW recall is non-trivial.

## Blood fleet

Part of the [BloodWorks](https://github.com/tarunag10/BloodWorks) Blood fleet — hub README, [catalog](https://github.com/tarunag10/BloodWorks/blob/main/catalog.json) and the generated [verification ledger](https://github.com/tarunag10/BloodWorks/blob/main/docs/FLEET_VERIFICATION.md).

<details>
<summary>All 30 Blood repositories</summary>

- [BloodWorks](https://github.com/tarunag10/BloodWorks) — hub: catalog, ledger, shared packages
- [Blood-AI-Switchboard](https://github.com/tarunag10/Blood-AI-Switchboard)
- [BloodAPI](https://github.com/tarunag10/BloodAPI)
- [BloodAgentOS](https://github.com/tarunag10/BloodAgentOS)
- [BloodBenchmark](https://github.com/tarunag10/BloodBenchmark)
- [BloodBrowser](https://github.com/tarunag10/BloodBrowser)
- [BloodBuild](https://github.com/tarunag10/BloodBuild)
- [BloodCache](https://github.com/tarunag10/BloodCache)
- [BloodCode](https://github.com/tarunag10/BloodCode)
- [BloodContextForge](https://github.com/tarunag10/BloodContextForge)
- [BloodContract](https://github.com/tarunag10/BloodContract)
- [BloodDB](https://github.com/tarunag10/BloodDB)
- [BloodDeploy](https://github.com/tarunag10/BloodDeploy)
- [BloodDocument](https://github.com/tarunag10/BloodDocument)
- [BloodDrive](https://github.com/tarunag10/BloodDrive)
- [BloodEvidence](https://github.com/tarunag10/BloodEvidence)
- [BloodFlow](https://github.com/tarunag10/BloodFlow)
- [BloodGit](https://github.com/tarunag10/BloodGit)
- [BloodInference](https://github.com/tarunag10/BloodInference)
- [BloodLegalLint](https://github.com/tarunag10/BloodLegalLint)
- [BloodObserve](https://github.com/tarunag10/BloodObserve)
- [BloodQueue](https://github.com/tarunag10/BloodQueue)
- [BloodReason](https://github.com/tarunag10/BloodReason)
- [BloodRegulatory](https://github.com/tarunag10/BloodRegulatory)
- [BloodResearch](https://github.com/tarunag10/BloodResearch)
- [BloodStudio](https://github.com/tarunag10/BloodStudio)
- [BloodTerminal](https://github.com/tarunag10/BloodTerminal)
- [BloodTest](https://github.com/tarunag10/BloodTest)
- [BloodTransaction](https://github.com/tarunag10/BloodTransaction)
- [BloodVector](https://github.com/tarunag10/BloodVector)

</details>

## License

MIT, see [LICENSE](LICENSE) (the repo had no LICENSE file in its history; one was added
for this rebuild).


## Landing page and Vercel deployment

`site/index.html` is a self-contained static landing page for this project (inline CSS/JS, one
`screenshot.png`, no external fonts or CDNs). `vercel.json` at the repo root points at it.

**Vercel dashboard:** import this repository → Framework Preset **Other** → Root Directory `./` →
Build Command *(leave empty)* → Output Directory `site` → Deploy. The page is served at `/`.

**Vercel CLI:**

```sh
npm i -g vercel
vercel login
vercel --prod
```

**From CI or another agent with a token** (never commit the token):

```sh
VERCEL_TOKEN="$VERCEL_TOKEN" npx vercel --prod --yes
```
