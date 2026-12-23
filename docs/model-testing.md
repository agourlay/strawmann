# Strawmann model testing

Run the local CI check from the repository root. It builds the debug server and Rust client, replays the [regression corpus](../conformance/model-corpus/), runs the thirteen scenarios below and exercises seven seeds. Each seed runs a 14-step two-client simulation, a separate 150-operation history and a history of 32 [races](#races).

```sh
scripts/check.py --only '^model-test$'
```

To isolate a failure, run a scenario by name, substitute `all` for the whole suite, or pass a saved trace to `--replay`. These modes bypass the default campaign.

```sh
cd conformance
target/debug/conformance model --binary ../zig-out/model/bin/strawmann --scenario sparse-idf
target/debug/conformance model --binary ../zig-out/model/bin/strawmann --replay model-corpus/sparse-page.json
```

## Directed scenarios

Each [scenario](../conformance/src/model/scenarios/) has a fixed workload and checks its own expectations on each engine. Agreement between engines alone cannot make a test pass.

| Name | What the check can catch |
| --- | --- |
| `rebuild` | Replacing the last keyword or deleting and replacing a sparse vector leaves stale hits. Repeat facet, membership and sparse page reads on both the original and a fresh collection built from live rows. |
| `sparse-idf` | Raw or IDF scores drift as one-, two- and five-term documents change. Recompute frequencies using only live sparse vectors. Include exact cancellation, a dense-only point and the disappearance and return of term 1024. |
| `mixed-batch` | A bad vector in any of three positions leaks a partial write. A missing query ID loses its error code or ID, shifts slots or changes a successful neighbor's results. |
| `payload-arrays` | Missing fields, nulls and empty arrays are conflated. Duplicates inflate facet counts. Nested conditions match across different objects. Check membership again after replacement. |
| `capacity` | A fifth ID changes existing rows despite exhaustion. Deleting a point releases its reserved slot to an unrelated ID or prevents reuse by its original ID. |
| `numeric` | Stored normalization, zero vectors, ties or distance ordering are wrong at dimensions 1, 7 and 8. Also check MaxSim with unequal document lengths. |
| `examples` | A changed example is ignored or returned as a hit. Compute average-vector recommendations and discovery context ranks plus target scores independently from the example vectors. |
| `group-prefetch` | A candidate bypasses the inner filter or either ranking cutoff. Check the final ranking, group order and refill after a point changes teams. |
| `fusion` | Dense and sparse top-three results combine incorrectly. Compute reciprocal rank fusion, weighted RRF and distribution-based score fusion from the live documents. Reverse branch order with the weights and shrink the sparse branch to one point and then none. |
| `lookup` | Overlapping IDs cause local exclusion or fallback across collections. Replace and remove the source vector and check the destination separately. |
| `text-geo` | Token membership, bounding-box membership or their intersection drifts after text and location updates. Compare exact counts with paged IDs. |
| `strict` | The reported configuration and enforced limits disagree. Raise query and upsert limits from two to three and verify refusal, unchanged rows and subsequent success. |
| `concurrency` | Two writers lose updates, expose torn vectors or violate completion order. Run both orders and a race for shared and disjoint IDs. |

The ordered concurrency cases wait for each write and take a snapshot between them. The race starts two writes and a read through separate clients. Its intermediate and final snapshots must fit a single legal serialization. Repeating the scenario reproduces the schedule and inputs. The operating system controls which racing request finishes first.

## Deterministic server simulation

The local model gate also runs 32 schedules through a [single-threaded Zig simulator](../src/sim/main.zig). It first generates seed zero in two fresh processes, requires byte-identical histories including state fingerprints and replays one of them. The gate also sweeps allocation failures and explores six alternative schedules for one fixed workload and fault seed. A divergence preserves both schedules for comparison. Each history has a fresh in-memory engine. The simulator uses no ports or database directories. The Rust runner sends synthetic protobuf requests over pipes and checks the responses against its own row and scoring models.

Run these commands from the repository root to reproduce the CI campaign or keep a schedule for later. Choose an unused filename for `--save-dss`.

```sh
zig build simulator --prefix zig-out/model
cargo build --locked --manifest-path conformance/Cargo.toml
runner=conformance/target/debug/conformance
sim=zig-out/model/bin/strawmann-sim
"$runner" model --dss "$sim" --seed 0 --seeds 32 --dss-coverage
"$runner" model --dss "$sim" --seed 0 --allocation-sweep
"$runner" model --dss "$sim" --workload-seed 9 --fault-seed 27 --schedule-seed 4 --seeds 1 --explore 6
"$runner" model --dss "$sim" --seed 7 --save-dss conformance/target/server-7.json
"$runner" model --dss "$sim" --replay conformance/target/server-7.json
```

### Seeds and replay

`--seed` and `--schedule-seed` select the first schedule. Each successive history increments that seed. By default the runner derives separate workload and fault seeds from it. Supply both explicitly to vary only the schedule. The [campaign generator](../conformance/src/model/dss/campaign.rs) materializes operations, resets, window sizes and fragmentation seeds before the simulation starts. Send and receive fragmentation use separate streams of random numbers. The workload seed also initializes the workers' sampling streams.

Versions 2 and 3 record the inputs, the exact schedule, a fingerprint before each event and a final fingerprint. [State checks](../src/sim/checks.zig) cover virtual time, queue occupancy, worker state, stream ownership, flow control, active collection users, row IDs, versions, vector and payload bytes, rate credit and graph state. After each event they also recount the published graph: the tombstones it links, the points a vacuum left out, that nothing links to those, and that each scalar code is the one its stored row encodes to. Version 3 includes additional collections, sparse generations, named vectors and payload index counts. Protobuf map entries are sorted for stable wire bytes. List and batch order is preserved. Replay compares the recorded prefix even when a later event becomes disabled and reports the first divergent round and event boundary. These fingerprints diagnose same-build replay. They can change with the implementation, so keep the binary checksums. Version 1 histories without fingerprints retain their original fixed fragment sizes.

### Stateful operations and coverage

The [server workload](../conformance/src/model/dss/features/generate.rs) uses the [live generator](../conformance/src/model/generate.rs), the same row model and shared protobuf builders. A directed prefix sets up a hybrid collection and a separate IDF corpus alongside the dense collection. For the variable part, the runner draws six candidate operations at each step and selects the least exercised family in the current history. It records the chosen operations, page cursors and competing reads so replay is independent of future generator changes.

| Checks | What the reference model verifies |
| --- | --- |
| Writes and indexes | Insert-only, update-only and conditional writes, filtered payload changes and deletes, rejected writes, batch preflight, dependent operations and the schema after index and vector-name changes. |
| Reads | Point and vector selection, exact counts, facet buckets, inclusive scroll cursors, ordered results and sparse score windows. Concurrent reads can observe the state before or after a mutation according to the handler order. Follow-up snapshots check the committed rows. |
| Sparse and hybrid queries | Compute IDF from current sparse holders and term frequencies. Score prefetch eligibility before reranking and grouping. Recompute RRF, weighted RRF and DBSF from both branches. |
| Examples and lookups | Score recommendations and discovery from the examples. Resolve a vector from another collection with overlapping IDs and check the missing-vector outcome after removal. |
| Query batches | Check per-query errors for missing points and missing vectors. For a successful fan-out, track each queued sub-request, the final completion, slot order, scores and elapsed time. |

The coverage report counts schedules, API requests and events across the base runs and explored alternatives. Subjobs are counted separately from API requests. `--dss-coverage` requires the directed feature families, both observation orders, both index builders, batch subjobs, three overlapping handlers and the transport and timing cases below.

### Rotating feature scenarios

Each workload runs one [additional scenario](../conformance/src/model/dss/features/cases.rs) on disposable collections through the same scheduler, in-memory transport and gRPC handlers. The workload seed modulo 18 selects the scenario. Adding 18 switches the input variant where available. To run just one history with the sparse scenario, use `"$runner" model --dss "$sim" --workload-seed 13 --schedule-seed 93 --seeds 1`. Leave the workload seed unset for the 32-seed coverage gate so it rotates through all scenarios.

| Workload seed modulo 18 | Checks |
| --- | --- |
| 0 | Rebuild a second collection from live rows after replacement, deletion and reinsertion. Check both against the same expected index counts, facets, filtered IDs and dense and sparse rankings. |
| 1, 2, 3 | Cosine, Euclidean and Manhattan ordering at dimensions seven and eight. Verify stored components, zero queries, normalization, ties and overwrites. |
| 4 | MaxSim across different document lengths and after shortening a document. |
| 5 | HealthCheck, CollectionExists and List around a vectorless collection's lifetime. Verify payload-only writes, indexed reads and invalid vector queries. |
| 6 | Fill 64 slots. Check every stored vector after rejected batches before and after deletion, then restore the deleted ID. |
| 7 | Change strict limits on queries, query batches, upserts, unindexed reads and writes, vector storage and payload storage. Check refused writes and recovery. |
| 8 | Null, missing, empty, mixed and repeated array elements, facet multiplicity and nested conditions on indexed objects before and after replacement. |
| 9 | Bounding box, radius and polygon membership before indexing, after indexing and after moves and deletion. |
| 10 | Word, prefix, whitespace and code tokenizers, token lengths, stopwords, substrings and BM25 scoring over the full collection and a dense prefetch. |
| 11 | Slice partitions, invalid slice bounds, value counts, nested Boolean conditions and open and closed range bounds. |
| 12 | Float16 rounding, byte truncation and saturation, scalar quantization on overwrite, and binary graph scores with and without rescoring or bypassing the codes. |
| 13 | Variable sparse lengths, high dimensions, cancellation, sparse MMR and IDF with a separate statistics filter. Repeat with a query vector from a different collection. |
| 14 | Dense MMR, context-only discovery, best-score and sum-score recommendations, formula rescoring and filtered sampling without replacement. |
| 15 | Metadata merge, primary dense name removal and recreation at a different dimension, and sparse name removal and reuse. |
| 16 | A graph taken through vacuums, an extension, a drained tail holding a deleted point, vacuumed points that return, and a full reservation where they return in place. Every search is wide enough to reach every row, so one that is missing is unreachable. |
| 17 | Scalar codes over uint8 storage, whose rows are not what the client sent, after a build and after overwrites. |

Histories record the versioned `case_v1` scenario, variant and step. Reduction can shorten a scenario to a prefix. It cannot remove a prerequisite and keep later fixed expectations. Use the same binaries for exact replay. The 18 scenario counters record completed scenarios, including expected refusals. Setup calls and truncated prefixes cannot satisfy the gate. The original operation counters still count individual checks. Sampling checks eligibility, uniqueness and cardinality. It makes no statistical assertion about uniformity.

### Network, queue and time checks

A round submits one to three calls. The [scheduler](../src/net/schedule.zig) advances virtual time by one millisecond per event. For a query with a one-second timeout, the scheduler can also advance time while the query waits for execution. The jump is recorded in milliseconds. Other work can still run before the query starts. The Rust model independently computes the elapsed time from the last input fragment to handler execution, checks the protobuf `time` for the dense workload and query batches and expects `DEADLINE_EXCEEDED` at or beyond one second. CI requires queries at 999, 1,000 and 1,001 ms.

The scheduler can split a request, dequeue it on a logical worker, run a handler, publish a result, drain a completion, or flush part of a response. The peer can reset a stream, disconnect with a request in flight or withhold the HTTP/2 stream window until a WINDOW_UPDATE. The runner checks stream ownership after each event and checks for missing or duplicate responses. For a reset or disconnect, the simulator copies the handler result before freeing the stream. The model checks that the write completed even when the caller receives no complete reply. A window update counts only after DATA has stalled at zero credit.

The campaign requires cancellations before completion and during partial delivery. With both a stall and a fault, the peer grants three bytes before a reset or seven before a disconnect. The first stops inside the five-byte gRPC prefix and the second inside the message. The simulator checks the exact fragment and stream cleanup. The next round reuses both connection slots and checks the committed state by scroll and query.

Four rounds multiplex two RPCs on HTTP/2 streams 1 and 3. They share one preface, SETTINGS exchange, HPACK decoder, output buffer and connection window. The simulator starts those rounds with one or two bytes of connection credit left to model earlier traffic. Each stream gets three bytes of credit. Whichever goes first exhausts the connection window. A connection-level WINDOW_UPDATE lets both reach three bytes, then the scheduler can resume each stream independently or reset one while its sibling survives.

The [flow-control audit](../conformance/src/model/dss/audit/flow.rs) charges each DATA frame to its stream and the connection on the flush that delivers its final byte. It checks the byte totals against the gRPC prefix and reply length. CI requires each stream to win credit and finish first in successful pairs. It also requires a surviving RPC to finish both before and after a sibling reset across the campaign. Later reads check the effects of writes whose replies were interrupted. Saved histories without a `shared` field still use separate connections.

Six more rounds keep two connections open. Each sends one preface and reuses stream slots with increasing odd IDs. The simulator checks that resets leave the connection reusable. Two queue tests temporarily bound one production queue to a single item. A full submission queue rejects the second write. A full completion queue delays publication until the owner drains its first response. Subsequent reads check for lost or unintended writes.

Strict mode sets a shared write budget of one operation per minute. Two writers contend for the first token. The campaign advances the virtual clock by ten seconds and then by a minute, checks refusal and refill, and disables the limit. The Rust token model uses the recorded event times.

### Interleavings, recovery and exploration

The engine schedules HNSW builds and tail drains through the same triggers as the live server. Version 3 uses two logical builders. Each can claim a pending node from the same cursor. The scheduler chooses which builder completes its insertion and entry-point promotion next. Older histories keep the serial builder. Foreground work can run immediately before graph publication and on either side of tail linking. The coverage check requires actual handler execution at all three points, reversed worker execution order, stream reset, disconnect and window recovery. The [Rust audit](../conformance/src/model/dss/audit.rs) reconstructs both FIFO queues, checks worker ownership through publication and verifies cancellation and window update timing. The workload is deliberately small enough to use a large search breadth relative to the graph and check top hits against an exhaustive scan.

A failing allocator rejects the preparation of a multi-row upsert and, in a separate round, the first allocation of a real background graph build. The model checks that the failed write leaves no partial rows, retries it, observes failed index health and requires the next build to recover. Every round must return to idle workers, empty queues, released streams, balanced handles and no active searches or background jobs. Persistent sockets remain open only between designated rounds. The simulator checks engine allocation and free totals at process teardown.

The `--allocation-sweep` command starts a fresh simulator for every allocation position in a multi-row hybrid upsert, filtered payload merge, keyword index build and parallel graph build. It fails allocations from that position for the duration of the selected operation. Each case stops at the first uninjected run and fails if it exceeds the bound of 256 injected positions. Checks cover rejected mutations, follow-up reads, index metadata, retries and graph recovery. This sweep targets engine allocations through the failing allocator. It excludes resizes and the transport arenas.

Selected foreground rounds suspend a handler after it acquires a collection and again after it completes a write or encodes a read. Another logical worker can finish while that handler retains a collection reference. Three-way rounds race two writes to the same or different IDs with a scroll. Cases include dropping a collection during a read or a write, recreating it under the same name and checking the new generation. The [bounded checker](../conformance/src/model/dss/linear.rs) enumerates up to six serial orders and rejects those that violate real-time precedence. For overlapping reads and writes, the checker also verifies which operation ran first using the acquisition, commit and encoding checkpoints. Follow-up reads check the resulting rows and scores before the collection is dropped. The scheduler never suspends a foreground handler inside a locked mutation.

`--explore N` runs up to 64 additional schedules per seed. The [explorer](../conformance/src/model/dss/explore.rs) records up to 64 alternative enabled choices per round, skips competing byte copies, and alternates systematic deviations with descendants of schedules that discover new adjacent event transitions. It checks each requested prefix. Event coverage is a search heuristic. The independent oracles still decide correctness.

The [nightly workflow](../.github/workflows/model-dst.yml) runs the allocation sweep, a rotating 256-seed block and another 32 schedules with fixed input and fault seeds, each with eight additional trials. A manual run can select the starting seed. It uses no external database and preserves failure artifacts for seven days.

A history is bounded to 256 rounds and 4,096 events per round. Replay rejects disabled, missing or surplus steps. For a model mismatch or a reported simulator invariant failure, the runner saves the failing prefix, manifest and diagnostic under `conformance/target/model-failures/` when run from `conformance/`. The [reducer](../conformance/src/model/dss/reduce.rs) removes earlier rounds, calls, individual upsert rows, fragmentation, faults and scheduling choices under the same 64-trial cap as the live model. It confirms the final history in a fresh process with exact replay. Use the same `--dss` and `--replay` command for `original.json` or `reduced.json`.

Each simulator process has a ten-second wall-clock deadline, including pipe I/O. If a crash, timeout or malformed report prevents the runner from recording a complete history, it saves the exact simulator input as `plan.json` with diagnostics and a manifest. Run `"$sim" < plan.json` to repeat that input. Generated rounds select events from their seed, so use the same simulator build. Only histories with recorded steps support strict replay.

The adaptive generator uses three-dimensional dense dot products and sparse vectors. The rotating scenarios run one foreground call per round. Other rounds support up to three concurrent calls. A graph insertion runs to completion on its logical builder. The batch dispatcher runs slot zero before the simulator schedules queued subjobs. Exact-scan gathering stays disabled. Kernel scheduling, arbitrary lock interleavings, persistence and hardware memory ordering remain outside this model. Keep the live concurrency and differential tests alongside it.

## Deterministic client simulation

To inspect a schedule offline, run these commands from the repository root. The first command prints a complete JSON history without starting a server. The second runs that exact history locally. The third generates the same schedule and checks both engines using the pinned Qdrant build.

```sh
conformance/target/debug/conformance model --simulate 42 --print-trace > conformance/target/schedule.json
conformance/target/debug/conformance model --binary zig-out/model/bin/strawmann --replay conformance/target/schedule.json
python3 scripts/model_differential.py --qdrant-binary ../qdrant/target/release/qdrant --simulate 42
```

The [scheduler](../conformance/src/model/simulation.rs) gives each writer four requests against the same two IDs. Each writer loses one request and one reply. Independent random streams choose fault placement and timing. Virtual ticks order attempts without sleeps. Equal ticks across writers run in recorded array order. A timeout blocks only the affected writer.

| Recorded delivery | What the harness does |
| --- | --- |
| `deliver` | Send the mutation and verify completion. |
| `drop_request` | Skip the RPC. The collection must be unchanged. |
| `lose_reply` | Send and verify the RPC, then discard the caller's connection. The mutation must already be visible. |
| `retry` | Resend the same request over a new connection. Evaluate its conditions against the current rows, including intervening writes. |

A separate observer scrolls the collection after every attempt. A final rebuild checks filtered reads and vector scores. The [retry regression](../conformance/model-corpus/retry-delete.json) shows how a repeated filtered delete can remove a newly inserted row. The summary counts dropped requests, lost replies and retries separately.

Replay uses the recorded events directly. Replay and reduction require increasing per-client request numbers, a nondecreasing clock and an exact match between each retry and its earlier timed-out request. A failing prefix may end with a retry still pending.

The harness simulates delivery at RPC boundaries. It waits for real server completion and reports unexpected errors even on a lost reply. Network packets, server clocks and worker scheduling remain outside its control. Use `--scenario concurrency` to exercise real overlap.

The [server timeout test](../src/net/server.zig) passes explicit nanosecond timestamps into the connection expiry check. It tests SETTINGS arriving at the preface deadline, a second open stream, a clock sample taken before completion, and the final byte of a partial flush. Run it with `zig build test -Dtest-filter='virtual time across'`.

## Generated histories and replay

The [generator](../conformance/src/model/generate.rs) records a rebuild at operation 65 and every 128 operations thereafter. A fresh collection receives the current vector configuration, live rows and active keyword and integer indexes. Both copies must satisfy the same recorded reads. The reference comes from the row model, so a bug shared by both copies still fails. The coverage summary counts these reads in `rebuild_probes`.

Longer histories repeat schema changes and probe the resulting state. To exercise each profile through six rebuilds from the `conformance` directory, run

```sh
target/debug/conformance model --binary ../zig-out/model/bin/strawmann --seed 56 --seeds 7 --steps 800
```

Each generated history also picks a storage for the main vector, stepping through them as the seed increments, so 70 consecutive seeds pair every layout and metric with every storage: `float32`, `float16`, `uint8`, scalar, binary and TurboQuant quantization. The default seven seeds exercise all but TurboQuant, which takes every tenth seed. The trace records it as `storage` (absent for `float32`). Collection info must report it where it was set: the main vector's `VectorParams` carries the datatype and the quantization config, and a runtime change to `float32` removes the config. The model keeps what the datatype holds: `uint8` saturates negative components to 0 as Rust's `as u8` does, and `float16` rounds the cosine unit vector, so cosine scores are the float16 products summed in float32. A by-id query is the stored float16 row, whose squared length misses 1 by more than Qdrant's 1e-6, so both engines normalise it again and round it once more ([`float16-by-id-cosine.json`](../conformance/model-corpus/float16-by-id-cosine.json)). Exact search reads original vectors in both engines, so quantized profiles also run an approximate search every 16 steps (`exact: false`, rescoring on). Its recall is not checked, but the page must be full unless a threshold cuts it, and every hit must be eligible, carry the model's score, appear once and come in order. Float32 and quantized histories on the dense and hybrid layouts also change quantization at runtime, at steps 24 and 88 of every 128, rotating float32, scalar, binary, TurboQuant (which Strawmann does not have under the Manhattan distance): an UpdateCollection with a per-vector quantization diff (`Disabled` to remove it). It does not wait for green, so reads overlap re-quantization, and approximate searches follow the current quantization. `uint8` skips cosine (a clamped vector can be zero), the vectorless layout has no main vector, and Strawmann does not quantize multivectors, so those combinations fall back to `float32`.

| Generated check | What the model predicts | Regression |
| --- | --- | --- |
| Ordered reads | Query and Scroll agree with the ranked rows. Scroll resumes inclusively at the last value with prior IDs excluded. Equal ranks can arrive in either order. Dropping the range index must disable ordering. | [Ties across pages](../conformance/model-corpus/ordered-batch.json) |
| Typed fields | A row carries up to two of eight typed payload fields: numbers, keywords, texts, datetimes, places, UUIDs, booleans and a list of objects. Values include integers past 2^53, integral floats, nulls, empty and nested lists, long strings and values of another type. A quarter of all conditions, and one read in sixteen, test such a field: any `match` kind, ranges, datetime ranges, circles, boxes, value counts, emptiness and nulls. A field's index comes and goes every 16 operations. | [An `except` under three indexes](../conformance/model-corpus/except-indexed.json) |
| BM25 | A text query returns every row whose text holds one of its words, once each, best score first. The scores are not checked, because they depend on all the texts of the collection. Asked every 32 steps while the text field has an index with BM25 statistics (`ranked`); it also gets plain ones (`text`). | Unit test in [tests.rs](../conformance/src/model/tests.rs) |
| Dependent writes | One batch upserts a row, sets its rank, marks rows selected by rank, then removes the rank from marked rows. The model evaluates each filter on the result of earlier operations. | [Overlapping filters](../conformance/model-corpus/ordered-batch.json) |
| Reranking | The first stage chooses candidates before the second vector scores them. A candidate missing the second vector consumes a first-stage place. Generation extends the cutoff to include tied scores. Reduction rejects changes that split a tie there. | [Sparse to dense](../conformance/model-corpus/rerank.json) |
| Query errors | The default policy rejects the whole batch. Per-query mode preserves all successful slots. A missing point reports its ID. A missing named vector on a live point produces a distinct error without an ID. | [Delete, restore and delete again](../conformance/model-corpus/batch-vector-lifecycle.json) |
| Optimize | Steps 40 and 104 of every 128 send `default_segment_number: 1`, `indexing_threshold: 1`, `deleted_threshold: 0` and `vacuum_min_vector_number: 100`, then wait for Green, reading every row and the count on each 50 ms poll, so the reads overlap the optimizer swapping segments. The settings stay, so later writes keep starting optimizations that overlap the operations after them. Rows are unchanged. Every fourth seed starts with 112 rows (over 1 KB of vectors), so Qdrant holds an immutable indexed segment and later writes leave outdated copies in it. An exact facet follows when the keyword index exists. Strawmann vacuums after any deletion. | [Zero threshold, no deletions](../conformance/model-corpus/optimize-zero-threshold.json) |
| Graphs | Every third seed, on the dense and hybrid layouts, builds an HNSW graph (`graph` in the trace); in the others every search is a scan. It starts with 112 rows, adds 24 at once at steps 28, 60, 92 and 124 of every 128 so that a build extends the graph, and deletes half of them at 44, 76 and 108 so that a vacuum is due. In three of four of them every row has a main vector: Strawmann scans a collection for good once one row went without, and the fourth covers that. Two approximate searches in 16 steps are as wide as the collection, and Strawmann must return the exact answer, filtered, quantized or not. After an Optimize its collection info must report a graph. See [what these searches can see](#graphs). Qdrant accepts no `full_scan_threshold` under 10 KB, which is more than a history holds, so it builds and vacuums graphs there but scans. | Unlinked rows: [float32](../conformance/model-corpus/graph-unlinked-float32.json), [binary](../conformance/model-corpus/graph-unlinked-binary.json) and [near rows under a limit](../conformance/model-corpus/graph-unlinked-near.json). A graph is built by several threads, so a failure may not repeat |
| Fewer kinds | On seeds 0 and 3 modulo 4, each kind of random operation is off half the time, drawn again every 64 steps and never all at once. With every kind on, one undoes what another built up. Scheduled operations stay. Over 48 such seeds, four mutants were caught 58 times against 42 with every kind on. | None: it changes what is generated |
| Grouped queries | One group per value of the tag or the rank, ordered by its best row. A request that leaves out `limit` and `group_size` gets 10 groups of 3 (`points.proto` says the reverse). Tied groups and tied members may trade places. Sparse searches are left out, since grouping adds a filter and a filter changes which zero scores they keep. | Unit tests in [queries.rs](../conformance/src/model/queries.rs) |
| Formula | The score, plus 3 for a tag, plus the rank or its default, over the rows a prefetch kept. The higher is better, whatever the metric. Generation extends the prefetch to include tied scores, as for reranking. | Unit tests in [scores.rs](../conformance/src/model/scores.rs) |
| Recommendations | All three strategies, with vectors and stored points as examples, whose own rows are left out. Only under the dot product, over vectors kept as sent. | As above |
| Raw requests | Step 15 of every 16. A valid write or read followed by bytes that make it unreadable: a wrong or unknown wire type, a cut field, field 0, an overlong number, a name that is not UTF-8. It must be refused, and no row may change. One in six is instead a formula over a slice, which an engine may answer or report as unsupported. | [raw.rs](../conformance/src/model/raw.rs) checks that each kind of damage alone suffices |
| Races | A history of its own per seed: 32 rounds in which two or three clients each send five writes at once to one to three points. See [below](#races). | Unit tests in [races](../conformance/src/model/races/) |

[fields.rs](../conformance/src/model/fields.rs) states what each typed condition matches, from Qdrant's payload checker and what each of its indexes stores. An index can change an answer, since it holds only the values it can decode: `1.0` equals the integer 1 only under an integer index, and an `except` under a keyword index no longer admits a number, and a text index reads the strings of an array as one document. Beside any index a second one records emptiness and nulls, for all the values a path reaches at once. A condition of two parts (a `match` or a range, or a circle) matches when either does. At the Qdrant pin an index that serves one part answers for both, so a comparison run generates them on unindexed fields only. It also merges no null while a point has no payload: Qdrant then stores the null, where it otherwise removes the key. Its histories therefore differ from those of the same seeds without `--qdrant`. The list of objects can also have a nested index, which keeps its elements apart. Emptiness and nulls are then answered for each element, and a list without elements has neither. A value count is read from the payload. A nested filter asks for one element that meets every condition: Qdrant answers it from nested indexes only if they serve all of it, so a count beside another condition, or an ordinary index on the same path, sends the whole filter to the payload, where `1.0` is not the integer 1. The pin can still draw the candidates from an index there and miss points it lacks, so that a filter and its negation both leave a point out. A comparison run therefore generates no range, `is_empty: true` or `is_null: false` in a nested filter that an index does not serve whole.

The [named vector recreation history](../conformance/model-corpus/aux-recreation.json) combines all three reads in a rebuild after deleting and recreating an auxiliary vector. It checks that old values stay absent even when the name is reused.

The coverage summary counts rows returned by ordered scroll, page boundaries splitting a tie, dependent write batches and expected error slots. `reranked_hits` counts returned hits and `excluded_candidates` counts rows eligible for the second score that did not survive the first stage. These counters cover top-level operations. The default campaign has unit tests that guard against losing these branches.

A trace stores the actual reads. Replay accepts one to eight valid read operations per checkpoint and rejects nested rebuilds or mutations. Shrinking can remove earlier operations while keeping the failing probe and its position fixed. Of a race it also removes single writes, the failing race included. It first runs the failure three times. A failure that repeats only two times in three (a race) gives each candidate up to three trials, one time in three up to six, so a candidate that keeps the cause is rarely dropped by bad luck. Every trial counts toward `--shrink-attempts`. See [the replay and reduction rules](spec.md#stateful-grpc-model-testing).

The CI run saves diagnostics in `conformance/target/model-failures/`. For a directed failure use the scenario and revision in its manifest to rerun the case. Only trace failures have a JSON history and automatic reduction.

## Races

The engine picks the order of requests that overlap, so a race has no single right answer. The runner records when each request was sent and answered and the status it got. It then computes every state that some order can leave: one that keeps each client's own order, never puts a request before one that had already been answered, and gives every request its status. The raced points read back afterwards must match one of these states. The points outside the race must be unchanged, and the indexes, the vectors and the graph must agree with the rows. In every second pair of races each client sends its writes two or three at a time as update batches. A batch is not atomic on either engine: its operations run one after the other, other clients can get in between, and the first one refused stops it without undoing the others. The reply does not say which one that was, so the search tries each.

While the clients write, two more connections keep reading the raced points: whole rows, payloads alone, a scroll filtered on a tag (ordered by rank when that index exists), a filtered count of one point, and exact filtered searches with and without the rows. The same order of the writes must also explain every read. A write answered before a read was sent must be visible. A read of a point sent after another read of it was answered, whoever sent that one, may not go back to an older state. Each point is checked alone: neither engine promises that a read of several points sees them all at one moment. A hit is checked as two reads: its score must be that of a moment when the filter admitted the point, and its row that of the same moment or a later one, because both engines fetch the rows after the search. The key that QueryGroups puts a hit under is read after the search too, so a point overwritten in between can appear with its new key and its old score. Searches limited to the raced points never have to drop a hit to fill the page, so a wrong cut at the limit is not looked for. A refused or wrong read that the ledger could list does not stop the race: it is reported after it, so that the list of [known Qdrant divergences](#qdrant-comparison) can apply.

Two more connections work on the other points. One writes up to 32 of them again, each as it is, which moves the point inside the engine and changes no answer. The other reads meanwhile, leaving out the raced points: rows, exact facets, ordered and BM25 queries, groups, formulas, exact and approximate searches. Against Strawmann, whoever rewrites the points also creates a payload index before the first and drops it halfway, on a typed field that no condition of the race reads. Qdrant can answer from a dropped index until its optimizer is done, so the comparison leaves that out. No client changes these points, so the model has one answer for each read, as outside a race. This is how the tester sees [qdrant#12351](https://github.com/qdrant/qdrant/pull/12351), a point that a read misses while it moves between two segments. A facet on the raced points themselves is not checked: Qdrant lists the values first and counts them after, so it matches no single moment.

Four races in each history kill Qdrant after one to four answered requests (`kill` in the trace). The runner starts it again once every client has noticed. Every answered write must have survived, and so must every write that a reader saw. A request that got no answer may have run or not, and a batch may have stopped after any of its writes, so the search tries each. Strawmann does not persist across restarts, so there the same races run to their end.

Every request of a race is limited to its points, filtered ones by an ID condition. Once checked, the runner overwrites each point with a row stored in the trace (`after`), because the rest of the history was generated without knowing the outcome. In half the races all clients change one point's tag, or change the point if it has a certain tag, and each writes its own rank, so the row tells which request came last.

Some requests send the settings of Optimize, so that segments are rebuilt during the race. Strawmann may answer those with ABORTED, for the caller to retry, while other requests use the collection; the summary counts the accepted ones.

`--races` runs only these histories. The summary line counts the races whose requests overlapped, those whose order changed the result, those in which the reads sent before the clients' last answer ruled out a result that the statuses allow, the accepted settings changes, the indexes created and dropped, the reads of other points by kind, and the races that killed Qdrant. A campaign fails when one of these is zero (the kills only count when the runner started Qdrant itself, a kind of read only when at least eight races had it to do), since its races then checked nothing. A race depends on timing, so a replay can pass, although it reads and rewrites the same points in the same order; it ends with the same summary line. The error text holds every request with its times and status, and the rows that were read. For a read that no order explains, it names the first such read and the earlier reads of that point.

```sh
cargo run --locked -- model --races --seeds 20
```

## Graphs

An approximate search of a graph history is as wide as the collection, so the live tester sees hits that are stale, deleted, duplicated, out of order, wrongly scored or not admitted by the filter, and pages that are too short. After each race one such search asks for every row.

It cannot see whether the graph links every row. A walk that ends with fewer than `ef` rows gives way to a scan, and here `ef` is larger than the collection, so a row that no path leads to is still returned, at every limit. The simulator does see it: after every step it follows the links of the [published graph](../src/sim/checks.zig) as a search would, and fails with `UnreachableRow` when they do not lead to a row that the vacuum has not taken out. The mutant `drained-point-gets-no-link-back` measures this check.

## Mutants: measuring the tester

[model-mutants.json](../conformance/model-mutants.json) lists small edits that each put a fixed bug back, plus one control that every campaign must catch and bugs that only a race shows. `scripts/model_mutants.py` applies each to a copy of the source, builds it and runs the simulator and the live campaign on it, after checking that the unchanged source passes. It prints which stage caught each one. An entry with a `missed` field says why the campaigns cannot catch it yet. Only a saved failure counts as a catch: a stage that timed out or could not start its server makes the result inconclusive. The script exits with 1 when a mutant was missed without a `missed` field, caught despite it, or inconclusive.

```sh
scripts/model_mutants.py --only 'geo|uuid'
```

A [nightly workflow](../.github/workflows/model-mutants.yml) runs them all; they are not part of the gate. A mutant that random histories catch only on some seeds needs a corpus history of its own. Run it after changing the generator, and add a mutant when a bug that the tester missed is fixed. When the code a mutant edits moves, `scripts-unit` fails until its text is updated.

## Qdrant comparison

The [scheduled job](../.github/workflows/model-differential.yml) runs seven consecutive seeds of 250 operations each, then keeps starting seeds until an hour after the runner started (`--budget`, nine minutes by default, 0 to stop at seven). It stops extending at the first mismatch, so a bug costs one reduction rather than one per seed. The summary line gives the seed range that ran. To run it locally after the local check, use a binary built at the [pinned revision](../conformance/qdrant-revision). Run these commands from the repository root.

```sh
python3 scripts/model_differential.py --qdrant-binary ../qdrant/target/release/qdrant --seed 0
python3 scripts/model_differential.py --qdrant-binary ../qdrant/target/debug/qdrant --scenario rebuild
```

The pin is `dev` at `534611115`, the same commit as the 2026-12-21 benchmark pin, so it carries #12267 and #12266. Older builds, the 2026-12-19 benchmark pin (`636e53de6`) included, can return obsolete facet buckets (exact facet keeps values whose count fell to 0) and shifted sparse pages. The [four-operation rebuild regression](../conformance/model-corpus/facet-clear-rebuild.json) isolates a stale keyword after clearing a payload. Locally patched builds can share the same Git revision. The wrapper prints SHA-256 checksums of the Qdrant, Strawmann and runner executables and records them in failure manifests.

The runner starts Qdrant itself (`--qdrant-binary`, with `--qdrant-commit` to refuse another build) on private loopback ports and temporary storage, so that a history can restart it. Generated histories restart it at steps 25 (right after a runtime quantization change) and 48 of every 128, and at step 89 when step 88 changed the quantization. A quantization change returns before the segments are rebuilt, and by step 89 they are indexed (Optimize at step 40), so that restart crashes Qdrant mid-optimization, with proxy segments and pending index changes on disk: `restart` kills Qdrant with SIGKILL, as a crash would, starts it on the same storage, and then reads back every row, the count and the schema. Strawmann does not persist across restarts, and a server given as `--qdrant <URL>` belongs to someone else, so there the op does nothing and the same reads check the unchanged model. A history that has deleted the `aux` vector name after writing to it no longer restarts: Qdrant replays its WAL against the current vector names, rejects those writes and loses them whole ([qdrant#11079](https://github.com/qdrant/qdrant/pull/11079), which is also why Qdrant's own model tester keeps vector-name deletion off). Remove `Wal` in the generator when the pin carries the fix. A Qdrant that dies during a history is a mismatch: the next trial starts it again on empty storage, so the reduction and the remaining seeds still run. If it dies while no history is failing, the campaign fails at the end. Trials create randomly named collections and only delete collections whose creation they confirmed. Keep small synthetic histories in the corpus and leave server data out of version control.

Capacity and preflight across separate write operations are Strawmann-specific. So is the [two-part condition on an indexed field](../conformance/model-corpus/text-or-radius.json), which the pin answers from the index alone. The comparison says so when it leaves out a history. Every other corpus history and directed scenario runs on both engines.

The [divergence ledger](../conformance/model-divergences.json) lists corpus histories that the pinned Qdrant still gets wrong. Each entry names the history, the model invariant it breaks on Qdrant (as the failure prints it, for example `facet length`) and the upstream issue or pull request:

```json
[{"history": "facet-last-value.json", "violation": "facet length", "qdrant": "https://github.com/qdrant/qdrant/pull/12267"}]
```

A listed history must still pass on Strawmann and must still break that invariant on Qdrant. When a pin bump carries the fix, the comparison fails with `no longer diverges` until the entry is removed, and the history then guards both engines. A different failure on Qdrant fails too. To record a new divergence, commit its reduced history to the corpus and add an entry.

A divergence that no fixed history reproduces, such as a race with Qdrant's optimizer, gets a class entry instead: `ops` (operation tags as written in a trace) and `violation`, with no `history`:

```json
[{"ops": ["rank_index", "index"], "violation": "index schema", "qdrant": "https://github.com/qdrant/qdrant/pull/12283"}]
```

A request the model expects to succeed but Qdrant refuses matches a class as `rpc <Code>`, for example `rpc InvalidArgument`.

In a campaign, a Qdrant failure of a listed class prints `known Qdrant divergence` and does not fail the run or start a reduction. First the race has to clear: the runner waits for Green and repeats the step's reads, up to three times since one optimization can start another. A failure that is still there, such as an index lost for good, or any failure no entry lists, is reported like every other mismatch. Otherwise the history continues. A listed read inside a rebuild is matched by its own tag (`facet`), not by `rebuild`. One that failed during a race has `race` before its tag (`race facet`), so that an entry for races does not excuse the same failure in a quiet collection. Strawmann must still pass the whole history, and the summary line counts these failures. The checks name a point that a read misses (`query length`, `query rank`, `text hits`, `facet length`, `facet count`, `group count`, `group rank`) apart from one it should not hold (`surplus`, `duplicate hit`, `ineligible hit`) and from a wrong order (`query order`, `facet order`, `group order`, `text rank`), so that an entry for missed points excuses neither of the others. Nothing proves a class fixed, so remove its entry by hand when a pin bump carries the fix. Explicit `--replay` and `--scenario` runs ignore the ledger and compare strictly.
