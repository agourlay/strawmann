# Strawmann model testing

Run the local CI check from the repository root. It builds the debug server and Rust client, replays the [regression corpus](../conformance/model-corpus/), runs the thirteen scenarios below and exercises seven seeds. Each seed runs a 14-step two-client simulation and a separate 150-operation history.

```sh
scripts/check.py --only '^model-test$'
```

To isolate a failure, run a scenario by name, substitute `all` for the whole suite, or pass a saved trace to `--replay`. These modes bypass the default campaign.

```sh
cd conformance
target/debug/conformance model --binary ../zig-out/model/bin/strawmann --scenario sparse-idf
target/debug/conformance model --binary ../zig-out/model/bin/strawmann --replay model-corpus/local/sparse-page.json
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

The local model gate also runs 32 schedules through a [single-threaded Zig simulator](../src/sim/main.zig). It first generates seed zero in two fresh processes, requires byte-identical histories including state fingerprints and replays one of them. The gate also explores six alternative schedules for one fixed workload and fault seed. A divergence preserves both schedules for comparison. Each history has a fresh in-memory engine. The simulator uses no ports or database directories. The Rust runner sends synthetic protobuf requests over pipes and checks the responses against its own row and scoring models.

Run these commands from the repository root to reproduce the CI campaign or keep a schedule for later. Choose an unused filename for `--save-dss`.

```sh
zig build simulator --prefix zig-out/model
cargo build --locked --manifest-path conformance/Cargo.toml
runner=conformance/target/debug/conformance
sim=zig-out/model/bin/strawmann-sim
"$runner" model --dss "$sim" --seed 0 --seeds 32 --dss-coverage
"$runner" model --dss "$sim" --workload-seed 9 --fault-seed 27 --schedule-seed 4 --seeds 1 --explore 6
"$runner" model --dss "$sim" --seed 7 --save-dss conformance/target/server-7.json
"$runner" model --dss "$sim" --replay conformance/target/server-7.json
```

### Seeds and replay

`--seed` and `--schedule-seed` select the first schedule. Each successive history increments that seed. By default the runner derives separate workload and fault seeds from it. Supply both explicitly to vary only the schedule. The [campaign generator](../conformance/src/model/dss/campaign.rs) materializes operations, resets, window sizes and fragmentation seeds before the simulation starts. Send and receive fragmentation use separate streams of random numbers. The workload seed also initializes the workers' sampling streams.

Version 2 histories record the inputs, the exact schedule, a fingerprint before each event and a final fingerprint. [State checks](../src/sim/checks.zig) cover virtual time, queue occupancy, worker state, stream ownership, flow control, active collection users, row IDs, versions, dense vector and payload bytes, rate credit and graph state. Replay compares the recorded prefix even when a later event becomes disabled and reports the first divergent round and event boundary. These fingerprints diagnose same-build replay. They can change with the implementation, so keep the binary checksums. Version 1 histories without fingerprints retain their original fixed fragment sizes.

### Network, queue and time checks

A round submits one or two calls. The [scheduler](../src/net/schedule.zig) advances virtual time by one millisecond per event. For a query with a one-second timeout, the scheduler can also advance time while the query waits for execution. The jump is recorded in milliseconds. Other work can still run before the query starts. The Rust model independently computes the elapsed time from the last input fragment to handler execution, checks the protobuf `time` on every successful call and expects `DEADLINE_EXCEEDED` at or beyond one second. CI requires queries at 999, 1,000 and 1,001 ms.

The scheduler can split a request, dequeue it on either logical worker, run a handler, publish a result, drain a completion, or flush part of a response. The peer can reset a stream, disconnect with a request in flight or withhold the HTTP/2 stream window until a WINDOW_UPDATE. The runner checks stream ownership after each event and checks for missing or duplicate responses. For a reset or disconnect, the simulator copies the handler result before freeing the stream. The model checks that the write completed even when the caller receives no complete reply. A window update counts only after DATA has stalled at zero credit.

The campaign requires cancellations before completion and during partial delivery. With both a stall and a fault, the peer grants three bytes before a reset or seven before a disconnect. The first stops inside the five-byte gRPC prefix and the second inside the message. The simulator checks the exact fragment and stream cleanup. The next round reuses both connection slots and checks the committed state by scroll and query.

Four rounds multiplex two RPCs on HTTP/2 streams 1 and 3. They share one preface, SETTINGS exchange, HPACK decoder, output buffer and connection window. The simulator starts those rounds with one or two bytes of connection credit left to model earlier traffic. Each stream gets three bytes of credit. Whichever goes first exhausts the connection window. A connection-level WINDOW_UPDATE lets both reach three bytes, then the scheduler can resume each stream independently or reset one while its sibling survives.

The [flow-control audit](../conformance/src/model/dss/audit/flow.rs) charges each DATA frame to its stream and the connection on the flush that delivers its final byte. It checks the byte totals against the gRPC prefix and reply length. CI requires each stream to win credit and finish first in successful pairs. It also requires a surviving RPC to finish both before and after a sibling reset across the campaign. Later reads check the effects of writes whose replies were interrupted. Saved histories without a `shared` field still use separate connections.

Six more rounds keep two connections open. Each sends one preface and reuses stream slots with increasing odd IDs. The simulator checks that resets leave the connection reusable. Two queue tests temporarily bound one production queue to a single item. A full submission queue rejects the second write. A full completion queue delays publication until the owner drains its first response. Subsequent reads check for lost or unintended writes.

Strict mode sets a shared write budget of one operation per minute. Two writers contend for the first token. The campaign advances the virtual clock by ten seconds and then by a minute, checks refusal and refill, and disables the limit. The Rust token model uses the recorded event times.

### Interleavings, recovery and exploration

The engine schedules serial HNSW builds and tail drains through the same triggers as the live server. Foreground work can run immediately before graph publication and on either side of tail linking. The coverage check requires actual handler execution at all three points, reversed worker execution order, stream reset, disconnect and window recovery. The [Rust audit](../conformance/src/model/dss/audit.rs) reconstructs both FIFO queues, checks worker ownership through publication and verifies cancellation and window update timing. The workload is deliberately small enough to use a large search breadth relative to the graph and check top hits against an exhaustive scan.

A failing allocator rejects the preparation of a multi-row upsert and, in a separate round, the first allocation of a real background graph build. The model checks that the failed write leaves no partial rows, retries it, observes failed index health and requires the next build to recover. Every round must return to idle workers, empty queues, released streams, balanced handles and no active searches or background jobs. Persistent sockets remain open only between designated rounds. The simulator checks engine allocation and free totals at process teardown.

Selected foreground rounds suspend one handler after it acquires a collection and again after it completes a write or encodes a read. The other logical worker can finish while that handler retains a collection reference. Cases include dropping a collection during a read or a write, recreating it under the same name and checking the new generation. The [bounded checker](../conformance/src/model/dss/linear.rs) tries both serial orders for overlapping handler intervals and only the observed order for disjoint intervals. For overlapping reads and writes, the checker also verifies which operation ran first using the acquisition, commit and encoding checkpoints. Follow-up reads check the resulting rows and scores before the collection is dropped. The scheduler never suspends a foreground handler inside a locked mutation.

`--explore N` runs up to 64 additional schedules per seed. The [explorer](../conformance/src/model/dss/explore.rs) records up to 64 alternative enabled choices per round, skips competing byte copies, and alternates systematic deviations with descendants of schedules that discover new adjacent event transitions. It checks each requested prefix. Event coverage is a search heuristic. The independent oracles still decide correctness.

The [nightly workflow](../.github/workflows/model-dst.yml) runs a rotating 256-seed block and another 32 schedules with fixed input and fault seeds, each with eight additional trials. A manual run can select the starting seed. It uses no external database and preserves failure artifacts for seven days.

A history is bounded to 64 rounds and 4,096 events per round. Replay rejects disabled, missing or surplus steps. For a model mismatch or a reported simulator invariant failure, the runner saves the failing prefix, manifest and diagnostic under `conformance/target/model-failures/` when run from `conformance/`. The [reducer](../conformance/src/model/dss/reduce.rs) removes earlier rounds, calls, individual upsert rows, fragmentation, faults and scheduling choices under the same 64-trial cap as the live model. It confirms the final history in a fresh process with exact replay. Use the same `--dss` and `--replay` command for `original.json` or `reduced.json`.

Each simulator process has a ten-second wall-clock deadline, including pipe I/O. If a crash, timeout or malformed report prevents the runner from recording a complete history, it saves the exact simulator input as `plan.json` with diagnostics and a manifest. Run `"$sim" < plan.json` to repeat that input. Generated rounds select events from their seed, so use the same simulator build. Only histories with recorded steps support strict replay.

The server workload currently uses a single named dense vector space and at most two concurrent calls. Nested foreground handlers run to completion. The simulator disables batch fan-out and exact-scan gathering and runs index helpers serially. Kernel scheduling, arbitrary lock interleavings, persistence and hardware memory ordering remain outside this model. Keep the live concurrency and differential tests alongside it.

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

| Generated check | What the model predicts | Regression |
| --- | --- | --- |
| Ordered reads | Query and Scroll agree with the ranked rows. Scroll resumes inclusively at the last value with prior IDs excluded. Equal ranks can arrive in either order. Dropping the range index must disable ordering. | [Ties across pages](../conformance/model-corpus/ordered-batch.json) |
| Dependent writes | One batch upserts a row, sets its rank, marks rows selected by rank, then removes the rank from marked rows. The model evaluates each filter on the result of earlier operations. | [Overlapping filters](../conformance/model-corpus/ordered-batch.json) |
| Reranking | The first stage chooses candidates before the second vector scores them. A candidate missing the second vector consumes a first-stage place. Generation extends the cutoff to include tied scores. Reduction rejects changes that split a tie there. | [Sparse to dense](../conformance/model-corpus/rerank.json) |
| Query errors | The default policy rejects the whole batch. Per-query mode preserves all successful slots. A missing point reports its ID. A missing named vector on a live point produces a distinct error without an ID. | [Delete, restore and delete again](../conformance/model-corpus/batch-vector-lifecycle.json) |

The [named vector recreation history](../conformance/model-corpus/aux-recreation.json) combines all three reads in a rebuild after deleting and recreating an auxiliary vector. It checks that old values stay absent even when the name is reused.

The coverage summary counts rows returned by ordered scroll, page boundaries splitting a tie, dependent write batches and expected error slots. `reranked_hits` counts returned hits and `excluded_candidates` counts rows eligible for the second score that did not survive the first stage. These counters cover top-level operations. The default campaign has unit tests that guard against losing these branches.

A trace stores the actual reads. Replay accepts one to eight valid read operations per checkpoint and rejects nested rebuilds or mutations. Shrinking can remove earlier operations while keeping the failing probe and its position fixed. See [the replay and reduction rules](spec.md#stateful-grpc-model-testing).

The CI run saves diagnostics in `conformance/target/model-failures/`. For a directed failure use the scenario and revision in its manifest to rerun the case. Only trace failures have a JSON history and automatic reduction.

## Qdrant comparison

The [scheduled job](../.github/workflows/model-differential.yml) uses seven seeds of 250 operations each. To run it locally after the local check, use a binary built at the [pinned revision](../conformance/qdrant-revision). Run these commands from the repository root.

```sh
python3 scripts/model_differential.py --qdrant-binary ../qdrant/target/release/qdrant --seed 0
python3 scripts/model_differential.py --qdrant-binary ../qdrant/target/debug/qdrant --scenario rebuild
```

The unpatched release can return obsolete facet buckets and shifted sparse pages. The [four-operation rebuild regression](../conformance/model-corpus/local/facet-clear-rebuild.json) isolates a stale keyword after clearing a payload. Locally patched builds can share the same Git revision. The wrapper prints SHA-256 checksums of the Qdrant, Strawmann and runner executables and records them in failure manifests.

The wrapper uses private loopback ports and temporary storage. Trials create randomly named collections and only delete collections whose creation they confirmed. Keep small synthetic histories in the corpus and leave server data out of version control.

Capacity and preflight across separate write operations are Strawmann-specific. The default comparison also runs the known [local regressions](../conformance/model-corpus/local/) and their directed rebuilds on Strawmann alone. Explicit `--scenario rebuild`, `--scenario all` or `--replay` of those regressions exercises the reference too. This lets a patched build demonstrate the fixes. Generated checkpoints always run on both engines in a comparison.
