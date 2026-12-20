# Strawmann model testing

Run the local CI check from the repository root. It builds the debug server and Rust client, replays the [regression corpus](../conformance/model-corpus/), runs the thirteen scenarios below and exercises seven seeds of 150 operations each.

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
