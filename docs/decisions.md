# Engineering decision log

A running record of non-obvious decisions, with the *why*, so future work does
not have to reverse-engineer the reasoning, and so decisions that were made by
accident get made deliberately instead.

Entries include the ones that were **wrong**. A decision log that only records
the good calls is a marketing document; the reversals are where most of the
information is.

Newest entries at the bottom of each section.

---

## Toolchain

- **Zig 0.17.1**, pinned in `build.zig.zon` via `minimum_zig_version`. §9: "a
  benchmark that silently changes compiler is not a benchmark." LLVM's
  autovectoriser and its AVX-512 cost model both move between releases, so an
  unpinned compiler turns the §7.5 ISA matrix into noise.

- **Rust for the conformance harness, and this is not a preference.** §8.5
  requires the harness use *the same `qdrant-client` crate bfb uses*: "one
  client, one encoder, one decoder, both engines. Any difference observed is
  then necessarily server-side." That crate is Rust-only.

- **Python everywhere; no shell scripts remain** (2026-08-16). This started as
  "Python for experiments, shell for setup only", which held until the two
  survivors were looked at properly. Every real bug in the old shell runner came
  from something shell makes awkward: `-n` sizing two phases, `rps` vs `qps`
  being a grep rather than a field, per-row load tracking in `awk`, and a
  running bash script being read by byte offset so editing one mid-flight
  corrupts the run.

  The last two went the same way. `dump-asm.sh` was 123 lines of bash wrapped
  around an embedded `awk` program that split objdump output per symbol, with
  the splitting rule and the counting rules in two different languages, neither
  unit-testable; the port produces **byte-identical** `.asm` for all 56 kernels,
  which is what made it safe to swap. `fetch.sh` parsed a TSV with `IFS`
  splitting, where a filename containing a space would have silently become two
  fields. `datasets.py` still shells out to `curl` for the transfer itself, because
  resumable HTTP with redirect-following and retry-on-anything is the one part
  curl genuinely does better, and replacing a battle-tested downloader to win a
  language argument would be the wrong trade.

  Both are stdlib-only: they run on a fresh clone before `uv sync` exists.

- **The analysis tooling is a uv project, and has dependencies** (2026-08-16).
  `bench/pyproject.toml`, locked by `bench/uv.lock`: jinja2, plotly, pandas.
  The `dependencies: none` badge is a claim about `src/`, and a vector engine
  that pulls in a package manager is a different project. The report path is not
  the engine. The first version of `report.py` hand-rolled SVG path geometry and
  tick-rounding rather than admit a chart library, which is the worse trade: it
  reimplemented a plotting library, badly, in a file nobody would maintain.
  Locked for the same reason the Zig toolchain, the bfb commit and the Qdrant
  image digest are locked.

- **The spec lives at `docs/spec.md`** (2026-08-16). It was at the repo root as
  `strawmann-spec.md`, which contradicted §9's own layout block, that block has
  always read `docs/  this spec, the cost model, results`. The move makes the
  tree match what the spec describes rather than the other way round.

- **`zlint.json` enumerates all seventeen rules** (2026-08-16). zlint's `rules`
  block is an allowlist: naming any rule disables every rule not named. A config
  listing three rules as `off` silently disables everything and the tree reports
  `0 warnings` vacuously. That mistake has been made and caught elsewhere,
  where it went unnoticed for weeks. `scripts/check.py` therefore has a canary step that appends an unused
  declaration and fails if zlint still passes.

- **Zig 0.16.0 to 0.17.0** (2026-10-28). The pin moved, so by §9 the compiler
  changed under every number: a run on 0.17 is not comparable to one on 0.16
  until it is re-measured. `bench/setup.py` hashes `zig=<version>` into the
  run's `env_hash`, which `compare` and the regression floors refuse on, so
  the two cannot be mixed by accident. LLVM goes to 22, but loop vectorisation
  stays disabled as it was in 0.16 (the workaround is lifted in 0.18 with
  LLVM 23), so the kernels' explicit `@Vector` code is what carries the ISA
  matrix on both. Two changes could alter behaviour without a compile error,
  and both were audited: `@hasDecl` now sees only `pub` declarations (every
  scorer's `prefetch`, which `hnsw.Scorer.of` probes with it, is `pub`), and
  `@bitCast` on arrays and vectors now uses the logical bit order (the one
  such cast, `u16` to `@Vector(16, bool)` in `quant/turbo.zig`, means the same
  on little-endian). The optimize modes were renamed `debug`/`safe`/`fast`/
  `small`; the banner's `build mode` line keeps the old names, because the
  report refuses any run whose mode is not `ReleaseFast` and every recorded run
  says it that way. `-Doptimize=ReleaseFast` is still accepted.

- **Zig 0.17.0 to 0.17.1** (2026-11-04). A patch release, but §9 still holds:
  `zig=0.17.1` changes the `env_hash`, so `compare` and the regression floors
  refuse to mix runs from the two, and every published number on 0.17.0 is
  STALE until re-measured. `bench/setup.py check` passes only the pinned version (2026-12-23).

## Architecture

- **The HTTP/2 stack is hand-written from M1, not nghttp2.** §6.1 stages nghttp2
  first with a native implementation at M6. The build host has no nghttp2, so
  the native path was the only option, and M6's constraints (zero per-request
  allocation, fixed header table, no encoder dynamic table) applied from the
  start rather than being retrofitted.

- **Runtime ISA dispatch selects among widths the compiled target permits.** Zig
  has no per-function target attribute, so one binary cannot hold both an
  AVX-512 and an AVX2 kernel the way Qdrant's shipped binary does. §6.6.5 makes
  the forced-ISA matrix primary and dispatch secondary; the matrix is complete.
  Building each arm as a shared object and `dlopen`-ing is what would fix it, and
  is worth doing only if M9 concludes mixed dispatch is the shipping
  recommendation.

- **The parallel HNSW build is not checksum-stable.** §8.7 offers this as option
  (b) with the serial build as (c) "for conformance", and measurement says the
  lock-based build does not in fact reproduce. `buildSerial` exists and is
  tested bit-reproducible ("§8.7: the serial build is bit-reproducible for a
  given seed"), but it is not selectable at runtime: `api/engine.zig` sets
  `build_mode = .parallel` unconditionally, no CLI flag changes it, and only a
  unit test sets `.serial`. Conformance therefore runs against the parallel
  build, and the graph checksum in `vectors.bin` is a per-build value, not a
  cross-run invariant.

- **One graph, not segments.** Qdrant runs up to 8 segments; strawmANN holds a
  single graph. This is a real difference with real consequences, it is why
  `ef` is not a comparable knob between the two engines (see *Corrections*) -
  and it is not currently planned to change. Segmentation would buy intra-query
  parallelism and better recall per unit of traversal; it would cost the flat
  level-0 layout §6.5 is built around.

- **Writes keep the graph** (2026-08-16). `invalidateIndex` used to set the index
  state to `.absent` on any upsert, discarding a graph that was still perfectly
  correct for the points it covered, so every subsequent query brute-forced the
  whole collection. W11 measured that cliff at 121 qps against Qdrant's 1,645.
  A graph over the first N points is *incomplete*, not *wrong*, when point N+1
  arrives: `search` now scans the tail past `graph.count` exhaustively and
  `rebuild_ratio` (10%) bounds how large that tail may grow. 121 → 7,260 qps,
  and recall is unaffected by construction because a pending point is compared
  against the query directly.

- **`proto/messages.zig` stays one file** (2026-08-16; 1372 lines then, ~1500
  now; superseded 2026-12-14, below). A split by
  service was attempted and reverted. The section banners do not partition the
  types they name: `QueryPoints` and `SearchParams` are defined below the
  "Collections" banner, so any line-based split scatters related codecs across
  files. The file is *coherent* even though it is long, it is the hand-written
  codec for one wire API, and a bad split is worse than a long cohesive file.
  Splitting it properly means moving declarations individually, which is worth
  doing only if it grows further.

- **`proto/messages.zig` and `api/handlers.zig` are split** (2026-12-14,
  superseding the entry above). Both had grown past the point that entry
  named, and the split moved declarations one at a time, as it asked, rather
  than cutting at banners. `proto/` is `messages.zig` (points and queries,
  re-exporting the rest), `filter.zig` (filters and formulas),
  `collection_config.zig` (what a create carries, the quantization config
  included) and `decode_error.zig`. `api/handlers.zig` is the dispatch alone;
  the handlers live by service in `collections.zig`, `points.zig`,
  `scroll.zig`, `search.zig` and `batch.zig` (since 2026-12-22 also
  `query_groups.zig`, `query_response.zig` and one file per kind of query
  that `search.zig` dispatches to), with `engine.zig` (the engine
  and its builds), `plan.zig` (the filtered planner), `order.zig`
  (`order_by`), `predicate.zig`, `reply.zig` and `workspace.zig` beside them,
  and `api.zig` the one facade. Each split file is one concern a reader can
  hold whole; the cohesion argument above held for a codec of one API, not
  for a file that also carried the planner and every handler.

  `collection.zig` split cleanly (2202 to 1310, with `quantized_search.zig` and
  `persist.zig`) because its sections were genuinely separable: §6.5, §6.7 and
  §6.4 shared only the `Collection` type. It has since grown back past 3300
  lines, mostly the in-place-update seqlock, the overwrite log and their tests;
  the split rule still holds, and the next candidate is the tests.

- **One dataset descriptor, read by everything** (2026-08-16).
  `conformance/datasets/datasets.json` replaced `manifest.tsv` plus the
  `DATASETS` const in Rust. The two had already drifted: §4.2's table listed six
  datasets, the manifest pinned files for two, and nothing compared them because
  nothing could. Rust now reads the same file via `include_str!`, so the oracle
  cannot disagree with the fetcher about a dimension or a metric.

  Entries carry `status`: `available` (files pinned and fetchable) or `declared`
  (§4.2 names it, files not pinned). The gap between spec and reality is now a
  column in `datasets.py list` rather than a discrepancy between two files.

  The schema deliberately tracks bfb's `src/dataset/config.rs`, itself
  compatible with vector-db-benchmark, so a dataset defined here can drive bfb.
  It is a superset, not a copy: bfb carries no checksums and §4.2 requires them,
  and bfb's config is `deny_unknown_fields`, so `bfb-config` emits a projection.

  Sharded datasets keep an explicit ordered file list rather than bfb's `{i}`
  template, because Hugging Face appends a per-shard content hash that no
  template reproduces and each shard needs its own digest. The order is
  load-bearing: row order defines point ids, and point ids are what ground truth
  indexes into. `bfb-config --link` builds templatable symlinks so bfb can still
  be driven from the same definition; without it the command warns instead of
  emitting a path that looks right and matches nothing.

## Measurement methodology

- **ε is calibrated, never chosen.** §8.4 derives it from how much each engine
  already disagrees with *itself* across ISA arms. The differ fell back to a
  floor for a long time and said so on every run; `dump-scores` + `calibrate`
  now produce the real value (`ε(cosine, d=1536) = 9.537e-7` from a measured
  spread of 2.384e-7).

- **T1 is graded against the fp64 oracle, not against Qdrant** (2026-08-16).
  The old rule failed on any disagreement beyond ε, which silently makes Qdrant
  the definition of correct, so strawmANN *failed a conformance tier for being
  more accurate*, and the only remedy would have been to reproduce Qdrant's
  rounding error deliberately. §8.1 already conceded bit-exactness was
  unachievable, so equality with Qdrant was never the requirement; being right
  was. Semantics (§8.3's table) are still replicated exactly; arithmetic error
  is not. A divergence in *ids* or result *count* is never excused this way.

- **Two licensing gates, not one** (2026-08-16). `licenses_performance_claim`
  requires T1, right for a single-engine kernel number, since T1 establishes the
  arithmetic matches. `licenses_comparative_claim` requires T3, because T3 is the
  tier that establishes *equal recall*, and two engines at different recall are
  doing different amounts of work. The differ once printed "T3 FAIL, a QPS
  comparison here would be at unequal recall" and "this run LICENSES a
  performance claim" one line apart.

- **The §7.1 gate checks whether the machine is busy** (2026-08-16). It
  previously checked eight *configuration* properties, governor, boost, SMT,
  isolation, THP, NUMA, perf paranoia, toolchain, every one of which can be
  correct on a host running something else. Adding `check_quiescent` immediately
  found a Qwen3-Coder inference server at 1008% CPU that had run through an
  entire W0-W13 table unnoticed. Load is *reported* by the gate but not
  hashed (`setup.py` `observe`, as against `note`): a float like `load1=1.53`
  in the hash made every run a different environment and the warning fired on
  every comparison. The hash answers "same machine, configured the same way?";
  whether something else ran during a row is a property of the row, recorded
  per row as `load_start`, `load_end` and `foreign` (the per-pid CPU delta
  across the row, `foreign_between`), and a row with `foreign` set is refused a
  ratio by `compare.py` rather than annotated.

- **CPU isolation names the experiment instead of gating it** (2026-08-17).
  §7.1 required `isolcpus` and `nohz_full` on the server cores and refused to
  run without them, which made every measurement on an ordinary machine
  development-grade by construction. That is the right rule for attributing a
  difference to the engine and the wrong one for saying whether anybody would
  notice it: nobody deploys with the scheduler amputated, so a hermetic run
  answers a question users are not asking.

  The isolation state is now a **profile** carried in the environment hash:
  `isolated` for attribution, `as-deployed` for external validity. Both pass
  the gate; neither is publishable as the other, and because `isolcpus=` and
  `nohz_full=` were already hashed, the mechanism that keeps two machines from
  sharing a chart already keeps the two profiles apart. `bench/setup.py check`
  prints the profile, `run.json` records it, and the report names it and
  refuses to let the two be read as one comparison.

  What stayed a hard gate: quiescence and the per-row foreign-load flags. An
  as-deployed run tolerates the load a user's machine has. It does not tolerate
  this run's two arms getting *different* amounts of it, because that lands in
  the ratio and nothing downstream can separate it out, which is exactly what
  happened on 2026-08-17, when `rustc` contaminated four strawmANN rows and one
  Qdrant row of the same table.

  The honest caveat, recorded so it is not rediscovered as a surprise: a laptop
  running a browser is not a model of a cloud VM either. `as-deployed` on this
  host means "a developer machine", and a run that wants to describe a cloud
  deployment should be measured on one.

- **The parallel index build runs on the server's cores, not on one worker's**
  (2026-08-17). `--pin --cpus 4-11` pins each worker to a single core, and
  `ensureIndexBuilding` spawns the build from the worker that handled the
  upsert. `std.Thread.spawn` children inherit the parent's affinity, so every
  thread of the "bulk parallel build on 8 threads" the banner advertises
  inherited that one worker's pin. Measured mid-build: `Cpus_allowed_list: 10`
  on all eight, and the whole process using 100% of a single core. §6.5 says
  the bulk build uses "all cores"; it had used one, in every pinned run this
  project had ever made, while the banner said otherwise.

  `pinToCpus` widens the build task to the server's pool before it spawns.
  Build threads went from one core to eight, process CPU from 100% to 800%, and
  a W7 index build from never finishing inside 300 s to 41.2 s.

  This corrupted a published metric rather than only a failed row: W2 is
  time-to-Green, an index-build measurement, and every pinned run of it had
  timed a build confined to a single core.

- **A row that blows a timeout is not a hang, and the difference is the whole
  diagnosis** (2026-08-17). W7-upload and W8-upload each looked like a crash:
  the row failed, and every row after it failed against a server that would not
  answer. Three hypotheses were wrong before the right one. A crash (the
  process was alive), foreign load (it reproduced on a quiet, gated host), and
  the quantizer (the same rows passed unpinned). What the engine was actually
  doing was answering queries at 64 q/s while an index build ground through one
  core, so the collection never reached Green and the client waited forever.

  The lesson worth keeping is procedural: the evidence that settled it was
  per-thread `Cpus_allowed_list` from `/proc`, and the reason it took three
  wrong turns is that "the engine is unreachable" and "the engine is busy" look
  identical from the client. Ask the server what it is doing before theorising
  about why it stopped.

- **The gate must be given a quiet machine, not asked on a busy one**
  (2026-08-18). `workloads.py` re-runs §7.1 on every invocation and overwrites
  the arm's `env.txt`, and `measure` invokes it twice per arm, the second time
  straight after the recall sweeps. So the stamp that survived was the one
  taken at the heaviest moment of the run: an arm whose own gate passed at load
  1.09 was stamped `FAIL ... load 4.28`. Worse, the arms run back to back, so
  the second inherited the first's decaying one-minute average and failed on
  quiescence through no fault of its own, costing a 53-minute run its
  comparison.

  `settle` now waits before every gate, including `fullrun`'s own, to a target
  *below* the gate's threshold. Releasing at the threshold left no headroom and
  the gate read 13% seconds after settle released at 10%. A load that has
  stopped falling counts as settled, because `load1`'s floor is whatever the
  machine idles at and insisting on a lower number would burn the timeout and
  then measure anyway.

- **Every run records the build mode and the ISA that served it**
  (2026-08-17). `zig-out/bin/strawmann` was a Debug, avx2 binary while the
  harness recorded `isa build: native` and nothing contradicted it; the two
  were told apart afterwards by file size. §9 licenses numbers from ReleaseFast
  only. The optimize mode is now a build option printed in the banner and in
  `--probe`, beside the ISA build and whether VNNI is on. The report prints
  those three and refuses anything else with a pill rather than showing it as a
  neutral fact. (This entry said until 2026-12-23 that the report prints a
  dispatch tier too. It never did: its reader looked for a line the engine does
  not print under that name, and the `dispatch table` line the engine does print
  is about the bench and `--probe`, since no served query uses that table.)

- **An uncontrolled placement refuses the storage comparison** (2026-08-18).
  §5.5's placement decides whether vectors live in anonymous memory or in a file
  mapping, and no run had ever set it: strawmANN defaults to `pinned`, Qdrant's
  default for dense vectors is `Cached`, and `Pinned` is not available to Qdrant
  for dense vectors at all. So the Storage and I/O section read as a
  RAM-resident engine against a disk-backed one when it was substantially
  reading a configuration nobody chose: Qdrant wrote 41.8 GB because it was
  asked to map a file.

  Both engines already speak `VectorParams.memory`; nothing read it back.
  `collection-info` captures it, and where the placements differ (or are
  unknown, as for every run measured before the capture existed) the storage
  and memory rows are shown per engine with no comparison. Unknown and equal
  are deliberately different answers: a run with no capture does not get the
  benefit of the doubt. `cached` is the only placement both engines can serve,
  so a like-for-like I/O comparison needs `--data-dir` and
  `--default-placement cached`.

- **Every workload row records its own load and any foreign process.** The gate
  catches a busy machine at run start; a process appearing mid-run is invisible
  to it. Re-measuring the flagged rows calibrated what contamination costs:
  18 foreign cores = +41%, 3 cores = +11%, 1 core = noise.

  **The threshold is that calibration, summed, and in cores.** It used to be
  20% of *one* core applied to each process separately, which was wrong twice
  over. Too strict: it refused runs over a fifth of a core, five times below
  the smallest load measured to have any effect, and on a twelve-core host
  that is 1.7% of the machine. It cost three runs in one night, to an editor
  and to the agent writing the report. Too lax: judging each process alone,
  ten processes at 15% of a core apiece are 1.5 cores of real cost that no
  single one of them declares. The verdict is now the *total* foreign CPU
  against `FOREIGN_BUDGET_CORES`, default 1.0. The largest load this project
  has measured as sitting inside run-to-run noise, which makes it the last
  value defensible as harmless rather than the first that is obviously
  harmful. Processes are still named well below it, because a list of what to
  close is useful even when the verdict is pass.

- **Both engines are measured at one residency, or the run refuses.** §5.5's
  placement decides whether vectors sit in anonymous memory or in a file
  mapping, and a ratio taken across two residencies measures the residency.
  The run used to leave each engine at its own default (strawmANN `pinned`,
  Qdrant a mapping) refuse the storage and memory rows, note that residency
  "can move throughput too", and print the throughput ratios anyway. The
  confound was named on the page and bounded nowhere.

  `--placement` is asked of *both* arms and defaults to `cached`, the only
  residency both can serve: Qdrant v1.19.0 answers `pinned` with "`pinned`
  memory placement is not supported for dense vector storage", and strawmANN
  answers `cached` without a store with "cached and cold placement need a file
  to map", so it is given a `--data-dir`. `preflight_placement` refuses an
  impossible request in a second rather than an hour in, and
  `placement_mismatch` checks what the engines *read back* after both arms.
  A request is a target an optimizer may miss, which is the lesson
  `--segments 1` taught.

  The cost is explicit and is the right trade: strawmANN is no longer measured
  at its own default, so a gated run no longer says what a strawmANN user gets
  out of the box. It says what the two engines do at one residency, which is
  the only thing a ratio between them can mean. Its default is a separate
  measurement (`--placement pinned --skip qdrant`), and the difference between
  the two is what finally bounds the confound.

- **Each engine is measured alone.** The other engine is stopped for each run,
  because a co-resident engine doing background work perturbs the measurement.

  The original justification here was wrong and is worth correcting rather than
  quietly editing: it claimed Qdrant "idles at ~50% CPU doing background
  optimisation". Measured, a freshly started Qdrant with no data sits at
  **0.44-0.88%**. The optimiser is condition-driven, not a polling loop
  (`is_optimization_required` in `lib/shard/src/optimizers/indexing_optimizer.rs`
  checks indexing and mmap thresholds), so it does work when there is work and
  stops when there is not.

  What was actually observed was CPU *during* indexing after a bulk ingest,
  which is real work rather than idle spin, and which is exactly what a
  benchmark run triggers. The decision stands; the number attached to it did
  not, and "idles at 50%" would have misled anyone reasoning about Qdrant's
  steady state.

- **Qdrant's storage lives on a real block device, never tmpfs.** The first
  headline attempt put it under the session scratchpad, which is tmpfs: its
  segment data consumed the RAM both engines were competing for, and the
  optimiser failed with "not enough space" while `df` reported 21 GB free.
  Measuring a disk-backed engine on a RAM disk is not a measurement of that
  engine, and had it *succeeded* it would have produced clean-looking numbers
  that meant nothing.

- **CI does not run the workload table** (2026-08-16). W0-W13 need bfb, multi-GB
  datasets, a live engine and a §7.1-gated host. A GitHub runner is none of
  those. Benchmarks run on a gated host; CI proves the code that produces them
  is correct.

- **CI runs per push, and `ci-covers-gate` refuses a workflow that cannot**.
  Auto-runs were off from 2026-08-16 because this was a private repo with no
  Actions credits to spend per push, and the workflow was kept as the definition
  of what a run checks. That cost more than it saved: `ci-covers-gate` matched
  `# gate: <label>` as a substring of the file and never read `on:`, so it
  reported all 21 gate steps covered for a workflow that had never executed. A
  comment also outlives the step it describes, so a marker was not evidence of
  anything. The check now reads the `--only` patterns out of live `run:` lines
  and fails when no trigger fires without being asked; the markers stayed, as
  documentation. There is no `paths-ignore`: `readme-table-current` guards the
  generated blocks in `README.md` and `docs/comparison-<dataset>.md`, so a
  docs-only commit is the one that most needs checking.

- **The Rust toolchain is pinned, in one place**. §9 pins Zig because "a
  benchmark that silently changes compiler is not a benchmark". CI installed
  Zig 0.16.0 and then `dtolnay/rust-toolchain@stable`, a moving branch, with
  no `rust-toolchain.toml` and no `rust-version` in `conformance/Cargo.toml`.
  The differ is what §8 makes the precondition for publishing any number, and
  `rust-clippy` denies warnings, so an unpinned stable reddens a green tree on
  a day nobody touched it. The pin is `conformance/rust-toolchain.toml`, scoped
  to the only crate; the workflow reads the channel out of that file rather
  than naming a version of its own, because two spellings of one version drift
  and the drift shows up as a lint failure nobody can reproduce.

- **The README comparison table is generated, not transcribed** (2026-08-16).
  It was hand-written once and went stale immediately: the header carried 4,055
  for search p=1 while the full table said 3,985, a figure from before the W11
  fix. `compare.py --write-readme` splices it between markers, and the gate step
  `readme-table-current` fails if the two disagree. `bench/results/` is
  gitignored, so a fresh clone has nothing to check against and the step passes
  with a note rather than failing; it only bites where results exist.

- **Deleting result directories cost the raw data behind published numbers**
  (2026-08-16). Clearing `bench/results/` before a re-run that was then blocked
  left the reported figures with no file behind them: strawmANN's surviving copy
  predates the W11 fix, and Qdrant's is a single row from a run killed as
  contaminated. Both were removed rather than kept, on the same principle
  applied to the contaminated runs, no data beats wrong data. The tables stand
  as reported and will regenerate from the next clean sweep.

- **SMT is declared, not required off** (2026-08-25). `check_smt` failed any
  host whose `smt/control` was not `off`, so measuring on an ordinary machine
  began by offlining half its threads and ended by putting them back. §7.1
  asks for "SMT explicitly on or off, declared per run, never left ambient".
  A declaration, and the gate was reading it as a setting.

  `smt=` stays in the hash body and stops being a verdict, exactly as the
  isolation state did above: an SMT-on row and an SMT-off row have different
  environment hashes and never share a chart. `apply` no longer writes
  `smt/control` either; offlining the operator's threads was a change to their
  machine that nothing downstream now asks for.

  Recorded because the reversal is not free, and the first draft of this entry
  claimed it was: the hash keeps SMT-on rows away from SMT-off ones, and does
  nothing for the two arms *within* an SMT-on run. Both engines are pinned to
  the same `--server-cpus` set, so placement is symmetric, but each sizes its
  own thread pool, and an engine running more threads than that set has CPUs
  meets sibling contention the other never sees. That lands in the ratio, and
  it is the argument the old gate had. What replaces the gate is disclosure,
  not a measurement: `check_smt` now prints which CPUs share a core, because
  `--server-cpus` is raw CPU numbers and whether `4-11` names eight cores or
  four cores twice over depends on the kernel's numbering (here siblings are
  N and N+12, so the usual `4-11`/`0-3` split stays sibling-free. On an
  interleaved enumeration it would not). An `isolated`-profile comparison that
  needs the old guarantee should still run with SMT off; the hash records
  which was done.

## Verified against Qdrant's source

Read from a `dev` checkout at `0e3397469`, not inferred from behaviour. Each of
these was load-bearing for a published claim.

- **`ef` is per segment.** `lib/segment/src/index/hnsw_index/hnsw/read_view/search.rs`
  takes `params.hnsw_ef` verbatim inside `search_with_graph`, which
  `segments_searcher.rs` spawns once per segment. The probabilistic sampling in
  that file reduces `top`/`limit` per segment, **not** `ef`. This is what makes
  the ISA-unit retraction below correct rather than a convenient excuse.

- **The segment count is capped at 8, and "8 to 13" was invented.**
  `lib/shard/src/optimizers/config.rs:232` is `get_num_cpus() / 2` clamped to
  `2..8`. On this 24-core host that is 12 clamped to 8, matching the
  `segments_count: 8` the API reports. The upper bound of 13 appeared in six
  files and had no source: it was a guess written once and then cited. So
  `ef=128` is *up to 1024* node visits, a definite number, not a range.

- **Qdrant has no AVX-512 in the distance path.** No `_mm512` or `avx512`
  anywhere in `lib/segment`. `dot_similarity_avx` uses four 256-bit
  accumulators, selected by `is_x86_feature_detected!("avx")`. strawmANN runs
  eight 512-bit accumulators on the same host. Part of the measured 2-7x is
  therefore 512-bit kernels against 256-bit ones rather than anything
  architectural, and the comparison should say so.

- **The cosine accuracy gap has a mechanism.** Cosine is normalised at ingest
  and scored as plain dot (§8.3 assumption confirmed). At d=1536, Qdrant's 32
  fp32 lanes give 48 sequential FMA steps per accumulator chain against
  strawmANN's 12 over 128 lanes: a 4x deeper summation tree, which is the right
  shape for the measured 1.36e-6 against 1.5e-7 from fp64 truth. A depth
  difference, not a correctness difference.

- **W12's cost is the filter lookup, not the vector scan** (verified in source).
  `read_view/dispatch.rs:120` picks the search path by filter *cardinality*, not
  by whether a payload index exists: a low-cardinality filter takes
  `search_vectors_plain`, which calls `iter_filtered_points`. Without a payload
  index, finding the ~200 matching points of 200k means checking all 200k, per
  query. At 200k queries that is ~4e10 filter evaluations, so the 44 minutes
  without finishing is the expected cost of `--skip-field-indices` rather than a
  defect. Confirms that stopping the row and refusing to publish it was right.

## Corrections, decisions that were wrong

Four of these are the same mistake: **comparing two numbers in different units
and reporting the difference as a finding.** Repetition does not correct a units
error, which is what makes it more dangerous than noise, two independent runs
agreeing on the wrong number reads as confirmation.

- **"strawmANN has a 3-point recall deficit at d=1536."** Wrong. `ef` is not the
  same unit in the two engines: Qdrant searches `ef` candidates in *each*
  segment, capped at 8 by default, so its nominal `ef=128` is up to 1024 node
  visits against
  strawmANN's 128. Sweeping `m` and `ef_construct` moved recall by <0.1 point
  while `ef` moved it 6, a graph-quality problem would have responded to
  graph-quality knobs. strawmANN at `ef=1024` reaches 0.9882, matching Qdrant's
  0.9864 at its "128".

- **"W5 shows a 7× regression in the batch path."** Wrong. bfb computes
  `rps = per_sec() / search_batch_size`, so on a batched row `rps` counts batch
  *requests*. W5 is 8,989 **qps** against W3's 4,055, 2.2× faster. Two
  independent runs agreed on the wrong number. The harness now reports qps and
  shows both only where they differ.

- **"Huge pages improved throughput."** Claimed on the strength of
  `AnonHugePages: 0 → 6.17 GB`, a change in the *mechanism*, not the outcome -
  while measured throughput had gone *down*. The before/after was also
  uncontrolled: different collections, different server instances, cycle counts
  differing 27× for nominally identical work. A controlled A/B (one binary, one
  dataset, a declared `--no-huge-pages` flag) later showed ~1.24× median, which
  is suggestive and still not established at three reps.

- **"The strawmANN table ran on a near-idle box; only Qdrant's was
  contaminated."** Both were. The quiescence gate found the 10-core inference
  server afterwards. The 53% spread between two identical W0 runs had an obvious
  cause all along.

- **Editing a running shell script.** `run-w0-w13.sh` was edited mid-run to strip
  a scratchpad path before a push. Bash reads scripts by byte offset, so the
  interpreter resumed mid-file and re-entered the W4 loop. The individual bfb
  invocations were still valid, but the *sequence* was untrustworthy, so the run
  was discarded. Runs now execute from a frozen copy, and, since 2026-08-16,
  from Python, which reads the file once.

- **W12 nearly repeated the `-n` bug** (2026-08-16). Qdrant spent 44 minutes on
  W12 without finishing, because `--skip-field-indices` denies it the payload
  index it would normally build, so all 200,000 filtered queries became full
  scans. The flag exists because strawmANN answers `UNIMPLEMENTED` for
  `CreateFieldIndex` and bfb unwraps that into a panic.

  The row was stopped rather than published: strawmANN declines it in 8 seconds
  as a documented non-goal, so there is no ratio, and a Qdrant filtered-search
  figure taken with its index deliberately disabled is unfair by construction.

  The first attempted fix was to cut `-n`. That would have repeated the exact
  bug already recorded above: bfb's `-n` sizes *both* phases, upload and search
  (`stats.rs` derives the request count from it), so the corpus would silently
  have shrunk from 200k to 5k while the row still read as a 200k result. W12 is
  now split into `W12-upload` and `W12`, the pattern W6/W7/W8 already used.

## Deliberate non-goals, restated

§1 lists these; they are repeated here because each has been *reached* by a
workload and answered with `UNIMPLEMENTED` naming the construct, which is the
specified behaviour rather than a defect:

- sharding and replication (`--shard-key` on bfb `dev`)
- sparse vectors, multivectors, and an on-disk *graph* (`hnsw_config.on_disk`
  / `hnsw_config.memory` were refused; the vector arena's `on_disk: true` and
  `VectorParams.memory` are honoured as `Cold`/`Cached`/`Pinned` placements:
  README, "Where the vectors live", which is not larger-than-RAM operation).
  All three are served since 2026-12-11, the graph's placement under "The
  graph and the quantized codes take Qdrant's placements".)
- the Qdrant-proprietary `turbo*` quantization variants (§6.7 excludes them
  explicitly; benchmarking against one would compare against something we
  deliberately do not implement)


## Storage datatypes, and where they made the architecture bend

`VectorParams.datatype` (fp32, fp16, uint8) is §5.4's working-set argument
without a codebook: the same collection at half or a quarter of the bytes per
candidate. Three decisions were not obvious.

**The query is converted, not the rows.** A comparison happens in the storage
type, which means an fp32 query is converted once per search and never per
candidate. That is also what Qdrant does (`metric_query_scorer.rs` converts the
preprocessed query through `slice_from_float_cow`), so it is both the fast
choice and the conformant one. `Probe` is where it happens, and it is the same
shape as `quantized.Query` for the same reason.

**§6.3 forbids allocating on the query path, so the converted query lands in a
fixed stack buffer**, and a non-fp32 collection above `max_converted_dim`
(16384) is refused at creation rather than allocating per search. The cap is
generous against §4.2's tiers, whose headline is d=1536, and fp32 collections
are unaffected because they convert nothing.

**The builder lost two of its three scoring hooks.** `Scorer` had `between(a,
b)`, `to_query(vector, node)` and `vector(node)`, and the builder used the last
two as `to_query(vector(node), other)`, which is `between` spelled with an
intermediate. That intermediate assumed a stored vector *is* an fp32 slice, and
the assumption was invisible until a f16 build panicked in a test. One hook now,
and the builder never sees a query at all.

The header records the datatype **before** the CRC rather than in the reserved
bytes after it. Using the reserved bytes would have kept the format version
fixed, but a field that decides how to read every byte in the file is the last
one that should sit outside the checksum: one flipped bit reads a f16 arena as
f32 and returns plausible nonsense. The version bump costs nothing, because
`persist` is called by its own tests and by nothing else, so no file exists that
anyone kept.

## Two Qdrant configurations, and which question each answers

Measured 2026-08-27 on dbpedia-openai-1m, three interleaved passes per engine
with hardware counters. `--segments 1` had never actually produced one segment
(findings 39); `--max-segment-size` above the corpus does. Running it that way
for the first time showed the choice is not a detail:

| row | Qdrant, 4 segments | Qdrant, 1 segment | |
|---|--:|--:|--:|
| W3, one query in flight | 584 | 353 | **−39%** |
| W4, saturating | 1,237 | 2,584 | **+109%** |

Segments are Qdrant's intra-query parallelism. Four of them fan one query across
four graphs, which helps when there is one query and nothing else to do with the
cores, and hurts under saturation because each query becomes four units of work
competing for them. Forcing one segment moves Qdrant hard in *both* directions.

That matters for how the number is quoted. The published dbpedia headline was
strawmANN 3,595 against Qdrant 1,237 on the saturating row, 2.91x. At one
segment the same row reads 3,566 against 2,593, or **1.38x**, and it is Qdrant
that moved: strawmANN is within 0.8% of itself. Most of that headline was a
segment count.

### So they are two experiments, not one with a knob

**Equal work.** Qdrant pinned to one segment, which is what `--segments 1` has
always claimed and now delivers. `ef` then means the same thing on both sides:
one graph searched to a width, against one graph searched to a width. This is
the configuration §8's licensing is built around. It is what let T3 pass on
SIFT, because recall at a fixed `ef` is only comparable when the two engines
explored comparable candidate sets (findings 33: 8 segments gave 1.0000 where 2
gave 0.9978). Answers *whose code is faster on the same index structure*.

**As deployed.** Qdrant's own default, `default_segment_number: 0`, which it
resolves to the CPU count. Nobody runs a Qdrant at one segment; the equal-work
configuration is a control, and §2 says as much in passing, "`--segments 1` on
the Qdrant side **for the first comparisons**". Answers *what a user would see*.
Its recall at fixed `ef` is legitimately not strawmANN's, so a ratio at equal
`ef` is not available there and the honest comparison is throughput at matched
recall.

The two are not rankable against each other and must never share a table. The
mechanism that keeps them apart already exists: `segments` and
`max_segment_size_kb` are in `collection_settings()`, which is hashed into every
row's `harness_hash`, so `compare.py` refuses a ratio across them as STALE. What
is missing is that the choice is currently spelled as two numbers rather than
named, so a report says `segments: 1` where it should say which experiment it
is, the same distinction §7.1's `isolated` / `as-deployed` profile already
draws for the scheduler, and for the same reason.

### Implemented as `--segment-policy`

`fullrun.py --segment-policy equal-work|as-deployed`, defaulting to
`equal-work`. It binds `workloads.SEGMENT_POLICY` in this process and exports
`$SEGMENT_POLICY` for the per-arm subprocesses in one call. The same two-part
move `use_dataset` makes, and for the same reason: an arm that read a
different value would not be caught as a wrong answer, only as STALE.

`as-deployed` omits `--segments` and `--max-segment-size` altogether rather
than passing Qdrant's documented default back to it. "Qdrant's own default"
means the one Qdrant picks; a harness that names it pins it to whatever it was
on the day someone read it, and passing a ceiling at all is the mechanism that
*defeats* the default count, so the two policies would have differed by less
than their names claim. The indexing and full-scan thresholds stay in both:
they decide whether an HNSW graph is built at all, which is a different axis
and one W0 needs settled the same way either way.

The name is stamped into `collection_settings()` beside the numbers it
produced, so a run that overrides `SEGMENTS` for a one-off cannot silently
claim to be the experiment it is no longer running. Two policies hash
differently, which is the refusal. The report names the experiment in the same
sentence as §7.1's profile ("Measured `as-deployed`: the scheduler was left as
it ships … Qdrant ran `as-deployed` too, in the other sense") which is how the
one word on two axes stays unambiguous. A run made before the flag reads
`unnamed` and the banner prints the segment count it asked for, rather than the
report deciding what an old run intended.

**The differ is not governed by it, and that is a hole.** `conformance/`'s
`recreate_collection_hnsw` sets no `optimizers_config`, so §8's differ builds
its collection at Qdrant's own segment count whichever policy the rows ran
under, and the differ is what issues the T3 claim that the two engines are at
equal recall. On SIFT it does not bite: the differ runs n=100,000 at d=128,
and at 200,000 x 128 that collection measures as one populated `hnsw` plus one
empty appendable, so T3 passed under one graph by accident of size rather than
by configuration. At 990,000 x 1536 the same settings produced four populated
graphs. So the licence and the rows can be built at different segment counts,
silently, and the failure mode grows with the corpus. Fixing it means an
`optimizers_config` on the differ's builder and a flag to carry the policy
across. Not done here, and named so it is not rediscovered.

> **Done, and it was the whole gap** (2026-09-24). `fullrun.qdrant_segment_env`
> exports `QDRANT__STORAGE__OPTIMIZERS__DEFAULT_SEGMENT_NUMBER=1` to the Qdrant
> the differ starts under `equal-work`, so its collections are one graph like
> the rows'. The first run under it passed T3 at 990,000 x 1536. The section
> "The d=1536 recall deficit was the differ's segment count" below has the
> numbers.

## What the 2026-08-26 run cost, and what the harness now says

A `--reps 3 --dataset dbpedia-openai-1m --perf` run held the machine from
21:45 to 07:12, nine hours and twenty-seven minutes between the first row and
the last, and was stopped in the morning by its operator, one phase short of
the end. It produced 192 good rows across six arms, the first per-engine noise
floors ever measured on that corpus, and hardware counters on both labels.
None of that was wasted. What was wasted was the operator's night, because
nobody had said it would be one.

Three separate failures, and only the first is about benchmarking.

**Nothing stated the cost before the cost was paid.** The flags did not, the
header did not, and the first pass finished at 00:40. By which point three
more hours were already sunk. `fullrun.py` now estimates its own wall clock
from the previous run's rows on the same corpus and prints it *before* the
§7.1 gate settles, so the minute the gate spends measuring quiescence is also
a minute the operator can spend pressing Ctrl-C. The estimate is measured, not
assumed: the previous run's row time, its own measured overhead ratio, and the
passes asked for. It says nothing at all for a corpus this machine has not run
before, which is the honest answer and better than a constant that would be
wrong per dataset.

**It estimates the measurement passes and says so.** A first version padded
them by 35% to stand in for the conformance differ and the render, and the
total then agreed with the night's observed 9 h 27 m to within 2%. Which
looked like validation and was two errors cancelling. That night was three
passes with *no* conformance phase, and ninety minutes of it was the machine
sitting idle inside `qd-dbp1m-rep3` after the run was stopped. Nothing on disk
times the differ (`conformance.json` carries a verdict, not a duration), so
the tail is now named in the header instead of priced with an invented
constant. The passes alone estimate at 7.93 h; the same six arms with the
interruption removed measure 8.03 h.

Getting there took four corrections, none of which would have been visible
from the number alone. A pass is one arm of *each* engine, not two of the
slower: Qdrant's dbpedia arm is 79 minutes of rows against strawmANN's 52.
Arms group by the engine `run.json` names, not by label text, because
`qd-sift-perf` and `qdrant` are both Qdrant. Each engine is priced at its own
overhead ratio, since rows are 86% of a Qdrant arm's wall clock and 79% of a
strawmANN one, and one pooled ratio ran 6% high. And that ratio is the
*smallest* of the engine's arms rather than the median: contamination is
one-sided. A span can only be inflated relative to its rows, never shrunk,
so the least-inflated arm measures the intrinsic overhead and every other is
that plus something. `qd-dbp1m-rep3` reads 2.43 against its siblings' 1.17;
a median survives that only while three arms exist, and splitting the pools
per engine made two arms the common case.

The same absence made a worse decision look reasonable earlier: asked to "run
all benchmarks", the queue was three tiers deep. Priced by the new estimator
that queue is **14.4 hours**, and it was described to the operator as twelve.
An estimate that exists cannot be replaced by one that was guessed.

**§8's differ runs last, so stopping early forfeits the licence for rows that
are complete.** The conformance phase takes about half an hour; it was the
only thing missing from nine hours of otherwise-publishable measurement, and
the report says UNLICENSED across all of it. It was always recoverable (the
phase starts its own pair of engines and ignores `--skip strawmann` /
`--skip qdrant`, so it runs on its own against labels already on disk) but
nothing said so, and an unlicensed report reads like data that must be
re-measured. The UNLICENSED banner now prints the exact command, labels and
dataset filled in. Half an hour against nine hours is a ratio worth naming on
the page rather than in a doc nobody reads at 07:26.

**The run is too long, and shortening it is a §7.4 judgement rather than a
tuning knob.** Of 6.45 h of row time across the six arms, **44.3% is corpus
construction**, every `upload_only` row, led by W8-upload at 18.6% and W2 at
10.6%. The W4 saturation ladder is another 19.0%, and W12 is 5.2% spent on a
row strawmANN answers `n/a`.

Building each corpus once per label instead of once per pass removes two
thirds of that 44.3%, or **29.6% of row time**, the single largest cut
available, and the one that changes the measurement most. It changes what
`--reps 3` means: the spread it folds would stop including build-to-build
variation, which is real, which the current floors include, and which is
precisely the variation finding 38 shows Qdrant has a lot of. It also collides
with W11/W11-steady (13.8%), which mutate the collection and therefore need it
rebuilt or restored. A floor measured over three searches of one graph is a
floor of the search, not of the engine; that may well be the more useful
number, but it is a different number and the report would have to say which
one it is printing. Deliberately not taken here.

## Deviations from the spec

Each is deliberate and stated where it occurs in the source.

1. **The HTTP/2 stack is hand-written from M1, not nghttp2.** §6.1 stages
   nghttp2 first with a native implementation at M6. The build host has no
   nghttp2, so the native path was the only option. The M6 design constraints
   (zero per-request allocation, fixed header table, no encoder dynamic table)
   therefore applied from the start.

2. **Runtime ISA dispatch selects among widths the compiled target permits.**
   Zig has no per-function target attribute, so one binary cannot hold both an
   AVX-512 and an AVX2 kernel. §6.6.5 makes the forced-ISA matrix primary and
   dispatch secondary, and the matrix is complete; `src/dist/dispatch.zig`
   documents what this costs and what would fix it.

3. **The parallel HNSW build is not checksum-stable.** §8.7 offers this as
   option (b) with the serial build as (c) "for conformance", and measurement
   says the lock-based build does not in fact reproduce. `buildSerial` is
   tested bit-reproducible and selectable with `--build-mode serial`
   (`main.zig`, printed in the startup banner); the default is `parallel`,
   and conformance runs against that.

4. **Sparse vectors and NUMA replication are absent.** §1 lists them as
   non-goals or optional; each returns `UNIMPLEMENTED` naming itself. Payload
   storage and filtering *were* on this list until 2026-09-03; see 6.

5. **strawmANN's quantized rescore pool is `max(asked, ef)`; Qdrant's is
   `limit`-sized. The divergence is kept, and the comparison changes instead.**

   `quantized_search.zig` sizes stage 1 as
   `if (rescore) @max(asked, ef) else asked`, so with W8's parameters (no
   `--quantization-oversampling`, therefore 1.0, `rescore = true`,
   `limit = 10`, `ef = 128`) strawmANN rescores the whole 128-node walk where
   Qdrant rescores ten nodes of it. One line, and it is why all three quantized
   rows are refused a ratio at once: W6 0.9868 against 0.9627, W8 0.9774
   against 0.6938, W7 0.0485 against 0.0267, every one of them past §7.4's 0.01
   tolerance and every one of them with strawmANN ahead.

   Restoring parity would mean deliberately returning worse answers so that a
   table can print a number. The walk has already visited those nodes; not
   rescoring them discards work already done. Measured on 2026-08-21, keeping
   the larger pool cost nothing anyway: W6 rose 0.9624 → 0.9868 in recall
   *and* 4,081 → 4,698 in throughput.

   So the divergence stands and §7.4's equal-recall rule does its job: the
   quantized rows do not yield a ratio at nominal parameters, and comparing
   them means the recall/QPS frontier, the way W10 already does. What this
   costs is a d=128 SQ8 ratio; what it buys is that neither engine is asked to
   be worse than it is.

   No conformance tier asserts pool policy (T4 checks quantization dominance
   and Kendall τ against the fp64 oracle, both of which a higher-recall
   implementation passes comfortably) so nothing catches this except the
   recall-equality rule, which is why the rule exists.

6. **The payload index is a hint, and `payload.idx` was not built.** §3 asks
   for "an opaque, append-only blob per point" and §6.4 for `payload.bin` plus
   a `payload.idx` offset table. Built 2026-09-03 (`src/core/payload.zig`):
   the blob is the point's map entries exactly as they arrived on the wire,
   framed, so `with_payload` re-tags bytes rather than decoding a `Value`;
   `payload.bin` carries a length per record and needs no table. The keyword
   and integer indexes are posting lists per value, and an overwrite leaves
   the old value's posting in place rather than searching it out. Every
   offset a posting yields is re-checked against the point's blob before it
   is admitted, so the index over-approximates and never misses, and a filter
   on a field nobody indexed is answered by evaluating blobs directly. The
   answer therefore never depends on `CreateFieldIndex`, only its cost does,
   which is Qdrant's contract too. The dispatch is Qdrant's as well: a
   filter whose verified matching set is under `full_scan_threshold` is
   scored directly (exact over the set), one above it traverses the graph
   with the filter gating admission the way tombstones already did, so a
   selective filter costs a wider walk rather than a disconnected one. The
   filtered-search cost model M7's exit criterion asks for is not written;
   the first W12 run with the index on both engines is what would write it.

   **Measured 2026-08-28, and the asymmetry is smaller than this section
   implies.** Sweeping `bench6` on dbpedia-openai-1m at oversampling
   none/2/4/8 lifts Qdrant's recall@10 from 0.8929 to 0.9888 at `ef` 512 while
   its recall@1 does not move, and 0.9888 is strawmANN's 0.9891. So Qdrant's
   pool is not a ceiling on what its SQ8 *can* recall. It is the default it
   ships, and one flag closes the gap. "Restoring parity would mean
   deliberately returning worse answers" remains true of strawmANN's side and
   is still why the divergence stands; what changes is that the other side is
   a setting rather than a limit, which is the more accurate thing to say
   about another project's engine. findings 42 carries the sweep.
6. **W11's rebuild trigger and core budget are undecided, pending the
   instrumented run.**

   W11 reads 0.47x on sift1m and 0.51x on dbpedia-100K, and the mechanism is
   known: `W11_N` holds its ratio to the corpus at 0.20 while `rebuild_ratio`
   is 0.10, so the row trips a from-scratch bulk rebuild **by construction on
   every dataset**, then searches against a 20%-sized pending tail while that
   rebuild competes for the same pinned cores.

   What is *not* known is why the row never recovers. §6.5 quotes 26 s for a
   1M build, which should publish well inside a 102 s row and leave most of it
   fast. `buildIndex` now logs `rebuild start` and `rebuild published` with
   points, re-encoded rows, elapsed ms and whether another rebuild is already
   due, so the next W11 run answers it directly. Three candidate changes,
   a builder core budget, a different `rebuild_ratio`, incremental
   maintenance. Are all premature until that log exists, and choosing among
   them from the current data would be guessing.

7. **The 1M tier at d=1536 does not fit this host, and the reason is that every
   collection preallocates the same capacity.**

   Measured 2026-08-22 01:00: the strawmANN arm completed its rows with
   `gate: pass` and was then OOM-killed at 45.6 GB RSS before the recall sweeps
   could run.

       Out of memory: Killed process (strawmann)
       total-vm:51989252kB  anon-rss:45612788kB

   `required_capacity()` is a max over collections and the server preallocates
   it for *every* collection, so at `upload_n = 990,000` each fp32 arena is
   1,237,500 x 1536 x 4 B = 7.08 GiB. The workload set holds five at once.
   Bench1, bench2, bench6, bench7, bench8, which is 35.4 GiB before a single
   quantized store or graph. Only `bench2` ever receives W11's appends; the
   other four are over-allocated by 1.4 GiB each.

   The recall sweeps are what force the co-residency: §7.2 runs them after all
   rows, and they need bench2, bench6, bench7 and bench8 alive together. So
   there are two candidate fixes, and they are not equivalent:

   (a) Size each collection to its own contents. Saves ~5.6 GiB and is a
       narrow change, but it does not alter the shape, five ~1M x 1536
       collections still co-reside, and a larger corpus fails again.
   (b) Interleave sweep-and-drop per collection instead of sweeping at the end.
       Peak residency becomes two collections rather than five. This changes
       §7.2's ordering, which exists so that the sweeps see the collections the
       rows measured, so it needs care rather than a quick edit.

   Undecided pending that care. What is *not* in question is that the tier
   needs one of them or a larger machine; it is not a tuning problem.

   One measurement worth keeping from the attempt: at d=1536 a quiet 990,000
   point bulk build took 250-348 s, against 15-45 s for the same count at
   d=128. §6.5's "26 s for 1M" describes neither, and the figure should be
   re-derived per dimension rather than quoted as a constant. Corrected at both
   sites in `collection.zig`.

8. **W11-steady runs before W11, not after, and that is the whole design.**

   Added on 2026-08-21 ("Twelve items: what the numbers claim, and what the
   harness lets them claim") to measure writes that do *not* provoke a
   rebuild, it was ordered after W11 and measured the opposite. W11 leaves ~9%
   of `bench2` pending, the points that land during its own rebuild, 99,400
   of 1,100,600 on sift1m, just under the 10% that would re-trigger.
   W11-steady's 5% crossed that with 11,100 of its own writes, provoked a
   second 1.21M rebuild that never published inside the row, and read 0.39x:
   worse than W11's 0.47x. A row named "below the rebuild threshold" measured
   a rebuild.

   Ordered first, `bench2` is exactly what W2 built: `graph.count` covers every
   point, nothing is pending, and 5% of the corpus stays under `rebuild_ratio`
   on its own. W11 then appends its 20% on top and crosses as it always did,
   sooner by this row's 5%, which is if anything more like a collection that
   has been written to before. The offsets follow the order, so the two id
   ranges abut and the preallocation ends exactly where the last append does.

   This costs nothing: no new collection, no second upload, no change to
   `required_capacity`, and the harness stamp is unchanged, so the runs already
   measured stay comparable.

---

## §6.5's visited set stays the generation-stamped array, measured

§6.5 specifies "a generation-stamped `u32` array, sized to point count ... 4 MB
per worker at 1M points" and asks for it to be measured against "a bitmap plus
dirty list, which is smaller but requires clearing". §11's open question 3 puts
it as "at what point count does the 4 MB/worker footprint start hurting?".
Both were implemented behind one interface and only one was ever reachable.

`-Dvisited=generation|bitmap` selects at comptime, so the traversal's inner loop
carries no branch it did not have before, and the arm is recorded in the banner,
in `--probe`, on every row and in `BUILD_KEYS`: two binaries that answer
identically and move different amounts of memory are exactly the case that
record exists for.

**Measured 2026-09-22**, sift1m at 1M points, three alternated passes per arm on
a gated host, every pass carrying its arm:

| row | generation | bitmap | ratio |
|---|--:|--:|--:|
| W4 | 22,114 | 22,464 | 1.016x |
| W10-ef128 | 20,142 | 20,458 | 1.016x |

The band those must clear is 5.1% to 8.9% (`regression.noise_band` at the
measured spreads, two arms), so this is **no measured difference**, and the
default does not move. W6-ef128 drifted monotonically in both arms, -13% and
-23%, so `aggregate.py` refuses to band it and it is not read here.

**Why it does not move is the more useful half**, from a counter pass on each
arm: the bitmap is 21x smaller and cuts DRAM traffic by **0.9%**, 787 KiB per
query against 795. It does cut dTLB walks 18% (2,350 against 2,853) and lift IPC
from ~1.05 to ~1.12, which is worth about 1% of cycles and disappears into the
noise.

So the visited set is not where the walk's memory traffic goes. A traffic
decomposition of `rel-0921` put 367 KiB per query in "stamps, lists and heap"
and the stamps are ~7 KiB of it; the rest is the neighbour lists and the rows of
candidates that are scored and discarded. Anyone returning to this should start
there and not here.

The flag stays. It is cheap, it is tested, and it is the instrument that will
answer the same question at a scale where the footprint might matter.

---

## Live insertion is built, measured, and off by default

findings 31 argued that W11's ceiling is the pending tail scan, which costs every
query ~3 ms for as long as a rebuild takes, and that the fix is to insert
appended points into the live graph. `-Dlive-insert` does that (`build.insertLive`,
`collection.Bounded`). Measured 2026-09-22 on a quiet gated host, the trade is
sharper and stranger than that entry expected.

**Search during writes gets ten times faster.** W11's server-side p50 falls from
**3,307 µs to 329 µs**. The tail scan disappears exactly as predicted.

**Ingest collapses.** Each point pays a single-threaded HNSW insertion under the
collection's write lock, where the bulk path builds the whole graph in parallel
afterwards. W11's throttled append fell 3,300 to 2,426 points/s, and an
*unthrottled* 200,000-point upload **timed out after 40,700 points** against a
bulk rate of ~950,000 points/s. That is the number that decides the default.

**W11's headline qps reads 0.33x and that is an artefact.** The row's wall clock
is set by the append, not by the queries: 50,000 searches finish long before
200,000 appends do, and the engine sits at 1.19 cores through it. A row whose
duration is the writer's cannot report the reader's rate.

**The graph is not worse.** Two collections of exactly sift1m's 1M points, one
built in a single pass and one with its last 50,000 inserted live, scored
against the shipped ground truth at `ef` 128: recall@10 **0.9870 against
0.9866**, CIs [0.9810, 0.9911] and [0.9805, 0.9908], MRDE 3.04e-4 against
3.00e-4, and recall@1 marginally *higher* incrementally. Whatever incremental
insertion costs, it is not graph quality.

So the default is **off**, because bulk load is the common path and it would
stall there. The flag stays because the split is a workload property rather than
a defect: a collection taking a trickle of writes would get ten times better
search latency during them at no cost in recall, and a collection being
bulk-loaded must not have it. Turning it on by default would need the insertion
moved off the write path, which is a different piece of work.

Two things it must never do, and does not: a quantized collection opts out
entirely, because a live-inserted point is reachable in the graph while the
quantizer encoded only what the build covered, so stage 1 would have no code to
score it by (the differential test against the exact scan returned a stale point
as the nearest). And every reader bounds its traversal by its own snapshot, or a
node lands in both the traversal and the tail scan and the client sees it twice.

---

## Gathering exact queries is not the fix for W9, measured

findings 45 reads W9's concurrency scaling (strawmANN 1.51x from `-p 1` to
`-p 8` against Qdrant's 2.22x) as Qdrant "reading the corpus less than once per
query", and proposes gathering concurrent exact queries into one pass of the
arena. `exact_scan.bruteForceRangeMulti` and `batch.runGatheredExact` do that
*within a request*; the open item was to do it *across* requests, which needs a
scheduler change.

Measured 2026-09-22 before building it, using the batch path as the proxy: a
batched exact request already takes one arena pass for the whole batch, so
batches of 8 are what a perfect cross-request gather would achieve.

| | queries in flight | passes per 8 queries | qps |
|---|--:|--:|--:|
| `-p 8`, one query per request | 8 | 8, on 8 workers | 191.8 |
| `-p 1`, batches of 8 | 8 | 1, on 1 worker | **66.4** |
| `-p 8`, batches of 8 | 64 | 8, on 8 workers | **467.6** |

**The middle row is the experiment.** A cross-request gather at W9's own
concurrency collects the 8 queries in flight into one pass on one worker, and
that is 66.4 qps against the 191.8 the same 8 queries reach today: three times
worse. Eight workers each streaming the same 512 MB at the same time already
share the lines, so the arena is not being read eight times in any sense the
memory system cares about. `191.8 x 614.4 MB` is 118 GB/s of implied traffic
against a 73 GB/s bus, which is the amortisation findings 45 attributed to
Qdrant alone, happening here too.

Gathering wins only where in-flight queries greatly exceed workers, which is the
bottom row: 64 in flight, gathered eight ways, 2.44x the baseline. That is a
real result for a client that batches, and the intra-request gather already
serves it. It is not a reason to change the scheduler for W9, whose `-p 8` is
the case the change would make worse.

So the cross-request gather is dropped rather than deferred. What remains true
from findings 45 is narrower than it looked: the exact path is bandwidth-bound,
and the lever is reading less per query, which batching achieves when the client
offers batches and a scheduler cannot conjure.

---

## Intra-query parallelism is not worth §6.3's discipline, measured

findings 50 profiled W3's unsaturated cost (972k cycles per query at `-p 1`
against 650k saturated) and found unhidden memory latency rather than a wake
cost: 6.5% kernel against 5.3%, `Probe.prefetch` 17.1% of samples against 9.9%.
The lever it named was intra-query parallelism, expanding one query's frontier
across workers so its misses overlap. That means giving up §6.3's
one-thread-per-core pinning for the single-query case, which is the discipline
that holds every other row's tail (findings 36, 41: zero migrations against
Qdrant's tens of thousands, and W4-sat90 p99 1.47 ms against 4.02 ms).

Measured 2026-09-22 before building it. The same row at rising concurrency, on
the theory that concurrency buys for free the overlap intra-query parallelism
would buy with threads:

| | qps | cycles/query (whole engine) | server p50 |
|---|--:|--:|--:|
| `-p 1` | 1,323 | 1,310,640 | 640 µs |
| `-p 2` | 3,392 | 1,012,563 | 480 µs |
| `-p 4` | 8,093 | 862,530 | **398 µs** |
| `-p 8` | 15,023 | 913,887 | 438 µs |
| `-p 16` | 16,208 | 905,231 | 893 µs |

**A single query's own latency falls 38% as others arrive**, bottoming at 398 µs
before queueing takes over. That floor is what the traversal costs when the
memory system is well used, and it is the ceiling any amount of overlap can
reach. Qdrant's W3 is 411 µs.

So the arithmetic against the change is: the next-candidate prefetch already
took W3's server p50 from 488 to 459 µs, the floor is ~398 µs, and the remaining
headroom is therefore about 60 µs, 13% of one row. Against that, the discipline
being given up is worth 2.7x on W4-sat90's p99 across every row. The trade is
not close, and intra-query parallelism is dropped rather than deferred.

*Caveat on the table.* `cycles/query` here is the whole engine process over the
row's queries, so idle workers are in it and the absolute figures are not the
harness's per-row counters; the shape and the server-side p50s are what this
reads. And part of the fall from `-p 1` to `-p 4` is inter-query cache sharing
rather than intra-query overlap, which a threaded single query would not get.
Both caveats push the same way: the real headroom is at most the 60 µs above.

## findings 34's per-build draw is the upload, not the builder

Every published run measured strawmANN's graphs disagreeing with each other by
more than the two engines differ. rel-0921's three passes read recall@10 at
`ef` 512 of 0.99957 / 0.99789 / 0.99796, a spread of **0.00168** against
Qdrant's **0.00004**; rel-0908's read 0.00320 against 0.00006. findings 34
named `buildParallel`'s thread interleaving, because `linkBack` re-prunes in
arrival order and the graph is legitimately a draw. It named the wrong thing.

Measured 2026-09-22 with `zig build graph-diff`, which builds one corpus N
times in one process and scores each build against its own exact ground truth.
SIFT1M, `m=16 ef_construct=100`, recall@10 over all 10,000 held-out queries,
five builds per row, spread across the five:

| how the corpus was inserted | threads | ef 128 | ef 256 | ef 512 |
|---|--:|--:|--:|--:|
| file order | 24 | 0.00011 | 0.00003 | 0.00002 |
| file order | 8 | 0.00004 | 0.00002 | **0.00000** |
| arrival reordered, per point | 24 | 0.00062 | 0.00033 | 0.00021 |
| arrival reordered, batches of 100 | 8 | 0.00026 | 0.00048 | 0.00024 |

**The pruning race is worth 0.00002.** Five builds in file order at 8 threads
returned 0.99955 five times. That is below Qdrant's own 0.00004 and eighty
times below what the published runs show, at the thread count the server uses
and at the one that races hardest. Reordering *arrival* is what moves it, and
it also costs 0.0007 of recall outright.

### Why arrival order is not a detail

`ids.IdSpace.reserve` hands out internal offsets from a monotone counter as
points arrive. `hnsw.assignLevel` is a pure function of the offset. W2 uploads
with `-b 100 -t 8 -p 8`. So which vector becomes node 7 is decided by eight
racing streams, and with it that point's level, the membership of every upper
layer, and the entry point. Two uploads of one corpus are two different graphs
before the builder has pruned anything.

`graph-diff` says how different. Two builds in file order share 99.7% of their
level-0 edges, agree about the entry point, and differ by a handful of edges
above level 1 (four of 4,048 at level 3, none at all in some pairs). Two builds
under reordered arrival share **35.8%** of level-0 edges, agree about *no*
upper-level row, and pick different entry points, with 11.7% of points sitting
at a different level.

### The measurement that settles it

`bench/harness/upload_order_ab.py` (removed once this settled; it is in the
history), the real engine and the real upload, three passes per arm, changing
one flag:

| arm | ef 128 | ef 256 | ef 512 |
|---|--:|--:|--:|
| `-t 8 -p 8`, as every published run uploads | 0.00111 | 0.00114 | **0.00120** |
| `-t 1 -p 1`, one stream | 0.00003 | 0.00001 | **0.00000** |

The serial arm returned 0.99955 at `ef` 512 in all three passes, which is the
same figure the in-process file-order builds returned, and is more reproducible
than Qdrant. The concurrent arm reproduced the published behaviour, including
its shape: two passes at 0.99958 and 0.99955 and one bad draw at 0.99838. That
bimodality is what rel-0921 (0.99957, 0.99789, 0.99796) and rel-0908 (0.99951,
0.99951, 0.99631) both show, and it is why a single pass could report either
engine ahead at high recall.

The isolated arm still fell short of the published 0.00168, and the missing
piece is the rest of the run. W1 ingests `bench1` with `--skip-wait-index`, so
the server is still building that graph on its eight workers when W2 creates
`bench2` and uploads it. Adding exactly that to the A/B, three more passes:

| arm | ef 128 | ef 256 | ef 512 |
|---|--:|--:|--:|
| concurrent, `bench2` alone | 0.00111 | 0.00114 | 0.00120 |
| concurrent, `bench1` building alongside | 0.00208 | 0.00224 | **0.00227** |

which is the published magnitude (0.00180 and 0.00168 in rel-0921, 0.00330 and
0.00320 in rel-0908), with the same shape again: 0.99949, 0.99956, 0.99729.
Competing for the workers does not change *what* varies, it widens it.

The spread is also flat across `ef` in both the published runs and the
concurrent arm, which is the tell that was there all along: a graph that is
merely *worse built* loses less as the search widens, and these do not.

### Which half of "arrival order" does the damage

A reordered arrival changes two things at once: the level each point is drawn
into, because `assignLevel` is keyed on the offset, and the sequence the points
are linked in. `BuildOptions.level_keys` separates them, drawing the level from the
point instead. Five builds, the same five arrival orders in both columns, so
this is paired:

| build | level from the arrival slot | level from the point |
|--:|--:|--:|
| 0 | 0.99883 | 0.99883 |
| 1 | 0.99888 | 0.99883 |
| 2 | 0.99895 | 0.99893 |
| 3 | 0.99881 | 0.99884 |
| 4 | 0.99871 | 0.99870 |
| spread | 0.00024 | 0.00023 |

**Nothing.** Stabilising the level assignment leaves both the spread and the
level of recall exactly where they were, and both stay 0.0007 below what file
order returns, despite the level draw being the part of this that looks most
like a bug.

The obvious next candidate is the other half, the sequence, and
`BuildOptions.insert_order` tests it the same way: link the points in vector order
whatever order they arrived in. **It is worse.** Five
builds, batch-100 arrival, `ef` 512:

| | recall | spread |
|---|--:|--:|
| arrival order, arrival levels | 0.99871 to 0.99895 | 0.00024 |
| arrival order, point levels | 0.99870 to 0.99893 | 0.00023 |
| vector order, arrival levels | 0.99634 to 0.99880 | **0.00246** |
| vector order, point levels | 0.99646 to 0.99665 | 0.00019 |
| file order (both, by construction) | 0.99955 | 0.00000 |

Fixing the sequence alone multiplies the spread tenfold. Fixing both together is
tight again, and 0.0029 *below* the file-order build it was meant to reproduce,
where the only remaining difference is which points sit at which level.

### The level draw is worth more than the whole published spread

The cleanest arm says it alone. File order, one insertion sequence, three
builds, changing nothing but the hash the level is drawn from (the node id as
four bytes, against the same number as eight):

| level drawn from | ef 128 | ef 512 |
|---|--:|--:|
| `assignLevel(node)` | 0.98870 / 0.98873 / 0.98874 | 0.99955 x3 |
| `assignLevelKey(node)` | 0.98665 / 0.98667 / 0.98665 | 0.99727 / 0.99726 / 0.99727 |

Each is reproducible to 0.00002 and they are **0.0023 apart** at `ef` 512, which
is larger than the 0.00168 this entry is about. Two equally valid pseudo-random
level assignments over one corpus, in one insertion order, build graphs that
differ by more than the published pass-to-pass draw.

### The seed, re-measured

A four-seed table first recorded here (0.99955, 0.99955, 0.99739, 0.99794 at
`ef` 512, spanning 0.00216) **did not reproduce**. `graph-diff --seeds`, one run
and one ground truth per row, 2026-09-23, file order, recall@10 at `ef` 512 over
all 10,000 queries:

| level drawn from | threads | `0x57ea3111` | `0x1` | `0x2` | `0x3` |
|---|--:|--:|--:|--:|--:|
| `assignLevel(node)`, what the engine uses | 24 | 0.99954 | 0.99954 | 0.99954 | 0.99952 |
| `assignLevel(node)` | 8 | 0.99955 | | 0.99955 | |
| `assignLevelKey(node)`, the instrument | 24 | 0.99726 | 0.99846 | 0.99953 | 0.99958 |

Under the engine's own draw, six builds at four seeds sit within 0.00003: the
seed is not a measurable source of uncertainty in a published recall figure,
and §8.7 records it as provenance and nothing more. Under the keyed draw the
same four seeds span 0.00232, and `0x57ea3111` there is the 0.99727 of the table
above. Which configuration produced the original table is not recoverable; it
matches neither.

The keyed sensitivity is real and unexplained, and `--per-query` and
`--oracle-entry` narrow it. The worst keyed build loses 236 neighbours over 94
queries, 19 of which lose four or more: regions, not scattered misses. Seeds
lose different queries (the bad builds' losses overlap 0.03 to 0.14). Searching
level 0 from each query's true nearest neighbour recovers about 27% of the
worst build's extra misses, so most of the loss is in level 0 itself rather
than in the descent. The likely mechanism, not yet shown, is that a poor
upper-level assignment steers the construction's own searches and leaves some
level-0 neighbourhoods under-linked. It matters before anything keys levels on
external ids; nothing in the engine does.

That is where this stops, because it changes the question. The upload's arrival
order is demonstrated as *what varies between passes*, the serial arm being
exactly reproducible and the concurrent one not; but neither of its halves is
separately fixable. Stabilising the levels changes nothing, stabilising the
sequence makes it worse, and stabilising both lands on a different and worse
graph than file order builds. `assignLevelKey`, `BuildOptions.level_keys` and
`BuildOptions.insert_order` stay as the instruments that measured this; nothing in the
engine sets any of them.

### What this does not say

Nothing here exonerates the pruning race as a source of *some* variation, only
as the source of this one. It is measurable, at 0.00002, and it is eighty times
too small to be what the reports carried. Unreachable nodes were already
eliminated at two hundred times too small (findings 34, `repairUnreachable`),
and both eliminations have the same shape: a real effect of the right kind and
the wrong magnitude.

The remaining candidates from findings 34's list are retired with it. A
deterministic insertion order and refusing to prune a last in-edge were both
answers to a question whose premise was wrong.

### Closed as a property, 2026-09-23

findings 34 left the open list with the mechanism known and the sensitivity
behind it not explained. What is accepted:

- **The pass-to-pass spread is a measured property of concurrent ingest.** An
  upload over `-t 8 -p 8` gives strawmANN a different graph each pass, worth
  0.0017 to 0.0033 of recall@10 at `ef` 512 against Qdrant's 0.00004, and every
  page reports it per build (the recall section's build spread). It is not
  removed in the harness because the only harness fix, a serial upload of
  `bench2`, changes W2: that upload is the row's time-to-Green, and Qdrant
  indexes during ingest, so it would move more.
- **The keyed level draw is fragile and unused.** `assignLevelKey` spans 0.99726
  to 0.99958 over four seeds where the engine's `assignLevel` spans 0.00003
  over six builds. Nothing in the engine sets `level_keys`, so no published
  number goes through it, and the open list ranks by what a wrong number costs.

The two are linked, and that is what would reopen it. An order-independent
build, linking in external-id order (`insert_order`) with levels drawn from the
key (`level_keys`), is the engine-side fix for the spread; it measured 0.0029
worse, at the default seed, which under the keyed draw is the bad mode. So the
spread's fix runs through the keyed draw's fragility, and choosing a keyed seed
that happens to score well would be selecting on the outcome. The first
measurement if this is picked up again: that build over several keyed seeds,
`graph-diff --shuffle 100 --stable-levels --stable-order --seeds ...`, and how
often it reaches file order's 0.9995.

---

## The d=1536 recall deficit was the differ's segment count, measured 2026-09-24

`sm/qd-dbp1m-perf-0924`: dbpedia-openai-1m, three interleaved passes,
`equal-work`, `--oversampling-policy matched`, `--perf`, Qdrant `878843e6e`
(release, sha256 `dbeb0f73dea2d371`), strawmANN `288b353`, bfb at the pin
`fc6632e5` from a worktree. Gate `pass` on every arm, no contaminated row, T4,
and **T3 passed**: strawmANN recall@10 0.9665 [0.9628, 0.9699] against
Qdrant's 0.9691 [0.9655, 0.9723]. The first licensed comparison at the
headline tier, and `docs/comparison-dbpedia-openai-1m.md` was written from it.

### What moved, and what did not

Findings 37 read the 2026-08-26 T3 failure as "at d=1536 and 1M points
strawmANN simply retrieves less well", findings 39 put the segment confound at
"a minority of the 0.0135 gap", and the 2026-09-03 re-run with
`--max-segment-size` on the rows failed again at 0.0164 and was recorded as a
clean statement about the engine. All three readings were wrong in the same
way: they were about the differ's collection, and `--max-segment-size` never
reached it. The rows' own sweeps, which did run at one graph in both runs, say
the two engines were never apart:

| recall@10 on `bench2` | ef 32 | 64 | 128 | 256 | 512 |
|---|--:|--:|--:|--:|--:|
| strawmANN, rel-0903 | 0.8918 | 0.9395 | 0.9666 | 0.9809 | 0.9894 |
| strawmANN, perf-0924 | 0.8910 | 0.9395 | 0.9664 | 0.9810 | 0.9892 |
| Qdrant, rel-0903 | 0.8943 | 0.9440 | 0.9692 | 0.9826 | 0.9902 |
| Qdrant, perf-0924 | 0.8942 | 0.9425 | 0.9683 | 0.9818 | 0.9899 |

Within 0.003 at every `ef`, in both runs. What differed between the two runs
is only the differ's Qdrant: 0.9831 on 2026-09-03, built by
`recreate_collection_hnsw` at Qdrant's default segment count, which at this
size is four populated graphs and findings 33's recall bonus; 0.9691 on
2026-09-24 with `default_segment_number` pinned to 1 at the server, where it
lands on the row collection's own curve. The Qdrant binary changed between the
runs and is not the cause: every Qdrant fp32 search row is within 2% of
rel-0903, and its row-collection sweep moved by 0.0009.

So the segment count was not a minority of the gap. It was the gap, in the one
collection the flag did not govern, and the "engine question" the open list
carried for three weeks was a question about a control that measured two
different things on the two sides.

### What it licenses

At matched recall strawmANN serves 1.29x to 1.40x Qdrant's rate across
recall@10 0.894 to 0.989, widening to 1.05x to 1.63x over the recall
intervals. At equal `ef`: W3 1.73x, W4 1.38x, W5 2.68x, W13 1.15x; W9 0.80x
and W12-sel1 0.73x are the licensed losses. The decomposition puts W4's 1.38x
at 0.85x less work per query times 1.61x cores busy, so at saturation the
headline tier is an occupancy result, as sift1m's is.

Under `matched`, W6 is licensed at 1.29x for the first time (Qdrant's SQ8
recall 0.9666 against 0.9640, from 0.880 at `defaults`). W7 and W8 are not:
Qdrant's binary-quantized recall is flat in `ef`, so one oversampling for both
engines is not a matched pool there. `backlog.md` carries it.

### Two things the previous page said that this one retires

The 2026-09-03 page refused the matched-recall table because strawmANN's
W10-ef128 and ef256 had drifted 25 and 27% across passes, a spread of 11 to
16% on the engine that holds 0.5% on sift1m. It did not reproduce: the same
rows fold at 0.06% and 0.19% here, and their medians equal the 2026-09-03
first pass. Whatever moved that night was not the engine.

And the unlicensed 2026-08-27 page at labels `strawmann`/`qdrant` is retired
from `docs/reports/`, as its own description said a licensed run would do.

### What the run cost

10 h 36 min wall clock from launch to report, 18:34 to 05:11: six arms of 91
to 99 minutes, a 51-minute differ, 11 seconds of render. The pre-run estimate
said the passes would end at 01:13 and they ended at 04:20, because it priced
them from rel-0903's 32 rows and the table now has 43. Two things had to be
fixed before the launch and neither was the harness: the bfb checkout next
door had moved five commits past the pin, so the pin was built in a worktree
(`git worktree add --detach ~/.cache/strawmann/bfb-pinned fc6632e5`) and
passed as `$BFB`; and the first launch's night directory had to be moved aside
before the second, which `nightrun.py` refuses to share by design.

---

## The SQ8 score offset is the quantile rule, measured 2026-09-24

T4 on dbpedia-openai-1m reads `sq8/strawmann |Δscore| p50=4.866e-1` against
the fp64 oracle, `p99 5.107e-1`, and has since the 100K tier (`4.855e-1`);
Qdrant's SQ8 reads `1.943e-3` on the same queries. The differ takes both with
`rescore=false` ("with it on we would measure the rescorer, not the
encoding"), so the number is the quantized score itself. A distribution that
tight around one value is a constant, not noise, and the first suspicion was
a dropped term in `SymmetricQuery.dot`'s reconstruction identity.

It is not. Reimplementing strawmANN's rule in numpy on 50,000 base vectors and
500 queries reproduces the offset from the data alone: `lo=-0.0500 hi=+0.0489`,
and the full reconstruction `Σ(lo+α·a)(lo+α·b)` sits **0.4876** below the
fp32 cosine at the median of the true top-10, `p99 0.5088`. The kernel is
computing exactly what it was asked to.

### The data has a dimension every vector shares

OpenAI `text-embedding-ada-002` is anisotropic. Per dimension over 50,000
normalised vectors:

| dim | mean | std | min | max |
|--:|--:|--:|--:|--:|
| 194 | -0.6402 | 0.0127 | -0.680 | +0.074 |
| 954 | +0.1956 | 0.0135 | -0.000 | +0.252 |
| 1120 | -0.1609 | 0.0059 | -0.186 | +0.076 |
| 1246 | -0.0940 | 0.0169 | -0.149 | +0.074 |

Those three leading dimensions carry a median **0.4755** of a median top-10
dot of 0.8128. Each is one dimension in 1,536, 0.065% of the pooled values,
and `scalar.train` clips the lowest and highest 0.5% of *values*. So every
vector's component 194 encodes as code 0 and decodes as -0.050, every pair
loses about 0.41 there, the two others lose the rest, and the sum is the
0.4876. The offset is nearly constant because the clipped components nearly
are, which is also why ranking survives it and recall does not move.

### The same knob means two things

bfb sends `ScalarQuantization { quantile: 0.99 }` to both engines. Qdrant's
`find_quantile_interval` cuts `⌊vectors·(1-q)/2⌋` values per end, 25 of a
5,000-vector sample's 7.7 million values, then takes min and max of the rest,
so its bounds are effectively the range: `lo=-0.67`, and the dimension is
kept. strawmANN's `train` reads the same 0.99 as the order statistics at 0.5%
and 99.5% of the pooled sample, `scalar.zig`'s docstring says so and calls the
result "tighter on heavy-tailed data". Tighter it is; on tails that are whole
dimensions rather than stray outliers, tighter means gone.

Simulated with strawmANN's encoder under each rule, 50,000 vectors, true
top-10 of 500 queries:

| bounds | lo / hi | α | median \|Δ\| | stage-1 top-10 ∩ true top-10 | true top-10 inside stage-1 top-128 |
|---|---|--:|--:|--:|--:|
| strawmANN, 0.5% of values | -0.050 / +0.049 | 3.9e-4 | 0.4876 | 0.810 | 1.0000 |
| strawmANN's rule at 0.9999 | -0.658 / +0.218 | 3.4e-3 | 0.0011 | 0.941 | 1.0000 |
| Qdrant's rule at 0.99 | -0.668 / +0.231 | 3.5e-3 | 0.0010 | 0.947 | 1.0000 |
| min / max | -0.673 / +0.234 | 3.6e-3 | 0.0010 | 0.949 | 1.0000 |

The differ's own figures agree with the first and third rows: 38% of
strawmANN's stage-1 ids not in the fp32 top-10 against Qdrant's 21%, Kendall τ
0.66 against 0.79. On sift1m, where no dimension dominates, the same
substitution moves the stage-1 overlap from 0.972 to 0.985, so the rule is
not buying anything there either.

### What it costs, and what it does not

- Recall is untouched: `rescore` defaults on, the walk's `ef` candidates all
  land in fp32 (decisions §5), and the true top-10 is inside the stage-1
  top-128 under every rule above. W6's licensed 1.29x stands.
- The score a client receives with `rescore=false` is off by 0.49 on this
  data. Qdrant's is off by 0.002. The T4 tier passes on dominance, which
  holds; it does not bound the value.
- The `ef`-sized rescore pool, which strawmANN's SQ8 pays for in DRAM (3.3 MB
  per query against Qdrant's 0.5 MB, W6 counters), is doing the work the
  bounds undo: a stage 1 that orders at 0.947 needs less of it than one at
  0.810. How much less is a measurement, not a deduction.

### Changed, 2026-09-25

The fix is a semantics choice, not a kernel change: `quantile` is now read as
Qdrant reads it, so the same request builds the same bounds on both engines
and the comparison is of encoders rather than of two meanings of one word.
`scalar.train` ports `find_quantile_interval` (`lib/quantization/src/
quantile.rs`, read at `cca901aae`) to the digit: the cut is
`(vectors as f32 · (1 − q) / 2) as usize`, so 5,000 vectors at 0.99 cut 24
rather than the 25 above (`1 − 0.99` is 0.00999999 in f32); it is at least 1;
the bounds are the range strictly inside `(s[cut], s[len − cut])`; and under
127 vectors or at `q ≥ 1` there is no interval and the bounds are the range.

Considered and not taken: keeping the rule and documenting it (T4 keeps a
0.49 offset and the knob keeps two meanings, and the rule costs overlap on
sift1m too, 0.972 against 0.985), and per-dimension bounds (the best fidelity,
but a different encoder from Qdrant's by design, and it breaks the single-`lo`
identity `SymmetricQuery.dot` reconstructs with).

Two tests hold it: the cut indices against Qdrant's arithmetic, and a
dimension every vector shares surviving training; both fail on the old rule.
What it does to the rows is the next pair's to say, on both corpora: T4's
`|Δscore|` should fall to about 0.001 and the stage-1 overlap rise, recall
should not move (rescore stays on), and W6's throughput may move either way,
since the walk navigates on the codes. `backlog.md` item 1 carries that.

## W11's write rate is the row, and the search is sized to it, decided 2026-09-25

The two mixed rows search `bench2` while synthetic points append to it. The
volume is fixed by construction (W11-steady 5% of the corpus, below
`rebuild_ratio`; W11 20%, above it). What the throttle sets is the rate, and
the rate is what a reader takes the row to mean: "search while 2,000
points/s land" is a different row from "while 200 land".

### What went wrong

At d=1536 a 50,000-query search outlived sift1m's 25 s and 60 s appends, the
writer covered 12 to 23% of it, and both rows were refused. 0a3de76 read each
span off the previous pair's slower search instead. The search is faster
against a slower writer, so the span fed on itself: 0924 appended at 2,000
and 3,300 points/s, 0925 at 200 and 500, and the 0925 rows would have given
the next pair about 1,100 and 300. W11-steady moved +803% on strawmANN and
+224% on Qdrant with the same engines, and nothing in the stamp said so,
because the spans were recorded as provenance and not hashed.

### Options

- **Fix the rate, size the search** (taken). The spans are the constants
  again, which at 1M make 1,900 and 3,300 points/s, and the search length
  moves instead. The rate never moves, so the search speed the next pair
  reads is the one it will meet, and `-n` converges.
- Fix a span per corpus in `datasets.json`. No feedback, but at d=1536 the
  span has to be 300 s or more to cover a 50,000-query search, which puts the
  rate back at 0925's.
- Keep the feedback and only ever raise the span. The rate still drifts down
  a step per night.

### What it is

- `workloads.W11_STEADY_QUERIES` and `W11_QUERIES`, `QUERIES` by default,
  are each mixed row's `-n`.
- `fullrun.resolve_w11_queries` sizes them from the newest pair of the family
  measured at today's rate (`w11_append_rate`, or for a run before it,
  rebuilt from its spans and volumes): the slower engine's queries inside the
  append, over 1.25. Where that pair's writer finished first, its qps averages
  in a faster quiet tail, so the estimate is the smaller of rate times append
  and the covered share of its queries: a search that overruns shrinks the
  next by the margin until it fits. Capped at `QUERIES` (sift1m is unchanged)
  and floored at `MIN_ROW_S` on the faster engine.
- `w11_append_rate` is in `STAMP_KEYS`, and in `STAMP_KEYS_SINCE` so the
  pages measured before it keep their ratios. The next pair is STALE against
  0925 by design.

For the next dbpedia-openai-1m pair: 4,840 and 6,965 queries, about 20 s and
48 s at 0924's slower engine, inside a 26 s and 60 s append. The row waits for its appender, so the
six arms' mixed rows take about 520 s against 0925's 2,262 s. The first night reads 0924, whose
under-write speed is an estimate; its `write overlap` is the check.

## Peak memory is read before the concurrent writes, decided 2026-09-25

The 0925 summary quoted Qdrant's peak memory at 68.1 GiB, on a host with
54.6 GiB of RAM and no memory pressure (PSI 0.0 s on every row). The figure
is `VmHWM`, the process's high-water mark, and at cached placement nearly all
of it is mapped vector files (Qdrant's own anonymous memory never passed 3.4
GiB, strawmANN's 4.3). RSS counts a file page once per mapping, and while W11
made Qdrant rewrite its segments it mapped old and new files together. The
peak was set there, and moved 82% between two runs of one binary on a harness
change alone (0924 37.5 GiB, 0925 68.1). sift1m's page had the same defect:
Qdrant 21.2 GiB across every row, 5.8 GiB before W11.

Taken: the summary tile, the storage card, and `compare.py`'s peak RSS row
read the rows before the concurrent writers (`procstat.settled_rows`), the
same rule the storage level has followed since findings 53, and the tile
names each engine's anonymous peak beside it. The appendix's full storage
table keeps the peak the process reached and says what it was before the
writers. That reverses "a peak during a rewrite is still a peak the engine
reached": a peak counted twice was never memory the machine held.

At 0925 the tile now reads strawmANN 37.8 GiB against Qdrant 29.4 GiB, which
is the honest direction: strawmANN keeps more of its arena mapped. Not taken:
reading the engine cgroup's `memory.peak`, which RAM bounds by construction.
It needs new plumbing and applies only to runs measured after it, and it is
the next step if the tile should be a physical figure rather than a mapped
one.

The written-to-disk tile follows the same rule, for a different reason. Its
bytes are real, but the writer rows' share is set by the harness's write
rate, not by the engine's ingest: Qdrant's W11-steady wrote 24.4 GiB at 2,000
points/s on 0924 and 88.8 GiB at 200 on 0925, rewriting its one segment each
time the optimizer caught up. So the tile and the storage card sum the rows
before the writers (0925: strawmANN 29.5 GiB, Qdrant 133.9) and say what the
writers added (1.4 and 125.4 GiB), and the full table and `compare.py` keep
the whole run's total.

## Index builds run below the search workers, as Qdrant's do, decided 2026-09-25

On 0925's W11 strawmANN served 102 q/s against Qdrant's 216, with 1,568 s of
run-queue wait and 528,701 involuntary context switches over the row. The
append provoked two extending builds (99,200 and 109,600 points into the
existing graph, 103 s and 120 s, under 1,000 inserts a second), each on eight
threads at the search workers' own priority on the same eight CPUs, so the
scheduler split the cores between building and serving.

Qdrant does not. Every HNSW build thread calls
`common::cpu::linux_low_thread_priority` (nice 10, `hnsw/build.rs`), and its
default optimizer budget keeps one CPU unallocated below 33 CPUs. Taken:
strawmANN's background build task lowers itself to nice 10 before it spawns
its pool (`threads.lowerThreadPriority`), and on Linux the pool inherits
it. A unit test holds the inheritance and that the spawning thread is
untouched; on a live 200,000-point build the five build threads read nice 10
and the six others 0. The initial bulk build has nothing to compete with, so
W2 should not move.

Not taken: capping an extending build's threads while queries are in flight,
which frees cores deterministically but is a policy Qdrant does not have and a
count to tune; and leaving it, which charges strawmANN for a scheduling choice
the comparison target makes the other way.

The cost it can carry: a build that yields finishes later, and until it does
every query scans the pending tail exhaustively (findings 8), so W11 could
lose on the tail what it gains on the run queue. The next pair measures the
net, under the W11 rows that were also changed today (fixed rate, sized
search), so its run-queue wait is not 0925's to compare with directly.

## A third quantized experiment: rescore pools matched to `ef`, decided 2026-09-25

`matched` sends `--quantization-oversampling 2` to rows that name none, which
takes Qdrant's SQ8 pool from 10 to 20 of a 128-node walk and recovers about
90% of the recall gap (findings 42). It cannot do the same for binary or PQ:
W7 names its own 4 and is left alone, W8 gets 2, and Qdrant's pools of 40 and
20 cap its recall@10 at 0.907 (binary) and 0.962 (PQ) whatever `ef` is, while
strawmANN's `ef`-sized pool reaches 0.986 and 0.989. So W7 and W8 stay
refused under every policy there was.

Options: `ef` sweeps on `bench7` and `bench8`, joined to the recall sweeps that
already exist, would give a matched-recall table only where the curves
overlap, which for binary ends at 0.907. Taken instead: a policy `pool` that
sends `ef / limit` on every quantized search row, replacing a row's own value,
so Qdrant takes `limit x oversampling = ef` candidates from its walk, which is
strawmANN's `max(asked, ef)` already. The engines then rescore the same number
of candidates at every row, and findings 42 measured the pool as the whole
gap on SQ8, so W6, W7 and W8 should reach equal recall per row with no extra
rows.

It is a third experiment, not a change to `matched`: the stamp hashes the
policy's name and not the rows' oversampling, so redefining `matched` would
have joined its new rows to old ones silently. The recall sweep splits by
parameter set (`recall.quant_sweeps_of`), each swept at its rows' `ef` only,
so a row's join stays exact on its parameters; the recall-vs-ef chart and the
SQ8 matched table read the merged curve (`recall.load_recall_points`). A
quantized row whose recall still differs with matched pools names the
encoders, not the pools (`compare.Row._rescore_cause`). The published pages
render identically.

## A dropped collection's build stops, decided 2026-09-25

9c7b68d dropped `bench1` between W1 and W2 so Qdrant's W2 would no longer run
beside `bench1`'s index build, and it worked for Qdrant (time-to-green 658 s
to 303 s). On strawmANN it moved the wait rather than removing it: the gap
from W1 to W2 went from 3 s to 344-367 s per pass. `server.log` says why. The
read-back `fullrun` takes of `bench1` just before the drop is a collection-info
request, which starts a build on strawmANN (`collections.zig`, so that bfb's
wait-for-green works), and the drop then waited in `Collection.deinit`'s join
of the build thread for the whole 240 s build of a collection nothing reads.

Taken: a drop stops the build. `Engine.drop` sets `drop_requested` once the
collection is unlinked, the graph under construction carries a pointer to it
(`hnsw.Graph.cancel`), both builders check it before each node, and
`buildIndex`'s existing error path releases the half-built graph. Qdrant
cancels optimizations on a collection delete too. A test drops a collection
mid-build and returns in under a quarter of an uninterrupted build's time; it
fails without the flag. Not taken: skipping the read-back of a collection
about to be dropped, which would have cured this one path and left every
other drop waiting out its build; and dropping the load-average settle,
which would have left the 240 s inside the drop.

## One configuration, one verdict, decided 2026-09-25

`W12-sel1` and `W12-sel1-ef128` send bfb identical arguments: the second is
the ladder's point at the base row's `ef`. On 0925 the first read 1.12x and
the second parity (+-22.3%), because each row's noise band comes from its own
spread across passes, and one Qdrant pass dipped to 1,471 on the twin only
(7.4% against 0.9%). `W6` and `W12-sel10` have twins too; their spreads
agreed, so their verdicts did.

Taken: rows that run an identical invocation share the widest of their
spreads (`workloads.identical_invocations`, applied in
`regression.floor_for`, which every verdict reads). The configuration was
observed to dip 12% in one pass, and a win smaller than that is not
established, so W12-sel1 reads parity on the 0925 page and in
`comparison-dbpedia-openai-1m.md`. Offered load is part of the key, so the
three open-loop arms, which share their arguments, stay three
configurations. Pooling the passes of both rows would have given the same
band here (about +-22%) and needed the per-pass directories; judging only
the base row would have kept a 1.12x on a configuration seen to vary by more.

## Exact duplicates prune each other, as in Qdrant, decided 2026-09-28

laion-small-clip's first pair stopped strawmANN's recall@10 at 0.9875 at `ef`
512 against Qdrant's 0.9978, and its three builds spread 0.0055 where Qdrant's
spread 0.00004. The corpus holds 57 byte-identical copies of one vector. The
neighbour heuristic dropped a candidate only when an already-selected
neighbour was *strictly* closer to it than the base; a duplicate is exactly as
close to its copies as to the base, so none was ever dropped, and the
`keepPrunedConnections` top-up added any that were. A group larger than `m`
(16 above level 0, 32 at it) fills its members' lists with itself: a sink the
descent enters and cannot leave.

Measured with `graph-diff`, in process, 5,000 queries, recall@10 at `ef` 512,
8 threads:

| build | seeds 1 to 4 |
|---|---|
| as it was | 0.99722, 0.99096, 0.98912, 0.97114 |
| `ef_construct` 400 | 0.99376, 0.99086, 0.99038, 0.97212 |
| `m` 32 | 0.99948, 0.99946, 0.99946, 0.99946 |
| duplicates removed from the corpus | 0.99884, 0.99888, 0.99882, 0.99886 |
| the tie rule below | 0.99882, 0.99870, 0.99886, 0.99884 |

Searching level 0 from each query's true nearest neighbour recovered 65.5% of
the worst seed's misses, so most of the loss was the descent into the sink,
not level 0. Through the real server and upload (`bench2`, one pass each), the
same probes read 0.9923 to 0.9986 alone and 0.9250 beside `bench12`'s build
before, and 0.9989 in all three after, with every build's `unreachable` at 0
where it had been 18 to 494.

The rule is Qdrant's `is_redundant` (#10239): strict, except between
candidates exactly as close to the base as each other, where `>=` drops a
duplicate of a selected neighbour; the top-up skips those. Ordinary candidates
tie with measure zero, so nothing else moves: sift1m reads 0.99956 and 0.99957
at `ef` 512 against 0.99955 before, and the build time is unchanged. It also
accounts for part of findings 34's pass-to-pass draw, since which node ids the
duplicates arrive at changes with every concurrent upload.

## The oracle sums a cosine length in Qdrant's order, decided 2026-09-28

The h-and-m smoke failed T1 on one query: the oracle's rank-10 neighbour of
query 1433 was returned by neither engine, which agreed with each other to
3e-7. The oracle was wrong. It reproduced Qdrant's cosine preprocessing in
f32, as §8.3 asks, but summed `Σx²` left to right, Qdrant's scalar fallback;
Qdrant 1.19 on every host here takes `cosine_preprocess_avx` (32 lanes, fused
steps, `four_way_hsum`), and strawmANN's `norm.zig` reproduces that. At
d=2048 the strict sum carried a relative error near 2e-6 into every stored
vector, the same against both engines (each read a maximum deviation from
the oracle of 2.565e-6), so the oracle scored a vector against itself at
1.000001928 and reversed a pair 1.7e-7 apart. Reproduced exactly in numpy:
the scalar order gives the oracle's 0.847924370 and 0.847924203 to nine
digits, an accurate length gives the engines' order.

The oracle now makes `norm.pathFor`'s choice (AVX order from d=32, SSE from
16, scalar below) with each path transcribed in order. Not a wider ε: the
engines were right and the reference was not, and widening the tolerance
against the oracle would have excused the next real disagreement at this
width too. The self-score becomes 1.000000059 and one h-and-m query of
10,000 changes its top ten. Cosine ground truth computed before this is
recomputed; its checksums, which describe the inputs, cannot tell it apart.

## The quantized traversal prefetches its codes, decided 2026-09-28

Every quantized row trailed Qdrant on sift1m (W6 0.90x, W8 0.73x) and PQ
trailed everywhere, and the counters named the cause: at W6 strawmANN read
539 KB of demand DRAM fills per query against Qdrant's 117 KB, at IPC 0.80
against 1.70; on dbpedia 3.3 MB against 749 KB. SQ8 still won there (1.31x)
on fewer cycles per query, not on memory.

`hnsw.Index.searchLayer` asks the scorer for a prefetch of every neighbour
before it scores any (`Scorer.prefetch`), and the fp32 `collection.Probe`
provides one. `quantized.Query` never did, so a quantized traversal issued no
prefetch: each neighbour's codes, and for SQ8 its `stats` entry in a separate
array, were demand misses taken one at a time. A `perf record` of W6 on
`ls_dmnd_fills_from_sys.dram_io_all` put 38% of the fills in the SQ8 kernel
and 31% in `Query.score` itself, which is the `stats[node]` load.

`Query.prefetch` asks for the first line of the node's codes, and for SQ8 its
stats entry. Through the server on sift1m, three runs against three (W6) and
two against two (W8), `--lax`, the same probe both ways:

| row | before | after | demand fills |
|---|---|---|---|
| W6 (SQ8) | 5,044 / 4,726 / 5,084 | 5,602 / 5,562 / 5,362 (+11%) | 3.2 to 3.6x fewer |
| W8 (PQ) | 3,381 / 3,402 | 5,558 / 5,311 (+60%) | 5x fewer |

PQ gains most because its codes are 16 bytes a vector, so every neighbour was
pure miss latency. Prefetching the fp32 rescore candidates the same way was
tried and bought nothing (5,481 against 5,602), and is not kept. What remains
of the gap is findings 56.

How much of the row, swept on dbpedia-100K (d=1536) on 2026-09-29, one run
per width then three at the ends: PQ (W8, `product-x16`, 384-byte codes)
climbed with the width, 1,509 q/s at one line, 1,578 at two, 1,660 at four,
and 1,718 (three runs: 1,724 / 1,710 / 1,720, against one line's
1,509 / 1,522 / 1,593) at the whole row, +11.5%. SQ8 (W6, 1,536-byte codes)
stayed flat from one line to the whole row (3,583, 3,700, 3,635, 3,564)
although the whole row cut its demand fills 3.3x: past the first line the
hardware prefetcher streams an SQ8 row, and the kernel is the bound. So PQ and
binary codes (`dim/4` and `dim/8` bytes) are prefetched whole, and SQ8 keeps
its first line and stats entry. On sift1m every PQ row is one line (32
bytes), which is why the one-line prefetch already gave it +60%.

## T3 stays two-sided at one width, decided 2026-09-28

The laion 0928 analysis (its P12) and the second h-and-m smoke raised the same
case: T3 requires the two engines' recall@10 intervals to overlap at the
differ's single `ef`, and fails when strawmANN is the *more* accurate one. The
h-and-m smoke read strawmANN 0.9988 [0.9979, 0.9993] against Qdrant 0.9967
[0.9954, 0.9977], 0.0002 apart, where the first smoke's Qdrant draw (0.9970,
upper bound 0.9979) touched and passed. Three changes were on the table:
testing at matched recall with each engine's `ef` taken from the sweep,
making the test one-sided, or neither.

Neither. T3 says the two engines answer the same question equally well at the
point the differ measures, and a gap in either direction is a gap: a
throughput ratio between engines at unequal recall is the claim §7.4 forbids,
whichever engine is ahead on recall. A pair whose T3 fails on Qdrant's build
draw is unlicensed and re-measured, as any other failed tier is. The cost is
known: on h-and-m, where the two intervals sit within about 0.0002 of each
other, a night's licence depends on that draw.

## A dropped collection's arena goes with it; the main thread stays unpinned, decided 2026-09-29

`Engine.drop` unmapped a mapped collection's arena in `deinit` and left
`<dir>/<name>.vectors.bin` on disk, so dbpedia 0927 reported 45.7 GB of
storage at W13 with bench1/6/7/8/12's dead arenas in it, where Qdrant's
figure fell as it dropped the same collections. The drop now removes the
file after unmapping it (`Collection.arenaPath`, the one definition of the
name), and a test holds it.

The sift1m 0929 analysis (5.14) asked whether `--pin` leaving the main thread
unpinned costs anything. Measured with a per-thread `/proc/<pid>/task/*/stat`
delta over W4 on sift1m: the main thread took 0.00 s of CPU, against 2.30 s
for each of the seven pinned workers and 1.14 s for the I/O thread. It starts
the server and waits; leaving it free is correct.

## Busy cores are not a per-request cost; findings 56 closed, 2026-09-29

findings 56 read strawmANN's 1.65 to 1.91 busy cores against Qdrant's 1.97 to
2.01, at two requests in flight, as a per-request cost in strawmANN's serving
path. Each row's own latencies say otherwise. The client p50 less the server
p50 is everything outside the engine (the network, the I/O thread's handoff,
encoding, the client), and on the 0929 pairs it is the same on both engines:

| row | strawmANN, outside the engine | Qdrant, outside the engine |
|---|--:|--:|
| sift1m W3 / W6 / W8 | 106 / 93 / 101 µs | 97 / 96 / 100 µs |
| dbpedia W3 / W6 / W8 | 100 / 95 / 97 µs | 128 / 114 / 128 µs |

What differs is Qdrant's busy-core count itself. W13 (scroll) spends 11 µs of
server time per request on strawmANN at 1.42 cores, and 28 µs on Qdrant at
4.28 cores: its runtime polls, and the cores it reports busy are not all doing
the query. The low-concurrency rows are decided by server time per query:
sift1m W6 346 against 331 µs (0.94x as published), W3 482 against 415
(0.88x). That is engine time at d=128, not occupancy, and the `x cores busy`
term in the rows' decomposition notes is not a lever for strawmANN.

## SQ8 training selects its bounds instead of sorting, decided 2026-09-29

h-and-m 0929 took 85.2 s to build its SQ8 collection against 23.1 s for fp32
(Qdrant: 19.1 s). A `perf record` of the upload put 64.5% of samples in the
fp32 graph build and 22.1% in `sort.block`: `scalar.train` copied its sample
and fully sorted it, single-threaded, to read two order statistics.
`train_sample` is 65,536 vectors, so h-and-m's 105,100 were all sampled:
215 million floats, about 55 s of wall clock, where the comment beside the
constant promised "a fraction of a second" (true at d=128, not at 2048).

`train` now finds `sorted[lo]` and `sorted[hi]` with a bounded heap in the
scratch it already had, one pass, no allocation. The bounds are bit for bit
the sort's (a test compares them across sizes, quantiles and duplicated
values), so nothing measured moves but the build time: h-and-m's SQ8 build is
24.0 s (84.6 s before, same probe), 3 s over its fp32 build. The sample size
stays at 65,536 rather than Qdrant's 5,000, which would move the bounds.

## The filtered scan-or-walk crossover follows the dimension, decided 2026-09-29

`filteredPlan` chose the scan when the matching set was smaller than the
two-hop walk's ~1.5·ef·m0 scored rows, row for row, a constant measured once
at d=1536. The two costs do not scale alike. From the four 0929 pairs'
W12-sel10 sweeps (scan: q/s times matched rows; walk: two-hop q/s at ef 128
times 1.5·ef·m0), per row:

| dataset | d | scan | walk | scan / walk |
|---|--:|--:|--:|--:|
| sift1m | 128 | 37 ns | 128 ns | 0.29 |
| laion | 512 | 80 ns | 129 ns | 0.62 |
| dbpedia-1m | 1536 | 172 ns | 202 ns | 0.85 |
| h-and-m | 2048 | 229 ns | 142 ns | 1.61 |

A scanned row streams every value, so it grows with `dim`; a walked row is a
random fetch. The rule now compares `selected x (240 + dim)` against
`walk x 1500`, which makes the choice the measurements make on all four at
every ef they ran, and leaves dbpedia's decisions where they were. Not
laion's, as this said: at d=512 the 9,999 matched rows cost 7.52M against the
walk's 9.22M at ef 128, so the plan moved to the scan there, and laion 0930
read 1,335 q/s at recall 1.0000 against 0928's two-hop 1,263 at 0.9972. The
test now pins laion's two points as well (findings 66).
Through the server, the same probe both ways: sift1m W12-sel10 at ef 256,
746 to 1,289 q/s (now the scan, recall 1.0000); h-and-m at ef 256, 387 to 672
(now the walk). At ef 128 sift1m sits on the crossover and ties (1,261 against
1,275).

## The saturating loss at d=2048 is equal ef, not the engine; findings 5 closed, 2026-09-29

h-and-m 0929 read W4 at 0.82x (4,656 against 5,683 q/s), the first saturating
loss, with strawmANN's cycles per query rising from 1.33M at W3 to 3.00M at W4
(IPC 0.69 to 0.30) where Qdrant's rose 1.39x. Three things were measured.

- **TLB:** not it. strawmANN takes fewer dTLB walks per query than Qdrant on
  every dataset and row (h-and-m W4 2,283 against 3,483).
- **Cores:** not it. The harness runs strawmANN with 7 workers and a pinned
  I/O thread where Qdrant searches on all 8 cores, but `--workers 8` (the I/O
  thread sharing a worker's core, which the engine supports) read
  4,461 / 4,588 q/s against 7 workers' 4,605 / 4,417. More compute does not
  raise a saturated row.
- **Prefetch depth:** not it, and deeper is worse. The fp32 prefetch at one
  line, 256 bytes, 1 KB and the whole 8 KB row read W4 4,570 / 4,561 /
  4,393 / 3,270 q/s: past the first line it floods the memory system.

The saturated rows are bound by random-access memory latency, and at equal
`ef` strawmANN does more work: its ef 128 reaches recall 0.9986 against
Qdrant's 0.9970 by reading 2.83 MB per query against 2.15. At matched recall,
under the same saturation, strawmANN at ef 64 (0.9972) runs 7,476 q/s on
1.65 MB and 1.79M cycles per query against Qdrant's ef 128 (0.9970) at
4,791 q/s on 2.15 MB and 2.44M cycles: 1.56x. The low IPC is few instructions
per miss, not a stall strawmANN could remove. W4's ratio is at equal `ef`,
which §7.4 already says is not equal work; the equal-recall headline is the
comparison that holds.

## Exact scans of a collection past 4 GB run four at a time, decided 2026-09-29

findings 10 measured W9 on dbpedia-openai-1m faster with four workers than
seven (13.04 against 9.74 q/s): seven concurrent 6 GB scans get less from the
bus than four. A process-wide cap on concurrent exact scans, swept through the
server (W9, one run per cell):

| dataset | bytes per scan | no cap (7) | cap 4 | cap 2 |
|---|--:|--:|--:|--:|
| sift1m | 0.5 GB | 191 | 141 | 102 |
| dbpedia-100K | 0.6 GB | 145 | 131 | 91 |
| h-and-m | 0.86 GB | 97 | 86 | 64 |
| dbpedia-1m | 6.1 GB | ~10 | 10.98 | |

At under a gigabyte the cap only costs (those scans still share lines through
the cache); at 6.1 GB four at a time is ~10% faster at a sixth of the demand
fills. So the cap applies from `exact_scan_large_bytes` (4 GB), between the
two regimes; nothing between 0.86 and 6.1 GB has been measured. Batched exact
requests keep their shared pass (`bruteForceRangeMulti`), which is the larger
lever findings 10 names and is unaffected.

## Qdrant's single-query cost at d=1536 is explained; findings 6 closed, 2026-09-29

W3 reads 1.75x at d=1536 on the 0927 pair (0.84x on sift1m). Qdrant has no
AVX-512 path for dense fp32 (878843e6e): its `dot_similarity_avx` uses `ymm`
only, where strawmANN's `Dot(16,8)` uses `zmm`. Measured on 2026-09-26, pinned,
on dbpedia's W3: strawmANN built for 256-bit vectors (`avx2`, `avx512-256`)
spends 2.05M cycles and 1.72M instructions per query, and at 512 bits
(`avx512-full`) 1.67M and 1.17M, 885 against 1,061 q/s. Width is therefore
0.38M of the 1.44M-cycle gap to Qdrant's 3.10M (production mode; the
development profile's 3.13M cost it 1%), and at equal width strawmANN still
spends 1.5x fewer cycles. The remainder is on Qdrant's side (its 4-byte-aligned
vectors splitting cache lines, its longer server-side p50), which is not
strawmANN work, so the item is closed as explained rather than as fixed.

## A mixed row is measured over its append, decided 2026-09-29

findings 3: a mixed row's search was sized to end inside its fixed-rate
append, from the previous pair's qps, and damped toward what that pair ran.
It never converged, because the qps it read was set by the search's own
length: whatever ran past the writer ran against a rebuilding or quiet
collection, at another speed. 0929's dbpedia W11 saw 51% of strawmANN's append
and 84% of Qdrant's.

The row is now measured over the write window instead. The reader passes
`--jsonl-searches --absolute-time true`, so bfb stamps each request in epoch
milliseconds as it completes; `write_window_qps` counts the requests inside
the writer's span, clipped to the searches' first and last, and that is the
row's `qps` (`qps_search` keeps the whole search's, `write_window_s` the span).
`write_overlap_pct` becomes the share of the append the qps saw, so the 90%
floor now refuses a search that ended inside its append. A search that
outlives its append costs time and nothing else, so `resolve_w11_queries`
sizes it to outlast the append on the faster engine by `W11_SPAN_MARGIN`, in
one step with no damping. At 0929's rates that is about 7,950 queries for W11
(Qdrant's 106 q/s over 60 s), so strawmANN's search runs about 100 s.

Taken over the alternatives: a `--duration` flag in bfb would stop the
search at the writer's end but changes the client both engines are measured
with; throttling the search to the append's span would measure the throttle.

## Appends to a built graph are linked in the background, decided 2026-09-29

findings 8 and 11: a point appended to a built collection waited in the
pending tail, scanned by every query, until a rebuild; below `rebuild_ratio`
(10%) no rebuild came, so W11-steady's 49,500 points at d=1536 stayed a 304 MB
scan per query for as long as the collection lived. `-Dlive-insert` linked
each point inside its upsert, under the write lock, on one thread: about 500
points/s at d=1536 against W11-steady's 1,900, with every writer waiting.

A drainer thread per collection now links the tail into the published graph,
a chunk of `drain_chunk` (1,024) points at a time on `build_threads`
(`build.drainLive`), publishing each chunk's count once all of it is linked.
It starts from the search and info paths (`Engine.ensureTailDraining`, two
atomic loads on the steady state) and stops when nothing is pending, when a
rebuild is due, or when the collection is dropped. What keeps it sound
against readers and the rebuild:

- **Readers bound their traversal** by the count they loaded (`Index.bound`),
  so a node linked but not yet published is neither scored nor routed
  through, and belongs to their tail scan. One compare per neighbour.
- **The entry point never moves** during a drain, since readers load its two
  fields separately; the next rebuild promotes a node drawn above it.
- **`index_writer` excludes a drain chunk and a rebuild**, which copies the
  graph to extend it. It is taken before `write_lock` everywhere.
- **An overwrite below the chunk in flight** (`drain_to`) counts against the
  graph, as an overwrite of a covered row does.
- **Quantized collections are left to the rebuild**, as live insertion was:
  a linked point would have no code.

It runs at normal priority, unlike a build: its work is one insertion per
appended point, bounded by the write rate, while a point left in the tail
costs every query until a rebuild. `--no-drain` is the arm without it.

Measured in-process on dbpedia-1m, random queries, W11-steady's append
(search qps per 10 s span):

| arm | during the 26 s append | after it |
|---|---|---|
| `--no-drain` | 586, 287, 194 | 134, and stays |
| drain | 601, 330, 210 | 232, 725, 1,831, 1,266, 1,525, 905, 969, 1,406 |

The drainer linked 49,500 points in 48.6 s (1,020 points/s) against the
search, so during the append it is behind and costs nearly what it saves
(+8 to 17% over the window); it is the collection after the append that it
changes, 7 to 13x. W11 appends 20% at 3,300 points/s, which the drainer does
not keep up with, so that row still crosses the ratio and rebuilds.

## The drainer's traversal bound costs under 1%, and stays; findings 57 closed, 2026-09-30

sift1m 0930 read strawmANN's graph rows 1.6 to 2.8% slower than 0929, with
about 1.9% more instructions per query, and the suspect was `Index.bound`,
compared on every neighbour of every search since 1fb2e43. Measured
in-process, fullrun's arguments, two reps each, against the commit before it
(99d2776): W4 693.6k against 681.8k instructions per query (+1.7%) and 634.1k
against 630.6k cycles (+0.6%), 23,345 against 23,496 q/s (-0.6%); W10-ef128
-0.4%. The compare sits beside a cache-missing score, so it costs instructions
and almost no time, and most of the night's 2% was the pass's own spread.
Removing it safely needs readers and the drainer to agree when a drain is in
flight, a handshake to buy back under 1%, so it stays.

## findings 63 is findings 34, 2026-09-30

sift1m 0930's report printed strawmANN's graphs disagreeing with each other
36x as much as Qdrant's at a fixed seed (recall@10 at `ef` 512 0.9934 against
0.9955 and 0.9952). That is the property findings 34 closed on 2026-09-23:
concurrent upload order gives a different graph each pass, 0.0017 to 0.0033
against Qdrant's 0.00004, and 0.0021 sits inside it. What would reopen it is
unchanged: the order-independent build through the keyed level draw, measured
over several keyed seeds.

## TurboQuant is in scope, decided 2026-09-30

Spec §6.7 excluded the "Qdrant-proprietary `turbo*` variants" and the engine
refused them with a clear error, so that nothing would compare against an
encoding strawmANN did not implement. That was a statement about scope, and
the scope changed: the user asked for the quantization effort to focus on
scalar, binary and TurboQuant, and dropped PQ.

What is in scope is Qdrant 1.19's `TurboQuantization { bits }` at 1, 1.5, 2
and 4 bits, the collection-level quantization that bfb reaches as
`--quantization turbo1bit` through `turbo4bit`, implemented to the path that
API takes in Qdrant (`lib/quantization/src/encoded_vectors_tq.rs` at
`878843e6`, the build this project benchmarks). The `Turbo4` vector datatype
is not: it is a storage type, and it stays a clear error. The exclusion in
the earlier entry above that lists what the engine refuses is superseded for
the quantization and stands for the datatype.

Implemented the same day (`quant/turbo.zig`), to the path Qdrant's API takes:
TQ+ at every width, the rotation over the zero-padded vector (block
Walsh-Hadamard over power-of-two chunks and three permutations from Qdrant's
seeded LCG), its fixed Lloyd-Max codebooks, the per-vector `sf`, `l2` and
`xm`, and its score formulas; the 2- and 4-bit kernels score an integerised
query against Qdrant's x86 integer codebook with `vpshufb` and `vpdpbusd`.
Two differences, neither a comparison's business: the TQ+ quantiles are the
exact ones of a deterministic strided sample, where Qdrant runs a streaming
estimator over an OS-seeded sample and so differs from itself build to build;
and Manhattan is refused, which Qdrant serves by dequantising every
candidate. 4 bits defaults to no rescore, as in Qdrant.

Through the server on dbpedia-100K (d=1536), W7's search (`ef` 128,
oversampling 4, rescore on), against Qdrant `878843e6`:

| bits | strawmANN q/s | Qdrant q/s | ratio | recall@10, strawmANN / Qdrant |
|---|--:|--:|--:|---|
| 1 | 3,686 | 2,244 | 1.64x | 0.9759 / 0.9626 |
| 1.5 | 3,059 | 2,976 | 1.03x | 0.9774 / 0.9678 |
| 2 | 4,163 | 2,952 | 1.41x | 0.9769 / 0.9719 |
| 4 | 3,722 | 3,731 | parity | 0.9794 / 0.9801 |

Three steps got there from 0.37x at 4 bits: codes unpacked as whole vectors
(1,376 to 2,200), the integer kernel (to 3,255), and the whole code row
prefetched, 768 bytes at 4 bits where the SQ8 rule stops at 512 (to 3,722).
Qdrant rescores 40 candidates at that oversampling where strawmANN rescores
its `ef` pool, which the pool policy of the published runs equalises.

## The fp32 search kernels are aligned to 64 bytes; findings 69 closed, 2026-10-03

laion 1003 read strawmANN's fp32 graph rows 5 to 6% slower than 0930 at the
same recall (W4 11,442 to 10,800, W10-ef512 1.07x to parity), with cycles per
query up 6% and instructions up 1.6%. Three in-process A/Bs on today's kernel
(`commit_ab.py`, three rotated reps per build, no foreign load) found it:

- across 1fb2e43 to b3ca8d2, W4 held at 11,213 to 11,295, so neither the
  kernel update nor the drainer (0509410) nor the wide-row prefetch (b3ca8d2);
- across the five later commits that touch `src`, it held at 11,106 to 11,155
  until f346aea, which read 10,714 at the same instructions per query, cycles
  +4.9% and demand DRAM +4.3%;
- f346aea's only functional change runs once per connection, and adds 704
  bytes that move 270 of 543 functions 16 bytes against a 64-byte line,
  `search.searchOne` (where the graph walk is inlined), `Dot(16,8).call` and
  `Euclid(16,8).call` among them.

| build (W4 q/s, three reps) | median | kcyc/q |
|---|--:|--:|
| 41327d2, f346aea's parent | 11,206 | 1,306 |
| f346aea | 10,710 | 1,365 |
| f346aea, that hunk reverted (kernels back at 41327d2's offsets) | 11,146 | 1,309 |
| f346aea + `align(64)` on the three | 11,199 | 1,304 |
| the revert + `align(64)` | 11,246 | 1,301 |

Reverting the hunk restores the speed, so it was where the code landed and not
the change; aligning the three functions gives two builds of different code
the same speed. They are now `align(64)`, and a test holds the alignment
(it reads 16 without it). Two things follow. Nothing else is aligned, so
another hot function, a quantized kernel say, can still move with unrelated
code; this was found because it was 4%, and a 1% move would not have been.
And the 1003 laion page stands as measured: its W4 parity and W10 ratios are
what that binary did, and the next laion pair should read W4 near 0930's.

## The mixed rows' search ends on the clock, not on a count, decided 2026-10-06

findings 3: since 2026-09-29 each mixed row's search was a query count
sized from the previous pair's rate to outlast the append by 25%. A rate
read off the previous pair cannot follow an engine that changes between
pairs: on sift1m 1006 strawmANN's W11 ran at 18,066 q/s against 0930's 8,033,
and its 572,856 queries covered 52% of the append.

The search now has a count no search reaches (`W11_SEARCH_N`, 100,000,000)
and the harness ends it: `run_search_until` sends bfb SIGINT once the
monotonic clock passes `w11_stop_at`, the append's end plus
`W11_SEARCH_MARGIN` (0.25) of its span, at most `W11_MAX_SEARCH_S` (240 s)
after the search started, and never in bfb's first second. bfb's own Ctrl-C
path stops issuing, prints its summary and writes its JSON and the per-search
jsonl, then exits 0: checked against a running engine (stopped at 3.0 s,
`duration_secs` 2.999, 22,196 jsonl lines). `fullrun.resolve_w11_sizing` and
the walk over earlier pairs it needed are gone.

The 2026-09-29 entry turned down a `--duration` flag because it would change
the client both engines are measured with. SIGINT changes nothing in bfb: it
is the stop path bfb already has, taken the same way for both engines. The
bound is not in the stamp. The row is the append's window whatever outlives
it, every row records its coverage (`write_overlap_pct`), and a hashed key
would have marked every published row STALE for a change to how long two
rows search past their window.

## W5 takes W4's client, and every row's client is in the stamp, decided 2026-10-06

W5 (16 queries a request) passed no `-p`, so it ran at bfb's default of two
requests in flight. strawmANN fans a batch out over its workers and used 7.06
cores; Qdrant serves a batch on one thread per segment, and `equal-work` holds
it to one populated segment, so it used 1.96. Per query Qdrant got cheaper
batched (sift1m 1,046k to 795k cycles; on dbpedia 2,991k against strawmANN's
4,007k). Every published W5 ratio was the core ratio times the per-query one:

| corpus | cores | per-query cost, Qdrant / strawmANN | product | published |
|---|--:|--:|--:|--:|
| sift1m 1006 | 3.60x | 1.56x | 5.6x | 5.68x |
| laion 1003 | 3.57x | 0.78x | 2.8x | 2.83x |
| dbpedia 1006 | 3.58x | 0.75x | 2.7x | 2.69x |

W5 now runs W4's `-p 64 -t 16 -c 2`, so W5 against W4 is batching and nothing
else. bfb's flags were not in the stamp, so that change would have moved the
row under the same hash as every published one; the stamp now carries each
search row's `[parallel, threads, connections]` (`client`), hashed. A stamp
holds one run, so the key cannot be scoped to W5: pairs from before and after
it refuse each other's ratios (STALE), while each pair, measured under one
stamp, renders as before. `STAMP_KEYS_SINCE` keeps the old rows' hashes.

The quantized rows (W6, W7, W8, W14) and the W12 rows ran at bfb's default
of two in flight as well. Both engines serve one request per thread there, so
their ratios were like for like, but two cores of an eight-core server is not
throughput under load: strawmANN's sift1m W6 read 5,480 q/s against W4's
27,454. The same day they took W4's client too (`SATURATING_CLIENT`), their
recall ladders with them, since a rung reproduces its row. W10's ladder stays
at `-p 8`, and W3, W9, W13 and the mixed rows keep their own.

## W12 takes Qdrant's shipped full-scan threshold and ACORN, decided 2026-10-06

Two settings made W12 compare strawmANN's own filtered plan against a Qdrant
configured differently from how it ships.

- **The full-scan threshold.** Every collection is created with
  `full_scan_threshold_kb=10`, Qdrant's floor, so W0's d=4 collection gets a
  graph at all. Qdrant also uses the threshold to choose between scoring a
  filter's matches and walking the graph (`read_view/dispatch.rs`): at 10 KB
  that is 5 points at d=512, so every W12 filter walked the graph. strawmANN's
  plan (`plan.filteredPlan`) ignores the setting. Under Qdrant's shipped
  10,000 KB, sift1m's sel1 and sel10, and laion's and h-and-m's sel1, would be
  scanned.
- **ACORN.** At 10% selectivity strawmANN takes its ACORN-1 two-hop walk on its
  own. Qdrant ships the same algorithm per request and off by default
  (`acorn.enable`, `max_selectivity` 0.4), and no W12 row asked for it. At
  `ef` 32 that read recall 0.94 to 0.99 for strawmANN against 0.77 to 0.87
  for Qdrant on every corpus.

`bench12` is now created with `W12_FULL_SCAN_THRESHOLD_KB` (10,000, Qdrant's
default; still far below bench12 at every tier, so the graph is built), every
other collection keeps the floor, and the W12 rows and their ladders pass
`--acorn` (`W12_ACORN=0` turns it off). strawmANN's decoder skips the field.
Both are in `collection_settings()`, which is hashed, so the change is
STALE against earlier pairs by design. The published W12 ratios are findings
71 until each corpus has a pair measured with it.

## BM25 over a text index is in scope, decided 2026-10-07

Spec §1 listed text and full-text indexes as non-goals. Qdrant `dev` (1.19.3-dev,
`3833ed975` and the series before it, 2026-09-11 to 2026-10-05) added BM25
ranking over a full-text payload index: `Query.text = 12` carries
`TextQuery { query, k, b }`, `using` names the payload field, and the field's
text index needs `TextIndexParams.scoring = 12` (`{type: Bm25}`). The user asked
for it to be supported and benchmarked. Not in any release or client yet.

What is in scope is that query, to Qdrant's semantics at the pinned commit:

- Lucene BM25 in f32, IDF `ln(1 + (N - df + 0.5) / (df + 0.5))` clamped at 0,
  `k` 1.2 and `b` 0.75 by default and per request; OR over the query's distinct
  terms; a point with at least one token is a document and its array values
  concatenate; exact top-k; a filter restricts candidates and not statistics.
- Statistics over the collection, which is Qdrant's shard: strawmANN has one,
  and Qdrant is benchmarked on one, so the two scopes coincide.
- The `word` tokenizer with lowercasing, English stopwords and the English
  Snowball stemmer. The stemmer must reproduce `qdrant-rust-stemmers 1.2.2`
  token for token, and the stopword list is Qdrant's `stop_words/english.rs`.
  Every other tokenizer, language and option (ASCII folding, `prefix`,
  `whitespace`, `multilingual`) is refused by name.

Out of scope still: full-text filters (`Match.text`, `phrase`, `text_any`),
prefetch and fusion (so no hybrid), and sparse vectors.

One semantic gap is chosen rather than inherited. Qdrant's immutable and
on-disk text indexes keep deleted points in their postings until a rebuild,
so `df` is over-counted (its own model tester treats the statistics as
approximate for that reason). strawmANN keeps `df` and `N` exact. The
exact-score tier runs on collections without deletions, where the two agree
by definition, and a delete-then-compare property holds strawmANN to the
oracle rebuilt without the deleted points while reporting Qdrant's drift.

Corpora: a BEIR set with qrels (fiqa, 57k documents, 648 test queries; scifact
as a development fixture) for the exact-score tier and nDCG@10, the first use
of §4.4's semantic relevance; and a synthetic Zipf corpus shaped like Qdrant's
own `bm25_corpus.rs` at 200k and 1M documents for scale.

The order of work: clients carrying `TextQuery` (no qdrant-client release has
it, so one generated from the pinned proto, for the conformance binary and
bfb), a BM25 oracle and differ tiers before any engine code, the engine, then
the W15 rows. Qdrant is pinned to a `dev` commit at or after `850859ec9` and
re-pinned deliberately, since the API is days old.

Implemented the same day, in `src/text/`:

- The English Snowball stemmer: the crate's runtime ported by hand and its
  generated `english.rs` translated mechanically (`scripts/snowball_rs_to_zig.py`).
  It agrees with `qdrant-rust-stemmers` 1.2.2 on Snowball's English vocabulary
  (42,649 words, a test fixture) and on all 120,238 distinct scifact and fiqa
  tokens.
- The `word` tokenizer with Unicode tables generated from rustc 1.99's
  standard library (`conformance unicode-tables`, Unicode 17.0.0), final sigma
  included. It agrees with the oracle on all 125,642 corpus values.
- The text index: exact statistics through overwrite, payload clear and
  delete, rebuilt from the payloads on load with its tokenizer options;
  `CreateFieldIndex` with `TextIndexParams` (other tokenizers, languages,
  custom stopwords, token length bounds, ASCII folding and an unscored text
  index refused by name); `Query.text` with `using`, its BM25 score returned
  as computed and `score_threshold` strict.

Against the oracle through the server (`text-relevance`), lowercase, English
stopwords and stemmer: scifact recall@10 1.0, 300/300 queries in order; fiqa
1.0, 648/648 in order (ties by point id, as the oracle orders them); relative
score difference at most 1.9e-7 on both. The query path allocates its scratch,
which §6.3 forbids, until it is measured.

`conformance text-differ` is §8.5 for the text query, both engines against the
oracle: T0 (the two refusals answered with one status), T1 (every score within
1e-5 relative of the oracle), T2 (tie-aware: each returned point's oracle score
is the truth's at that rank), the metamorphic properties (a duplicated query
term changes nothing; a filter narrows without moving the statistics; `b = 0`;
`k1 = 0`) and nDCG@10 with qrels, reported rather than gated since a tie swap
can move it. On scifact and fiqa every tier passes for both engines (T1 at
2.0e-7 at most), nDCG@10 is equal (0.6886, 0.2500), and the row licenses a
comparison.

Then, the same day: the text query scores into per-worker scratch (no
allocation once it has grown, §6.3), and strawmANN serves `Points/Delete` by
id list (a filter selector refused by name), which made the last property
measurable. Delete-then-compare removes every tenth point from both engines
and rebuilds the oracle without them: strawmANN is held to it and passes
(519 of scifact's points, 5,764 of fiqa's, |Δscore| at most 1.8e-7). Qdrant's
line is reported and gates nothing; on these collections it agreed as well,
since the over-count lives in immutable segments these never reached.

## BM25 counts an array of empty values as a document, as Qdrant does, decided 2026-10-07

The BM25 oracle (`conformance/src/text`) first counted a point as a document
when its field yielded at least one token. Against Qdrant 850859ec9 that held
exactly on scifact (recall 1.0, 300/300 queries in order, relative score
difference 2.0e-7, f32) and not on fiqa (recall 0.9998, 627/648 in order,
relative difference up to 3.6e-4). fiqa stores each document as
`[title, text]`, and 40 of its 57,638 points tokenize to nothing.

The cause is Qdrant's: a scoring text index matches phrases, so
`tokenize_document` (`full_text_index/lifecycle.rs`) puts a boundary token
between an array's values, and `["", ""]` is a non-empty token stream of
length 0. Qdrant counts it in `N` and in `avgdl`'s denominator; a single
empty string it does not. So `N` depends on the payload's shape rather than
its text. Three points reproduce it: `"alpha beta"`, `"gamma"` and a third
point. The `alpha` query scores the first 0.609970 when the third is `""`
(N 2, avgdl 1.5) and 0.696072 when it is `["", ""]` (N 3, avgdl 1.0).

The user chose to mirror it: the oracle counts an array of two or more values
as a document whatever survives tokenization, strawmANN will too, and it is
reported upstream as qdrant/qdrant#11010. With the rule fiqa holds exactly (recall 1.0, 639/648 in
order with the rest ties, relative difference 1.9e-7). Truth files carry
`ORACLE_REVISION` (2 since this change), and `text-relevance` refuses one
from another revision.

Closed 2026-10-08: Qdrant fixed it in 8cec8ad (qdrant/qdrant#11016), so
`tokenize_document` returns an empty stream for a document with no tokens and
`["", ""]` is no longer a document, in every backend. The BM25 Qdrant is
re-pinned to 8cec8ad, and the mirror comes out: the oracle and strawmANN
count a point only when it yields a token (`ORACLE_REVISION` 3), and the
end-to-end test now holds `alpha` at 0.609970 after the empty array is
upserted. Between 850859ec9 and 8cec8ad nothing else the comparison copies
changed: the protos, the stopword list, the tokenizer, the stemmer crate and
the BM25 scorer are identical, and the one other commit in the text index,
#10967, only removes a hardware-accounting parameter.


## W15 measures BM25 over a text index, decided 2026-10-07

Phase 4 of the BM25 work above. A text corpus (`format` `beir` or `zipf` in
`datasets.json`) given to `fullrun.py --dataset` runs W15 and nothing else:

- `W15-upload`: the corpus through bfb's `tar` reader, one point per document
  with a 4-dimensional placeholder vector no row reads, the text field indexed
  with BM25 scoring and the `parity` keyword beside it.
- `W15`: the text query at `-p 1`, the per-request latency.
- `W15-sat`: the same query at W4's saturating client.
- `W15-filtered`: saturating, filtered to `parity` (`keyword_0` on even rows,
  `keyword_1` on odd, drawn per query at cardinality 2), so half the points.
- `W15-k0.9-b0.4` and `W15-b0`: the `k1`/`b` ladder, saturating: Anserini's
  BEIR setting, and no length normalization.

The tokenizer is the corpus's, chosen by the user: the BEIR sets take
lowercasing, English stopwords and the English stemmer (the conditions the
exact tiers were established under), the synthetic Zipf corpora lowercase
only, since their tokens are not English words. It is in the descriptor
(`text_index`) and in the collection stamp, which carries text keys only for
text corpora, so the vector pairs are not made STALE by this.

Recall is exact BM25, not ANN: `text-relevance` runs once per variant the
table searches (W15 and W15-sat share one; W15-filtered is measured at
`keyword_0`, against a truth over the even rows with the whole corpus's
statistics), over `bench15` as the rows left it, and writes
`text_recall.json`. The sink and the report join a W15 row to its own
variant's run on its own corpus. nDCG@10 and MRR@10 ride beside it on a
judged corpus. The conformance step is `text-differ`, whose row licenses the
W15 rows from strawmANN's T1 with both builds named.

Text pairs run as their own `fullrun` on a text dataset with
`--qdrant-binary` set to the BM25 build (Qdrant `dev` 850859ec9, re-pinned
to 8cec8ad on 2026-10-08 for #11016, then the same day to a `release` build of
`dev` 24f67eb18, sha256 225af7d4, then on 2026-10-12 to a `release` build of
`dev` bfc0eab31, sha256 640af6bf, `qdrant-ab/bin/qdrant-dev-bfc0eab31`, then
on 2026-10-13 to a `release` build of `dev` d6d3bd35b, sha256 0e0fbc18,
`qdrant-ab/bin/qdrant-dev-d6d3bd35b`): no release serves the text query. Between
8cec8ad and 24f67eb18 the protos gain only `Datatype.Turbo16`, and the text
index only stores immutable token counts as u32 in RAM (#11030); text-differ
on fiqa, Quora, scifact and ArguAna passes every tier on both engines against
it (T1 well inside its 1e-5 tolerance: 7.0e-7 at most so far, Qdrant on
ArguAna in the 2026-10-08 full run; ArguAna is now included since its empty
array no longer counts). The vector pairs keep dbeb0f73.

The 2026-10-12 move carries #11012, which nests BM25's `k` and `b` in
`TextQuery.scoring.bm25` and reserves their old fields 2 and 3. A current
Qdrant drops those as unknown fields, so a client on the old proto runs every
k1/b ladder row at 1.2 / 0.75 with no error. It moved with the clients: bfb to
22e5481 (qdrant/bfb#186, then the same day 96fd5f0 for #187's dependency update) and conformance to rust-client 637cee6
(qdrant/rust-client#301), and strawmANN's decoder reads the new message and
skips the reserved fields as Qdrant does, so an old client gets the defaults
from both engines rather than a split. It also brings the term frequencies in
the mutable postings (#10762), rescoring prefetched points with a text query
(#11034), BM25 on edge (#11057) and `params.idf.corpus` for text (#11081, which
W15 does not send). The text pairs before and after are different instruments
(the 2026-10-08 pages measured Qdrant's write path besides).

text-differ against the new pin passes every tier on both engines on scifact,
ArguAna, FiQA and Quora, at the defaults and at the 0.9 / 0.4 rung (a fresh
upload per rung): T1 9.6e-7 at most, Qdrant on ArguAna at 0.9 / 0.4. The rung
is the evidence the move needed, since a dropped `k` or `b` scores at 1.2 /
0.75 and misses the 0.9 / 0.4 oracle by far more than T1's 1e-5.

The 2026-10-13 move carries qdrant#11112, which renumbered `TextQuery`'s
`scoring` oneof from 4 to 2, reusing the field #11012 had reserved; neither
shape was released. It moved with the clients again: bfb to d2a6b6c
(qdrant/bfb#189) and conformance to rust-client 0309260
(qdrant/rust-client#302), and strawmANN's decoder reads field 2 as the message
and skips `b = 3` and `bm25 = 4`, as Qdrant now does. The flat fixed32 `k` at
field 2 is refused by both (prost checks a known field's wire type); until
2026-12-23 strawmANN skipped it. It also brings the shared stopword filters of qdrant#11113, so Qdrant's
text rows are a new instrument again. text-differ against it passes every tier
on both engines on scifact, ArguAna, FiQA and Quora at the defaults and at
0.9 / 0.4, T1 9.6e-7 at most (Qdrant on ArguAna at 0.9 / 0.4).

Moved again 2026-10-30, at the user's request, to a `release` build of `dev`
0beaf512a (sha256 3a0de135, `qdrant-ab/bin/qdrant-dev-0beaf512a`, reporting
1.20.1-dev; `dev` efa782c65 differs from it in CI files only). It is 99
commits past d6d3bd35b and brings MaxScore's dense term-at-a-time pass for
long queries (#11072), scoring from a term frequency file without positions
(#11165) and document lengths held as 16-bit codes (#11169, #11186), exact to
8,192 tokens, which every document of the four corpora is under (FiQA's
longest is 2,973 words). The protos only gain fields (`nested` on the index
params, `TokenizerType.Code`), with no renumbering, so bfb and the
conformance client stay where they are. text-differ against it passes every
tier on both engines on the four corpora at both rungs, T1 8.9e-7 at most
(Qdrant on ArguAna at 0.9 / 0.4). Qdrant's text rows are a new instrument
again: the 1029 BM25 pages measured d6d3bd35b.

Moved again 2026-11-02, at the user's request, to a `release` build of `dev`
e5fa1f3ce (sha256 f20f4394, `qdrant-ab/bin/qdrant-dev-e5fa1f3ce`, reporting
1.20.1-dev; the user's clean `~/Workspace/qdrant` build). It is 15 commits
past 0beaf512a and none touches the full-text index. The closest are the first
two filter postings PRs (#11352, #11353: batched value checks and one read per
on-disk posting list, in the map, numeric and geo indexes), which a filtered
text query's keyword condition can reach. The protos change in comments only,
so bfb and the conformance client stay where they are. text-differ against it
passes every tier on both engines on the four corpora at both rungs, T1 7.1e-7
at most (ArguAna at 0.9 / 0.4). Qdrant's text rows are a new instrument again:
the 1031 BM25 pages measured 0beaf512a.

The vector pairs move to the same binary on 2026-11-02, at the user's request,
from `dbeb0f73` (`878843e6e`, 315 commits earlier). In that span the protos
only gain fields, so bfb d2a6b6c stays. The span carries the graph builder
split (#11193, #11195) and the first filter postings PRs (#11352, #11353).
Before the move, the vector differ, with Qdrant held to one segment, passed
every tier through T4 on sift1m, laion-small-clip and
h-and-m-2048-angular-filters, with T3's recall@10 intervals overlapping on all
three. dbpedia-openai-1m was checked afterwards: three attempts on 11-02 died
of disk space (a tmpfs quota under the differ's Qdrant twice, then a full
root filesystem from another process), never of a tier, and on 2026-11-04,
with Qdrant's storage and working directory on disk, it passed every tier
through T4 against strawmANN fe782b5 (T3 recall@10 0.9665 [0.9628,0.9699]
against 0.9678 [0.9642,0.9711] at ef 128, T2 Kendall τ 1.0000). A dbpedia
pair may run on this binary. The 1102 vector pairs are the first on it,
STALE against 1012 by design.

Both pins move on 2026-11-09, at the user's request, to a `release` build of
`dev` b4ebd966f (sha256 8550a49c, `qdrant-ab/bin/qdrant-dev-b4ebd966f`,
reporting 1.20.1-dev; the user's clean `~/Workspace/qdrant` build), 41
commits past e5fa1f3ce. The protos only gain `require_tenant_filter` on
strict mode, so bfb d2a6b6c stays. The span carries the third filter postings
PR (#11354), the graph builder fallback (#11307), Grid SIMD for Turbo8 and 16
(#11429) and full-text tokens cut at 1,024 characters (#11401), which no
token of the four text corpora reaches. Unlike the moves above, no standalone
differ ran first: the 1109 night's own §8 phase, against strawmANN 515eeb4 on
this binary (sha256 in every night.log), is the evidence. text-differ reached
T2 on scifact, fiqa, arguana and quora, T1 6.0e-7 at most (ArguAna). The
vector differ reached T4 on sift1m (T3 recall@10 0.9888 [0.9866,0.9907]
against 0.9881 [0.9858,0.9901] at ef 128), laion-small-clip (0.9940
[0.9914,0.9958] against 0.9907 [0.9877,0.9930] at ef 128) and
h-and-m-2048-angular-filters (strawmANN ef 128, 0.9988 [0.9979,0.9993],
against Qdrant ef 256, 0.9985 [0.9975,0.9991]; at the shared ef 128 the
intervals did not overlap, which T3 at matched recall allows). Qdrant's rows
moved by about 2% at most against e5fa1f3ce, with flat counters, so the 1109
ratio moves are strawmANN's. dbpedia-openai-1m is not checked against this
binary, and its differ must pass before a dbpedia pair runs on it.
It did on 2026-11-11: the 1110 night's §8 phase, against strawmANN 31fe897
on this binary, reached T4 on dbpedia-openai-1m (T1 3.6e-7 against ε
9.5e-7, T2 Kendall τ 1.0000, T3 recall@10 0.9666 [0.9629,0.9700] against
0.9692 [0.9656,0.9724] at ef 128), so every published corpus is now
checked against b4ebd966f.

Both pins move again on 2026-11-30, at the user's request, to a `release`
build of `dev` e58b886f3 (sha256 f2cc20a1, `qdrant-ab/bin/qdrant-dev-e58b886f3`,
reporting 1.20.3-dev; the user's clean `~/Workspace/qdrant` build), 192
commits past b4ebd966f. b4ebd966f's binary stays beside it. The protos only
add: `SearchParams.max_sparse_dims`, a `dbsf` query variant, `optional` on
the `HardwareUsage` scalars (the same wire encoding) and two indexing
services, none in a request bfb sends, so bfb 1498125 stays. The default
config only gains commented-out sections, and the one feature flag removed
(`persist_proxy_segments`, now always on) is not one the harness sets. The
span touches measured paths: cheaper per-point filter checks (#11737) and
the most selective side checked first (#11739), filter cardinality
estimated once per read (#11479), one filter shared across a batch search
(#11490, #11533), AVX-512 VNNI integer kernels (#11265), TurboQuant's
symmetric HNSW build and i8 folding (#11625, #11274), persisted proxy
segments by default (#11613), full-text filters streamed into the point set
(#11575, #11603), and a lost wakeup fixed in PQ encoding (#11752). No
corpus is checked against this binary yet. Each pair's own §8 phase is the
evidence, as on the 1109 night, and a corpus publishes on this pin only once
its differ passes; until all seven have, the published pages carry both
pins.

The first end-to-end pass, scifact at `--reps 1` (a smoke run, so nothing
published): every W15 row measured on both engines, every variant's recall@10
1.0 on both, nDCG@10 equal to the oracle's per variant (0.6886 at the
defaults, 0.6796 at 0.9/0.4, 0.6643 at `b = 0`; 0.3542 filtered, which is
scored against every judgment while the filter removes half the judged
documents, so it checks agreement and says nothing of BM25's relevance), and
the text differ's row licensing both arms. Saturating rows on scifact last under a
second for strawmANN, so its saturating numbers there are dominated by the
client; fiqa and the Zipf corpora are the measured ones.

Every published corpus is checked against e58b886f3 by 2026-12-02: BM25 x4
at T2, dbpedia-openai-1m and laion-small-clip at T4 (the 1130 night), sift1m
and h-and-m-2048-angular-filters at T4 (the 1201 night). One behaviour moved
with the pin: Qdrant's TurboQuant 2-bit recall@10 on sift1m fell from 0.944
to 0.874 (all three passes on both nights), at 11% fewer instructions a
query, which the report refuses as unequal recall. Bisected 2026-12-02 to
#11625 (5443ba992, "TQ symmetric HNSW build"): W14-2bit recall@10 at ef 128,
one upload each on sift1m, reads 0.9407 on b4ebd966f, 0.9409 on its parent
297611983, 0.8758 on 5443ba992 and 0.8749 on e58b886f3, CIs disjoint. The
commit builds the graph from code-to-code scores instead of original vectors
against codes; for Euclid the 2-bit cross term is estimated next to exact
norms, the shape #11759 fixed at 1 and 1.5 bits ("nearest neighbors became
the vectors of the smallest norm" on off-center data of varying norm), which
fits sift1m alone moving while the cosine corpora held.

Both pins move again on 2026-12-09, at the user's request, to a `release`
build of `dev` dee95af44 (sha256 82b9d1f6, `qdrant-ab/bin/qdrant-dev-dee95af44`,
reporting 1.20.4-dev; the user's clean `~/Workspace/qdrant` build, at
`origin/dev`), 103 commits past e58b886f3. e58b886f3's binary stays beside
it. The protos only add: `HnswConfigDiff.indexing_algorithm` and
`indexing_effort` (#11554), `QueryBatchPoints.on_error` with a per-query
`BatchResult.error` (#11762), and a field of the indexing service, none in a
request bfb sends, so bfb 1498125 stays. The default config comments out
`ef_construct: 100`, which is now derived from `indexing_effort` (100 at the
default `medium`; a fresh collection on this binary still reports 100), and
gains commented-out sections. `indexing_algorithm` defaults to `auto`, which
builds with PiPNN only under the `pipnn_graph_building` feature flag, still
off by default as at e58b886f3, so graphs are built by HNSW insertion as
before. The span touches measured paths: blocked scoring kernels in HNSW
search (#11793) and in the filtered full scan (#11980), which score several
candidates per call through new batched dot kernels, so T1 is the first
thing to read on each corpus; match-any dedup (#11967), batched cardinality
estimates for map indexes (#11933) and a branchless batched check (#11886);
sparse score blocks skipped under the threshold (#11969) and one BM25
embedder per config in a request (#11971); branchless binary quantization
encoding (#11832); source segments read in storage order during a segment
build (#11821, #11919) and a merge optimizer that no longer pads small
batches with a much larger segment (#11587). The cosine normalisation is
untouched. The span does not carry a fix for the TurboQuant 2-bit recall
drop above (draft #11882 is not merged). No corpus is checked against this
binary yet. Each pair's own §8 phase is the evidence, as on the 1130 night,
and a corpus publishes on this pin only once its differ passes; until all
eight have, the published pages carry both pins.

Changed 2026-10-08, at the user's request: the synthetic Zipf corpora
(`bm25-zipf-200k`, `bm25-zipf-1m`) are removed, with their generator
(`datasets.py synthesize-text`) and the descriptor's `generated` status. They
carried no relevance judgements and no real text, so they measured BM25 on a
shape no user has; W15 runs on BEIR corpora only (scifact, FiQA, ArguAna,
Quora, and the ones added after). Their two smoke runs (2026-10-07) stay in
the record above.

## T3 compares at matched recall, not at equal ef, decided 2026-10-09

Spec §8.5 licenses a comparison on "overlapping CIs at matched recall". The
differ compared both engines at `ef` 128 only, so an engine more accurate at
equal `ef` failed the tier for being more accurate. h-and-m 1009 did, twice:
strawmANN 0.9988 [0.9979, 0.9993] against Qdrant 0.9965 and 0.9967 on the
night's differ run and on a re-run, misses of 0.0004 and 0.0003. A third Qdrant
build, in the first differ run with this change, reached 0.9973 [0.9961, 0.9981]
and overlapped at the shared `ef` without the ladder: Qdrant's recall at 128
moves with its build by about 0.0008 here, and strawmANN sits at the edge of
that range, so whether the equal-`ef` tier passed was a draw (as 0929's 0.0001
miss was). With the ladder it no longer is.

T3 now starts at the shared `ef` 128 and, when the recall@10 intervals do not
overlap, raises the engine whose recall is lower through `ef` 256 and 512
(`differ::T3_EF_LADDER`, `t3_next`), holding the other at 128. It passes at the
first step where the intervals overlap, and the tier's detail names both
engines' `ef` and the shared-`ef` miss it started from. It fails when the raised
engine overtakes the other without the intervals ever meeting, or the ladder
ends short. The throughput comparison itself was already at matched recall
(the W10 frontier interpolation); this only stops the licence from demanding
equal `ef` where the comparison never did.

## W15 takes the harness's indexing threshold, decided 2026-10-09

Every collection here asks Qdrant for `INDEXING_THRESHOLD_KB` (1 KB) under
either segment policy (`collection_flags`), because the threshold decides
whether Qdrant builds its optimized structures at all, which is not the axis a
segment policy varies. W15's upload config sent none, so Qdrant kept its 10,000
KB default, and W15's 16-byte placeholder vectors left every corpus under
640,000 points in Qdrant's appendable plain segment: the 2026-10-08 pairs for
scifact, FiQA, ArguAna and Quora measured Qdrant's write-path text index, as
their pages now say.

W15 now sends `INDEXING_THRESHOLD_KB` like every other collection. Bigger
placeholder vectors were the alternative (about 500 dimensions to cover
scifact): they keep Qdrant's default configuration but trigger the optimizer
only through the corpus's size, grow Quora's vector file from 8 MB to 1.6 GB,
and make both engines build a graph no W15 query reads.
`W15_INDEXING_THRESHOLD_KB` overrides the threshold, and `default` sends none,
for the write path on purpose. Checked on scifact: all 5,183 points in one
immutable segment, the appendable empty. The threshold is in the collection
stamp, so the next BEIR pairs are STALE against the 2026-10-08 ones by design.

## A one-pass outlier keeps a ratio that clears its band either way, decided 2026-11-11

`compare.py` refused every row with one pass apart from two that agree
(`aggregate._rep_outlier`), since the band built from such a spread is not a
noise band: laion 1003's Qdrant W6-ef512 (1,858, 1,870, 1,464) had banded a
1.12x row as parity. The refusal also took rows the odd pass could not have
changed: dbpedia 1110's W7 read 1.71x on Qdrant's two agreeing passes and
2.02x with its odd one, and published `-`. A row with an odd pass now keeps
its ratio when the dataset has a noise floor for it and the ratio clears that
band on the same side both on the median (one of the agreeing pair) and with
each arm's odd pass, and says so beside the ratio. Without a floor, or inside
it on either reading, it is refused as before. Re-measuring the row in an
extra pass was the alternative; it adds night time to rescue rows that are
already decided.

## `--rps-reference auto` keeps the previous pair's W4, decided 2026-11-11

The open-loop W4-sat rows offer a fraction of a reference rate, and `auto`
takes the slower engine's W4 from the previous pair on the corpus, which on
dbpedia 1110 was 1008's, on another `env_hash` and another Qdrant binary: the
rows offered 49, 69 and 88% of this run's Qdrant W4. Kept: §4 asks that both
engines get the same offered load, which they do, and a rate that follows each
night's own W4 would move the rows every time either engine moved. Requiring a
matching environment, or pinning a rate per corpus, were the alternatives.

## Batched search keeps its fan-out, decided 2026-11-11

laion 1109's W5 read 0.86x, and the suspect was the fan-out of a QueryBatch
over the worker queue (`BatchJob`), against Qdrant's serial batch. ab-1110
measured `--no-batch-fanout` (73936bd) against the default on both corpora,
three passes each: laion W5 11,160 serial against 11,156 fanned out, sift1m
W4 and W5 within 1.1%. Not the cause, so the default stays and the flag stays
as the A/B arm. What laion's W5 does measure is findings 75.

## The 1112 A/B chain's flags, decided 2026-11-12

ab-1112 measured every flag the 1110 analyses produced on one build
(7874a23), three passes per arm (`bench/results/ab-1112-<step>/`).

- **Exact queries share one pass, on by default.** dbpedia-1m's W9 read 27
  q/s with `--exact-gather` against 12 one pass per query (passes 27, 23,
  30 against 12, 12, 11), demand DRAM per query -31% at equal instructions.
  This reverses the 2026-09-22 decision only where that decision's evidence
  does not reach: at d=1536 concurrent scans share no lines, and the gather
  splits the shared pass over the members' own workers rather than putting
  it on one (findings 10). `--no-exact-gather` is the A/B arm.
- **Stage 2 prefetches its rescore rows whole.** On dbpedia-100K's SQ8
  ladder `--rescore-prefetch whole` read W6 +1.7%, ef256 +2.0%, ef512 +2.1%
  over `off` in every pass, demand DRAM per query -16 to -18%; `first` read
  about half that. It does not close SQ8's 6 to 14% gap (findings 74 stays
  open).
- **No wider fp32 prefetch.** `--probe-prefetch-bytes` lost on every row:
  laion W4 -2.1% at 512 bytes and -10.6% at the whole 2 KiB row although
  demand DRAM fell 56%, dbpedia W4 -0.9% at 512. Removed (d37d931).
- **No `--workers 8`.** W3 +11% and W4/W5 +2% on laion, but W10-ef128 -15%
  on laion and -7% on dbpedia: the I/O thread on a worker's core costs the
  batched ladder more than the saturating rows gain. 1 I/O thread and 7
  workers stay.
- **No prune memo.** `--prune-memo` cut the drainer's instructions 12% with
  throughput flat (W11-steady 518 to 524, W11 154 to 153, build -0.7%):
  reverted (13b2be9), findings 8 stays open.
- **The `Query` union is neutral on SQ8** (W6 -0.1 to -0.4%). The A/B
  covered W6 only; laion 1111's W8 (PQ) read -6.4% against 1109, which is
  being chased separately.

## What the A/Bs of 1113 to 1202 settled; findings 55 and 73 closed, decided 2026-12-02

Outcomes the backlog carried until it was cleaned; each night's numbers are in
its `bench/results/` directory and its `analysis.md`.

- **The planner refit holds (findings 73 closed).** The 11-12 refit in cycles,
  the scan as a per-row table over `d` (145, 800, 1,530, 2,250) and the walk as
  1,000,000 + 580 per `ef · m0`, picks right at all forty ladder points. Its
  A/B against the parent on 1113: laion W12-sel10-ef256 +7.2% (the 9,000-match
  queries now walk), sift1m flat.
- **W16 is measured (findings 55 closed).** The datasets' own filtered queries
  run on laion since 1113 and on h-and-m since 1116, scored against the shipped
  `closest_ids`. What W16 still reads short is tracked as its own gaps (the
  per-value links and the unfiltered half), not as a missing row.
- **The filtered walk (5ae0616) stays.** 1116: W12-sel10 flat on sift1m, -2.4%
  on dbpedia, -4.4% on laion, -5.3% on h-and-m; W16 buys laion its recall at
  -16 to -28%, and h-and-m W16-ef256 reads +31% from the selective scan.
- **The shared layer search (a98d0b1) landed.** Flat to +1.9%, 2 to 3.5% fewer
  instructions a query.
- **The planner is not h-and-m W16's gap.** 1117, `planner_ab.py --workload W16
  --plans scan walk auto`: auto 1,341 to 1,993 q/s against the scan's 1,021
  and the plain walk's 57 to 119, at recall@10 0.9949 to 0.9998
  (`bench/results/planner-w16-1117n-*`). The gap is
  bytes read per match (the scan about 16 MB of DRAM a query, auto 6 to 11 MB).
- **No `--build-prefetch` default.** Measured twice on dbpedia-openai-1m (11-13,
  11-16): W11-steady +6% and W11 -2.6% at +8% instructions. The flag stays, off.
- **dbpedia W9's 8% since the Zig 0.16 build is left unexplained.** 1008 to
  1110 at equal instructions; no 0.16 toolchain is left and today's source
  needs 0.17, so no toolchain arm can isolate it.
- **dbpedia's W11 drop of 1130 was the host, not code.** Six builds from
  1110's (31fe897) to 1130's (9518534) all read W11 153 to 155 q/s and
  W11-steady 516 to 521 at equal instructions
  (`bench/results/ab-1202-w11-dbpedia`); 1110's 574 was the outlier.

## `equal-work` uploads in two phases, decided 2026-12-10

Qdrant `dev` dee95af44 carries qdrant#11587: a merge is refused when one
input is more than 70% of the batch. A collection indexed while it loads
therefore settles at two indexed segments about one build in three, whatever
`--segments 1` and a `max_segment_size` above the corpus say. On the 1209
pairs that was 12 of 36 builds on sift1m (0 of 36 on e58b886f3) and, on laion,
three collections on every pass (18,200 + 81,800 points). A two-segment pass
ran about 1.7x the instructions per query and read 25% to 42% lower, at higher
recall for the same `ef`. The behaviour is Qdrant's own from here on, by the
user's word, so it is not bisected or reported; the control moves instead.

- **The recipe.** Under `equal-work` a creating row uploads with
  `indexing_threshold` above the whole corpus
  (`workloads.upload_indexing_threshold_kb`, twice the segment ceiling).
  Nothing is indexed and every point stays in the one appendable segment.
  When bfb returns, the harness lowers the threshold to the harness's own
  (`finish_qdrant_index`, over REST) and waits until the collection is green
  with every point indexed: one build over one segment. Measured on dee95af44:
  1,000,000 x 128 loads in 10 s and builds in 117 s to one `indexed` segment;
  laion's W2 and W16 uploads and scifact's W15 upload each read back one.
- **What it changes.** The second half runs inside the row's bracket and is
  added to `index_wait_s`, so Qdrant's upload rows now time a load followed by
  one build instead of builds and merges during the load. W1 does not wait
  for its index and keeps no second half, so it times ingest with no indexing
  beside it. `upload_indexing_threshold_kb` is stamped into the collection
  settings: every next pair is STALE against its predecessor by design.
- **The differ.** `conformance` creates its collections under the same
  threshold (`engine::upload_indexing_threshold_kb`) and lowers it to Qdrant's
  default of 10,000 KB before it waits for green, which is what those
  collections ran under while the tool sent none.
- **`as-deployed`** uploads under the final threshold, as before.
- **Not done here.** The report still reads back one collection of pass 1.
  Reading every pass and every collection, and refusing a ratio whose
  collection held two graphs, is the next change.

## Qdrant's payload blocks are built, decided 2026-12-11

The first of ten Qdrant features the user put in scope on 2026-12-11, each
replicated so both engines can be measured on it through bfb. Answers the
"per-value links" item of the backlog (h-and-m W16 at 0.18x to 0.38x on 1201).

- **What Qdrant does** (`hnsw/build/payload_blocks.rs`, `block.rs`,
  `graph_layers_builder.rs` `merge_from_other` at dev 4f4580b8c). For each
  indexed field with HNSW enabled, in name order, every keyword or integer
  value whose postings reach `full_scan_threshold` (in points) is a block, and
  a numeric field is cut into overlapping histogram ranges of the same size.
  Each block is linked as its own HNSW with `payload_m` (default `m`), and its
  links are appended to each point's own, skipping duplicates. A block larger
  than `n / K * 4` (`K` the average level-0 links) is skipped, since the main
  graph keeps it connected; one left with a quarter of the threshold or less
  after deletes is dropped.
- **What strawmANN does.** The same blocks (`payload.forEachPayloadBlock`),
  each linked by the bulk builder over its own id space
  (`index/payload_links.zig`), level 0 only, merged into a CSR beside the flat
  level-0 array (`hnsw.Graph.payload_offsets`). Only a filtered walk reads them
  (`Walk.expandPayloadLinks`, admitted points only, as Qdrant's filtered
  scorer); an unfiltered query keeps its `m0` stride. `payload_m` is decoded
  (`HnswConfigDiff` field 6, 0 builds none) where it used to be accepted and
  ignored.
- **Not replicated.** Datetime and geo blocks; Qdrant's skip of a later
  field's block the graph already connects (`BlockSkip::IfConnected`, a
  sampled connectivity test), so strawmANN may link more blocks than Qdrant
  does; block links on the upper levels; links for points the drainer adds
  after the build. The planner (`plan.filteredPlan`) is unchanged and was
  fitted without them, so its crossover is the next thing a W16 or W12 night
  measures.
- **The harness.** `PAYLOAD_M` sends `--hnsw-payload-m` on the flag path and
  `hnsw.payload_m` on the config path to both engines, and is stamped only
  when set: unset, both engines build blocks with `m`, as Qdrant ships, and no
  stamp moves. `PAYLOAD_M=0` is the arm that says what the blocks are worth on
  either engine. strawmANN's build logs `index: payload blocks=...`.

## Sparse vectors are served, decided 2026-12-11

The second of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** A sparse vector lives in a named space of its own
  (`sparse_vectors_config`, CreateCollection field 16) beside any dense ones,
  and is searched over an inverted index: every posting of every query
  dimension scored, so the result is exact. The `idf` modifier weighs each
  query dimension by `ln((N - df + 0.5) / (df + 0.5) + 1)` over the points
  holding a vector (`fancy_idf`).
- **What strawmANN does.** One sparse space beside the one dense space
  (`core/sparse.zig`): postings per dimension, tagged with the point's
  generation so an overwrite or delete makes its old postings stale rather
  than moving them, and term-at-a-time scoring into a per-worker score array.
  The dense space may now be named too (`params_map` with one entry), since a
  collection with a sparse vector is addressed by names. An upsert that omits
  the sparse vector leaves the point without one, as Qdrant's replace does.
  The filter is the dense path's admission predicate.
- **Not replicated.** More than one sparse or dense space; a point without a
  dense vector (strawmANN keeps a dense row per point); float16 and uint8
  sparse datatypes; an on-disk or cached sparse index; `idf_corpus`. Each is
  refused by name.
- **The harness.** Feature rows are a new kind of row (`Workload.feature`,
  `workloads.feature_table`): each feature names its own collection, uploaded
  and searched on bfb's config path, and runs only when `FEATURES` names it,
  so no corpus's table or stamp moves otherwise. `fullrun` runs each
  feature's rows as an isolated group with no recall sweep, since bfb
  generates the points and no ground truth describes them. `FEATURES=sparse`
  adds W17: `FEATURE_N` (100,000, capped at the upload) zipf sparse vectors
  of 100 terms over a 30,000-term vocabulary beside a 4-d placeholder dense
  vector, queried with 10 terms at `-p 1`, saturating, and filtered to one
  keyword in ten. Exact on both engines, so its ratio needs no recall join.

## Qdrant's multitenant setting is served, decided 2026-12-11

The third of the ten features put in scope on 2026-12-11.

- **What Qdrant does** (`hnsw/build.rs`, `build/block_filter.rs`,
  `build/block_budget.rs` at dev 4f4580b8c). `m: 0` builds no main graph
  (`build_main` links nothing); `payload_m` then links each payload block, at
  any size, since nothing else connects it (`max_block_size` without a main
  graph). A tenant field's blocks are never skipped (`BlockSkip::Never`), and
  `is_tenant` also orders a segment's storage by tenant. A query filtered to a
  tenant walks that tenant's graph from a filtered entry point; one too small
  for a block is scanned.
- **What strawmANN does.** `m: 0` is accepted (it was refused as under 4). The
  build publishes a graph whose nodes have no main links (`m0` 0) and links
  the payload blocks over it, uncapped (`maxPayloadBlock`). A filtered walk
  starts from admitted points (`hnsw.Index.searchBlocks`, the first admitted
  at four spaced offsets) and follows only block links. The dispatcher walks
  a filter that asks, in a top-level `must`, for a keyword or integer value
  with a block in the published graph, when no point it admits had its
  payload written since the build began (`Index.rewritten`): such a point may
  have joined the value without a link in its block. It scans every other
  filter, an unfiltered query and a set under `full_scan_threshold`. The
  drainer links nothing; appended points stay in the scanned tail until a
  rebuild.
- **Not replicated.** Upper levels inside a block (strawmANN's walks a
  block's level 0 from its seeds, where Qdrant descends the block's own
  hierarchy); Qdrant's fallback to a main graph when a field's blocks exceed
  their budget (`over_budget_without_main_graph`, never reached by a field of
  one value per point, as a tenant's is); the tenant-ordered storage of
  `is_tenant` and `is_principal`, which strawmANN accepts and ignores.
- **The harness.** `FEATURES=tenants` adds W18: `FEATURE_N` corpus vectors
  over 100 bfb tenants (`is_tenant: true`), every query the dataset's under
  one tenant, at `-p 1` and saturating, in `bench18` (`m: 0`, `payload_m:
  16`) and in the control `bench18g` (`m: 16`, the same blocks beside a
  global graph). bfb's random tenants have no filtered ground truth, so the
  rows carry a `ratio_policy` and no ratio: each engine's two collections
  compare with each other, not across engines.
- **Found on the way.** The build's graph-quality log line read level 0
  unconditionally and crashed the server on the first `m: 0` build; it is
  skipped for a graph without one.

## Prefetch fused by RRF and DBSF is served, decided 2026-12-11

The fourth of the ten features put in scope on 2026-12-11.

- **What Qdrant does** (`reciprocal_rank_fusion.rs`, `score_fusion.rs`,
  `local_shard/query.rs` `fusion_rescore` at dev 4f4580b8c). Each prefetch is
  searched on its own; its scores are postprocessed as a client would see them
  (`local_shard/search.rs`), then fused. RRF scores rank `pos` (from 0) as
  `1 / ((pos + 1) / weight + k - 1)`, `k` 2 by default (not the literature's
  60), weights required to match the stages. DBSF normalises each stage to
  `(s - min) / (max - min)` over its sample mean ± 3σ (one point, or no
  spread, 0.5), multiplies by its weight (missing ones 1) and sums, larger
  better. The fused list is cut by `score_threshold` and `limit`.
- **What strawmANN does.** The same: each stage runs as an ordinary query
  (`search.searchOne`), its ranking is kept with the reported scores, and
  `fusion.fuse` applies the formulas in f32 and sums per point. The query's
  filter is applied to every stage, as Qdrant merges it into them.
- **Not replicated.** Nested prefetch, `lookup_from`, a prefetch rescored by
  a vector or text query, a filter on both a stage and its query, a stage's
  own `score_threshold`, more than eight stages: each refused by name.
  Superseded: all but more than eight stages are served since, nesting to
  four levels (docs/spec.md).
- **A Qdrant bug, confirmed.** DBSF reads the postprocessed scores as
  larger-better, and a euclid or manhattan stage's postprocessed score is a
  distance, smaller-better, so DBSF ranks a stage's farthest points first. On
  dev dee95af44, a euclid collection of `[0,0]`, `[1,0]`, `[2,0]`, `[5,0]`
  (ids 1, 2, 4, 3) and two prefetches near `[0,0]` fused by DBSF answers 3, 4,
  2, 1, where RRF and the plain query answer 1, 2, 4, 3. strawmANN does the
  same, so the comparison stays like for like.
- **The harness.** `FEATURES=hybrid` adds W19: the corpus's vectors as the
  named dense space (`dense`) beside W17's sparse vectors, each query a
  random dense stage and a zipf sparse stage of 100 each, fused by RRF at
  `-p 1` and saturating, and by DBSF saturating. bfb generates a dense
  stage's query at random, so the rows carry a `ratio_policy`.

## Multivectors scored by MaxSim are served, decided 2026-12-11

The fifth of the ten features put in scope on 2026-12-11.

- **What Qdrant does** (`query_scorer/mod.rs` `score_max_similarity`,
  `multi_metric_query_scorer.rs` at dev 8b2667ab8). A vector with
  `multivector_config` (comparator MaxSim, its only one) holds any number of
  sub-vectors of its size per point. A query, itself a set of sub-vectors,
  scores a point by `Σ over query sub-vectors of max over the point's of
  sim(q, d)`, with no postprocessing; cosine normalises every sub-vector on
  both sides. The HNSW graph is built with the same score, a point's
  sub-vectors standing as the query. A dense query against a multivector is a
  set of one.
- **What strawmANN does.** The same score, over sub-vectors kept beside the
  dense arena (`core/multivector.zig`): appended to 4 MiB chunks as they
  arrive, each point's run named by one atomically swapped slot, so ragged
  counts cost nothing and an overwrite is seen whole or not at all. The arena
  row holds the point's first sub-vector, so payloads, ids, deletes, filters
  and the graph code are the dense path's. `Probe` gains a MaxSim arm and
  `scoreStored` a MaxSim branch; the kernel stays out of `Probe.scoreRow`
  (`noinline`), whose shape the dense rows are measured at.
- **Not replicated.** Euclid and Manhattan multivectors (Qdrant sums
  un-postprocessed similarities there, a score this engine would have to
  reproduce exactly), float16 and uint8 sub-vectors, quantization, a cold
  placement, and reclaiming an overwritten point's old run: each but the last
  refused by name.
- **Cached is accepted (2026-12-15).** `fullrun` asks every creating row for
  Qdrant's default, `Cached`, and refusing it left W20 with no strawmANN
  number on 1214. The arena row is mapped as asked; the sub-vectors stay
  anonymous memory, resident from the write as a prefaulted mapping is, so a
  warm collection reads the same on both. Cold stays refused: nothing faults
  a sub-vector in from a file.
- **The harness.** `FEATURES=multivector` adds W20: `FEATURE_N` points of 8
  random 128-d sub-vectors, cosine, queried with 4 random sub-vectors at
  `-p 1` and saturating. bfb reads no multivector from a dense file (a file
  source repeats one row `count` times), so both sides are random and the
  rows carry a `ratio_policy`. Smoke-tested 2026-12-11 at 20,000 points
  (graph in 11 to 12 s) and on Qdrant dee95af44 at 5,000. A saturating run
  needs `--connections 64` on the engine, as `fullrun` starts it: at the
  default 16 bfb's client was refused a connection and reported only
  "transport error".

## An integer index answers range filters, decided 2026-12-11

The sixth of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** An integer field index is a value map (`lookup`)
  and a sorted numeric index (`range`), both on by default
  (`IntegerIndexParams`); a range condition on the field is answered from the
  numeric index, as a float field's is. The index compares integers, so
  `gt 2^53` admits 2^53 + 1; without one the payload check compares as `f64`
  and does not.
- **What strawmANN did.** A range was read from an index only on a float
  field. An integer field's postings are per value, so a range on it read
  every point's payload, a plain scan of the blobs whatever the selectivity.
- **What strawmANN does.** An integer field keeps a sorted copy of its
  values as `f64` beside its postings (`Field.int_sorted`, the float index's
  `SortedIndex`), and a range on it is answered from that copy, verified as
  a float field's is. From 2^53 on several integers share a key: a bound there
  is widened to its key and the points it brings are compared as integers
  (2026-12-23). A `double_value` on an integer field, which the copy
  does not hold and a range admits, sends that field's ranges back to the
  blobs for good (`int_has_double`), so the index never misses a point.
  `IntegerIndexParams` stay accepted and ignored: `range: false` still
  builds the copy, `lookup: false` the postings.
- **The harness.** `FEATURES=range` adds W21: the corpus's vectors and
  queries, each point a random integer in `[0, 1000)` and float in `[-1, 1)`,
  both indexed. bfb's integer filter is `gte` a value drawn from the same
  range, so each query keeps a uniform random share of the points and the
  planner meets every selectivity; its float filter is always `gte 0`, half
  the points. Rows: integer at `-p 1` and saturating, float saturating. No
  ground truth is restricted to bfb's values, so they carry a
  `ratio_policy`. Smoke-tested 2026-12-11 at 20,000 sift1m points on both
  engines.

## The graph and the quantized codes take Qdrant's placements, decided 2026-12-11

The seventh of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** The graph's links take `hnsw_config.memory` (the
  deprecated `on_disk` behind it, `true` as `Cold` and `false` as `Cached`):
  `Cold` maps the links file unpopulated with `MADV_RANDOM`, `Cached`
  populates the mapping, `Pinned` reads it onto the heap
  (`GraphLinksResidency`). Quantized codes take the quantization's `memory`,
  else `always_ram: true` as `Pinned`, else follow the vectors: `Cold` beside a
  cold vector storage, `Pinned` beside any other
  (`QuantizedVectors::memory_placement`).
- **What strawmANN did.** Both were always on the heap. A graph placement was
  refused by name, and the codes' `always_ram` and `memory` were accepted and
  ignored, so a cold-vector collection with quantization kept its codes in
  RAM where Qdrant's were cold.
- **What strawmANN does.** Both follow Qdrant's rules, and collection info
  reads them back (`hnsw_config.memory`, the codes' `memory` and
  `always_ram`). A mapped graph or code array lives in an unnamed file in
  `--data-dir` (`O_TMPFILE`, gone with the process), mapped by the arena's own
  `storage.mapRegion`, so the three placements mean for them what they mean
  for the vectors. The per-node offsets and levels, codebooks and per-row
  scalars stay on the heap. A mapped placement without `--data-dir` is refused
  by name.
- **Two choices.** bfb sends `hnsw_config.on_disk: false` on every run, and
  Qdrant reads it as `Cached`; strawmANN keeps reading it as unstated, so the
  graph stays pinned, its default, and no row on record changes meaning. The
  codes' rule is Qdrant's exactly, which does change one thing: a cold-vector
  collection with quantization now has cold codes, as Qdrant's.
- **The harness.** `FEATURES=disk` adds W22: the corpus's vectors cold, the
  graph cold and SQ8 codes left to follow, so every byte a query reads is in
  an evictable mapping with readahead off. An upload leaves those pages in
  the page cache on both engines, so W22 measures the mapped path warm, not
  reads from disk. Smoke-tested 2026-12-11 at 20,000 sift1m points; both
  engines read back cold vectors, a cold graph and SQ8 with `always_ram`
  false.

## Deletes past Qdrant's threshold vacuum the graph, decided 2026-12-12

The eighth of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** A delete marks the point deleted in its segment.
  The vacuum optimizer rebuilds a segment once `deleted_threshold` of it
  (default 0.2) is deleted and it holds at least `vacuum_min_vector_number`
  points (default 1000), and the new segment has neither the deleted
  points' storage nor their graph nodes. Until then the collection is
  Yellow. An upsert of a deleted id writes a new point to the appendable
  segment.
- **What strawmANN did.** A delete set a tombstone and nothing else. The
  graph kept every deleted node and its edges, so a query walked through
  them for as long as the collection lived, and both thresholds were
  accepted and ignored.
- **What strawmANN does.** The two thresholds are read from
  `optimizers_config` with Qdrant's defaults. Once that share of the graph's
  points has been deleted since it was built (`vacuumDue`), the collection
  goes Yellow and rebuilds, and the rebuild leaves every point tombstoned at
  its start out of the graph: no edge from it, none to it, never the entry
  point (`BuildOptions.left_out`). An upsert of a point a rebuild left out
  moves it to a fresh offset at the tail, where the tail scan and the
  drainer cover it, as Qdrant's appendable segment does; in place it would
  be live and unreachable. At full capacity there is no fresh offset, so it
  is revived in place, and that alone makes a rebuild due: the collection is
  Yellow and the point is not found until the rebuild publishes
  (`revived_unlinked`). A point deleted after the build is still linked
  and revives in place, as before. A reload treats every tombstone as left
  out, since moving one is correct either way.
- **What is not reclaimed.** A deleted point's vector, payload and offset
  stay where they were, so capacity is not given back (§1 keeps that out).
  The vacuum is the graph's half of Qdrant's: what a query reads, which is
  what the benchmark measures.
- **The harness.** `FEATURES=deletes` adds W23: the corpus uploaded with the
  two thresholds sent, 30% of it deleted by id through bfb's `--delete`
  (qdrant/bfb#197, drafted 2026-12-12) with the wait for green after it
  timing the vacuum, then searched at one client and saturating. bfb at the
  pin cannot send `--delete`, so the feature is refused by name
  (`BFB_LACKS`) until #197 is merged and bfb repinned. Later the same day
  bfb was pinned to the draft #198, stacked on #197, and W23 runs.

## Full-text match filters, as Qdrant answers them, decided 2026-12-12

The ninth of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** `Match.text` admits a point whose field holds every
  query token, `text_any` one that holds any, `phrase` one that holds them
  consecutive and in order. On a field with a text index both sides go
  through the index's tokenizer and the index answers; elsewhere the
  default (`word`, lowercased) reads each string alone. A query with no
  token, or for `text` and `phrase` with a token the index has never seen,
  matches nothing. The index treats an array's strings as one document, a
  phrase not running from one into the next. A phrase on an index built
  without `phrase_matching` matches nothing: the index keeps no positions
  (`get_document` is None), and `scoring` does not turn them on.
- **What strawmANN did.** Refused all three by name, and refused a text
  index without `scoring`, so neither the filter nor the index Qdrant's
  default creates could be benchmarked.
- **What strawmANN does.** The three are decoded and evaluated on every
  filtered path. A request's filter is bound to its fields' text indexes
  once per query (`Store.bindText`), taking the index's tokenizer and its
  one-document reading of arrays. A text index without `scoring` is
  accepted and answers filters only; a BM25 query on it is refused as on
  an unindexed field. `phrase_matching` is kept and persisted.
- **How it is answered.** The index picks the candidates: for `text` and
  `phrase` the postings of the query's rarest token, for `text_any` every
  token's. Where the index is trusted (one condition, no posting ever made
  stale, as for keywords) `text` and `text_any` are decided by the index's
  per-point terms; a phrase, or anything untrusted, is decided on the stored
  text. The first cut decided everything on the stored text, and W24's wide
  row ran at 187 queries a second at 20k points, 91% of it tokenizing; the
  tokenizer's ASCII fast path and the index decision brought it to 7,370.
- **Checked against Qdrant.** At the pin, 1,200 random filters over 3,000
  points (strings and arrays, case, punctuation, Unicode, stemming, unseen
  tokens, `must_not` and `should`, before and after a rewrite of a tenth of
  them) returned the same ids from both engines, through qdrant-client. The
  first such run found the positions rule above.
- **The harness.** `FEATURES=text` adds W24: the corpus uploaded with two
  16-word text fields, each under Qdrant's default text index, filtered by
  bfb's `Match.text`, one word of 1,024 (about 1.6% of the points) at one
  client and saturating, two words of 16 (about 41%) saturating. bfb sends
  only `Match.text`; `phrase` and `text_any` have no row.

## MMR and formula queries, as Qdrant answers them, decided 2026-12-12

The tenth of the ten features put in scope on 2026-12-11.

- **What Qdrant does.** `nearest_with_mmr` fetches the `candidates_limit`
  nearest (the request's `limit` by default, the offset not counted), then
  picks greedily: first the most relevant, then each time the candidate
  with the best `lambda * relevance - (1 - lambda) * max similarity to the
  picks`, `lambda = 1 - diversity` (0.5 by default). Both terms are the
  metric's raw score (cosine on normalised vectors, Euclid's negative
  squared distance); each point keeps its nearest score. A `formula`
  rescores the points its prefetch stages return, in `f64`, with `$score[i]`
  the point's score in stage `i`, payload variables, conditions as 1 or 0,
  and the arithmetic, logarithms, powers and three decays. A product stops
  at a zero and a quotient at a zero numerator; a missing variable with no
  default, several values or a non-number at its path, and any non-finite
  intermediate fail the whole query. No prefetch is "cannot apply Formula
  without prefetches".
- **What strawmANN did.** Refused both by name.
- **What strawmANN does.** Both, in `core/formula.zig`,
  `api/formula_search.zig` and `api/mmr.zig`. The formula is decoded once
  per query into a fixed array of nodes; its payload variables are read
  through the filter's JSON paths, its conditions are filter conditions.
  MMR's relevance is each candidate's nearest score, exact on a float
  collection; the similarities are between stored rows (`scoreStored`),
  updated incrementally as a running maximum per candidate. Ties follow
  Qdrant's order: the last best wins, and a pick swaps the last remaining
  candidate into its place, as `IndexSet::swap_remove` does. Geo distance
  and datetimes in a formula, MMR over a multivector or sparse vector, and
  MMR with a `score_threshold` are refused by name.
- **Checked against Qdrant.** At the pin, through qdrant-client, on 2,000
  points per metric (cosine, Euclid, dot): 600 MMR queries (diversity 0 to
  1, default and explicit candidate limits, with and without a filter)
  returned the same ids and scores; 1,200 random formula trees over two
  prefetch stages (every operation, defaults, conditions, missing and
  non-numeric variables) gave the same results for the 604 both answered
  and the same refusal status for the other 596. Among equal scores neither
  engine promises an order, so ties were compared as ties.
- **The harness.** `FEATURES=rerank` adds W25: the corpus uploaded with a
  float `price` and a keyword `color`, then MMR at diversity 0.5 and a
  formula (score, price, a Gaussian decay, one color), each picking 10 of
  the 100 nearest, at one client and saturating. bfb sends both through
  qdrant/bfb#198.

## Random samples, as Qdrant answers them, decided 2026-12-13

Beyond the ten features of 2026-12-11: the first of three that bfb's
scroll subcommand and Qdrant's query API reach (sample, then groups, then
`order_by`).

- **What Qdrant does.** `sample: random` scrolls each segment at random:
  uniform draws over its visible points, or, under a selective filter,
  the points the payload index admits and a reservoir sample of them; the
  segments' picks are merged weighted by their sizes. Every point is
  scored 1.0, an offset is taken as `limit + offset` picks, and
  `score_threshold` is ignored (the collection applies it only to fusion).
  Over prefetch stages, it samples the points the stages returned. A
  sample type other than `RANDOM` is "invalid sample type value N".
- **What strawmANN did.** Refused `sample` by name, and answered the
  `/qdrant.Points/Query` RPC, which bfb's `sample` and `sequential`
  scroll modes send, as a legacy alias.
- **What strawmANN does.** `scroll.sampleRandom`: uniform draws over the
  offsets, kept when live and admitted by the filter, distinct through an
  open-addressed table in the worker's workspace; after `8 x want + 64`
  misses (a selective filter) a reservoir pass over every offset fills
  what is left, so a rare filter still returns all its points. Over
  prefetch stages, a partial Fisher-Yates draw over the stages' distinct
  ids. `/qdrant.Points/Query` is answered as a `QueryBatch` of one.
- **Checked against Qdrant.** At the pin, through qdrant-client, on 2,000
  points: 68 checks (unfiltered limits 1 to 100, a 10% filter, a filter
  admitting two points, threshold, offset, payload, prefetch of 5 and 50)
  hold on both engines, with the same refusal for an unknown sample type.
  4,000 draws of 5 cover every point on both, at most 22 (strawmANN) and
  23 (Qdrant) times each.
- **The harness.** `FEATURES=sample` adds W26: a collection with a keyword
  `color` of ten, then bfb's scroll subcommand at `mode: sample`
  unfiltered and filtered on one color, and `mode: sequential` (each walk
  opened at a sampled point, then paged by id) filtered, all saturating.
  No recall: a random page has no truth.

## Groups, as Qdrant answers them, decided 2026-12-13

The second of the three features of 2026-12-13.

- **What Qdrant does.** `QueryGroups` runs the query in rounds
  (`GroupByDriver`, lib/shard/src/grouping). Each round asks for
  `limit x group_size` points that carry the key and were not fetched
  before, every prefetch stage's limit multiplied by `group_size`. At most
  five rounds collect, skipping points of groups already full (a
  `Match::Except` per key kind), until the best `limit` groups are full;
  then at most five fill, asking only for the best groups not yet full (a
  `Match::Any` per kind, ANDed). A point joins a group for each distinct
  string or integer key it holds; one with any other key joins none but
  counts as fetched. The best groups are those whose best hit scores
  highest, each with its `group_size` best hits. A non-negative integer key
  is `unsigned_value`, a negative one `integer_value`. `group_by` must not
  be empty, `limit` and `group_size` at least 1.
- **What strawmANN did.** Answered `/qdrant.Points/QueryGroups` as
  unimplemented.
- **What strawmANN does.** `core/groups.zig` keeps the driver's state and
  is the round's extra filter, ANDed into every search of the round
  (`requestPredicate`), stages included. A fill round on a key with a
  payload index lists its points from the postings of the groups it fills,
  verified, and hands them to the planner as a selection: evaluating the
  key at every point a walk visits cost 150 ms a query on a key of a
  thousand values at 20,000 points, the planner's scan of the listed points
  under 6 ms. `limit x group_size` is bounded by the page bound (4,096).
  `lookup_from` and `with_lookup` are refused by name.
- **Checked against Qdrant.** At the pin, through qdrant-client, on 2,000
  points per metric (cosine, Euclid, dot) whose key mixes integers,
  negative integers, strings, lists, doubles, nulls, empty lists and
  absent keys: 210 exact queries (1 to 30 groups of 1 to 10, a filter, a
  threshold, payload, a key of 200 values that fills) return the same
  groups, hits and scores, groups tied on one shared best hit compared as
  ties; RRF over two stages and a sample have the same shape (each round
  re-ranks, so many groups lead at the same fused score and Qdrant picks in
  hash order); the three validation refusals match. The same holds with a
  keyword index on the 200-value key. With a keyword index on the mixed key
  Qdrant's own answers change (19 of 225 differ from its unindexed ones,
  skipping nearer points of integer groups); strawmANN keeps the unindexed
  answer, since an index should not change a result.
- **The harness.** `FEATURES=groups` adds W27: the corpus uploaded with a
  keyword `doc` of a thousand and a `color` of ten, then the corpus's
  queries as 10 groups of 3 by `doc` at one client and saturating, and 5
  groups of 10 by `color` saturating. bfb sends `group_by` from a search
  config through qdrant/bfb#199 (347ba46, stacked on #198), so the rows are
  refused by name (`BFB_LACKS`) until that lands and the pin moves. The
  collection takes Qdrant's shipped full-scan threshold (10,000 KB), as W12's
  does (corrected 2026-12-14): each fill round filters to the best groups'
  keys, 1% of the points, and at the harness's 10 KB Qdrant walked the graph
  for it, so on 20,000 points 121 of 200 queries came back with a short group
  and 558 of 1,705 full groups with farther hits than their nearest; at
  10,000 KB none did. A first 20k smoke, quoted here as strawmANN at 1.65x to
  2.0x, ran Qdrant without its graph (the smoke skipped
  `finish_qdrant_index`) and is withdrawn.

## Order by, as Qdrant answers it, decided 2026-12-14

The third of the three features of 2026-12-13.

- **What Qdrant does.** An `order_by` (a Scroll's, or a query's) pages the
  points by a payload field's values (`read_ordered_filtered`,
  lib/segment/src/segment/read_view/order_by.rs). Only an index that orders
  serves it: an integer one with its range index, a float or a datetime one
  (`numeric_view`); any other key is a bad request naming it. Each of a
  point's values is a row of its own, so a point with two values comes back
  twice, and equal rows of one point once. Rows run from `start_from`,
  inclusive, in the direction asked, an integer value reported as `int`, a
  float one as `float`, a datetime as its microseconds. A filtered order
  either streams the index checking each point, or reads every point the
  filter admits and sorts them, whichever its estimate says checks fewer
  points (`should_pre_filter`). Every point scores 1; a Scroll's `offset`
  is refused with an order, and its page has no next offset.
- **What strawmANN did.** Refused both by name as unimplemented.
- **What strawmANN does.** `core/order.zig`, with the same two plans chosen
  the same way. The index's entries are hints, so each is checked against
  the point's payload, which also gives the exact integer the `f64` key
  stands for. Rows of equal value go by point id in the direction asked:
  Qdrant orders them by internal offsets no client can see, and its
  cross-segment merge by `(value, id)`. An order sorts the index's unsorted
  tail on every read (a range only scans it), which held W28 at 0.6x of
  Qdrant with 3,600 entries in it; the first order to find a tail of 64
  merges it under the index's exclusive lock, and the next ones stream the
  sorted part alone. An order over prefetch stages orders the points they
  returned. An order in a groups query is refused by name: every point
  scores 1, so its groups would rank in no order a client could rely on.
- **Checked against Qdrant.** At the pin, through qdrant-client, on 2,000
  points with an integer field (lists with repeats, negatives, doubles and
  strings the integer index skips), a float one (integers, lists) and a
  datetime one (offsets, fractions, lists, non-dates), all indexed, then
  overwritten in part (to the same payload and to another) and deleted in
  part: 288 Scroll and Query pages (both directions, six starts including
  datetimes, four filters from none to one point in a hundred, limits 1 to
  300, offsets) give the same rows and values, rows of equal value compared
  as ties; 12 orders over a prefetch match; the four refusals (no index, a
  keyword index, an offset, a bad path) match. The check also found a
  Scroll that does not set `with_payload` answered without payloads, where
  Qdrant's default is to return them (fixed, a31eea7).
- **The harness.** `FEATURES=order` adds W28: points with an integer `price`
  of a million values and a `color` of ten, then Scroll pages of 10 by price
  ascending and, among one color, descending, both saturating. bfb sends
  `order_by` from a scroll config through qdrant/bfb#201
  (34fd4cd, stacked on #199), so the rows are refused by name
  (`BFB_LACKS`) until that lands and the pin moves. A 20k smoke had
  strawmANN level with Qdrant (1.0x to 1.06x).
- **Updated 2026-12-19.** The Qdrant OpenAPI comparison showed that the
  integer index capabilities also affect facets and formula values.
  Lookup-only indexes now refuse ordering and range-only indexes refuse
  facets. The snapshot keeps the existing tag for a full integer index
  and uses distinct tags for the two restricted modes.

## The filtered feature rows take Qdrant's shipped full-scan threshold, decided 2026-12-15

W18 (tenants), W21 (range) and W24 (text match) filter dense searches, and
their collections kept the harness's 10 KB floor: at d=128 Qdrant walked its
graph for any filter over about 20 points, while strawmANN's plan, which
ignores the setting, scanned W24's 1,600 matches. The 1214 features nights
read that as a 6.9x to 9.0x strawmANN lead on W24. A Qdrant-only A/B on
sift1m, one pass each, dee95af44:

| row | Qdrant at 10 KB | at 10,000 KB | strawmANN (1214) |
|---|--:|--:|--:|
| W24 | 440 | 2,233 | 3,122 |
| W24-sat | 3,798 | 17,997 | 35,274 |
| W24-wide-sat | 1,842 | 9,079 | 6,315 |
| W18-global | 2,628 | 4,257 | 4,670 |
| W18-global-sat | 24,830 | 41,553 | 64,474 |
| W21-sat | 10,325 | 9,396 | 6,206 |

All three now take `W12_FULL_SCAN_THRESHOLD_KB`, as W12 and W27 do. Their
rows are STALE against 1214 by design. Qdrant now leads W24-wide-sat
(strawmANN 0.70x), and its W24 deficit shrinks to 1.4x to 2.0x, which is the
gap worth a profile.

## Qdrant release pin, 2026-12-19

The native benchmark and wire reference move from `dee95af44` to
`636e53de6bd4be5cf2b688c1fb0a6fb6dc046e2e`, 170 commits later on `dev`.
The supplied Cargo release build from `../qdrant/target/release/qdrant`
reports `1.20.5-dev` and that full commit at startup. The copy at
`~/.cache/strawmann/qdrant-ab/bin/qdrant-dev-636e53de6` has SHA-256
`185d325cf1ebaab98f758cf38177a0499435500e3bb764bbd6c15896b5a069a5`.
The adjacent JSON records the release profile, build time and provenance.
The previous binary and its sidecar remain available. bfb stays at `1498125`.

Update 2026-12-22: the bfb line above was already out of date. The harness has
pinned bfb at `4a5ae54`, the head of draft qdrant/bfb#198, since 2026-12-12
(`bench/harness/bfb_pin.py`).

The default PiPNN graph building flag is now on (#11820). With automatic
selection, an eligible main graph with at least 30,000 points and a matrix
scorer can use PiPNN. The pin also adds a rescoring strategy option
(#12171) and per-prefetch scores on the query wire. Benchmark comparisons
need fresh conformance and recall measurements on each corpus. The gRPC
checks on temporary collections do not qualify any published row.

Cosine preprocessing now retries an overflowing squared length in fp64
(#12099). For example, the new binary stores `[3e37, 4e37]` as
`[0.6, 0.8]`. The engine and the Rust oracle now use the same fallback
and retain the existing SIMD accumulation and scaling for ordinary inputs.

## Qdrant release pin, 2026-12-21

The native benchmark, wire reference and differential model tester move to
`534611115fc4e775a1fa167c6755d520fe2d0ec1` on `dev`, 13 commits past
`636e53de6`. The supplied Cargo release build from
`../qdrant/target/release/qdrant` reports `1.21.1-dev` and that full commit
at startup. The copy at `~/.cache/strawmann/qdrant-ab/bin/qdrant-dev-534611115`
has SHA-256
`d4c9ff5c8d9518110fbd16f2522b81371a4eaac6b06ba22b21631c7cdb036bb4`, and the
adjacent JSON records the release profile, build time and provenance. The
previous binary and its sidecar remain available. bfb stays at `1498125`.

Update 2026-12-22: here too the bfb pin is `4a5ae54` (since 2026-12-12), not
`1498125`.

The range carries the exact facet fix (#12267), sparse postings removed with
a deleted vector (#12266) and an HNSW healer fix (#12237). Distance code is
unchanged. `RescoringAuto` changes meaning (#12180): the shard keeps the best
`oversampling * limit` candidates of all segments by quantized score and
rescores only those, and a segment whose original vectors are in RAM rescores
its own share when the search is sampled over several segments. Quantized
rows (W6, W14) need fresh measurements. The proto drops the shard history
from `LocalShardInfo`, which neither strawmANN nor bfb reads. No corpus is
licensed on this pin yet.

## A graph walk that comes back short gives way to a scan, decided 2026-12-23

HNSW does not promise that every node is reachable, and on a small graph or
one with many equal scores the repair cannot always link an orphan. When a
walk ends with fewer than `ef` hits it has spent every node it can reach, and
`hnsw.Index.searchFiltered` scores the admitted covered points instead. The
page is not the measure: a walk of part of the graph can fill it with the wrong
points (112 points, `limit` 40, `ef` 256: 37 of 60 queries). A filter that
matches fewer than `ef` points pays the scan each time; a walk that filled its
heap is unchanged. An `ef` that covers the graph is therefore exact on float32.

## What a filter knows of its selection, decided 2026-12-23

- **An upper bound is worth planning with.** A group round or a stage's
  exclusions narrow a filter by a test the index bits do not hold, and the
  planner used to be told nothing, so a filter of a few points walked the
  graph. It now gets the filter's own count as an upper bound (`at_most`),
  and a scan narrows the bits first.
- **Rows deleted before the filter reads them stay out.** A deleted row keeps
  its payload. An upsert could revive it between the filter's read and the
  visit, and the point came back on its old payload. The filter takes the
  tombstones first and leaves those rows out.
- **Boolean and uuid fields answer from their postings.** They were indexed
  and never read as a selection. A build links no payload block for either.
- **A full frontier drops its worst eighth in a filtered walk.** Such a walk
  queues every rejected node it crosses while it is short of `ef` hits, and
  finding the worst entry again at each push made it quadratic. Dropping half
  was tried and cost a rare filter recall. Graph builds keep the old rule, so
  graphs do not change.
- **Left as they are.** An unindexed geo condition does not refuse a longitude
  out of range in a stored payload, which Qdrant's index drops. A tenant under
  `should` on a collection with `m: 0` and `search_allow_exact: false` is
  refused, which is the stricter reading.

## What the harness refuses to publish or overwrite, decided 2026-12-23

- **Publishing takes three passes.** No noise floor is folded below
  three, so two passes leave every ratio unbanded. `publish.py` refuses them and
  `fullrun.py` says so at the start.
- **A W15 recall whose answers leave the truth is no recall.** `non_matching`
  or `excess` above zero means the engine returned documents the exact
  scoring does not, so the row carries none.
- **`qdrant_ab.py` refuses labels that hold results.** `--labels` can name any
  result set, a published one included, so it never deletes one to start.
- **A night checks its inputs first.** A missing corpus, Qdrant binary or
  pinned bfb exits before the night's directory exists. A missing binary goes
  to stderr with exit 97, with no `night.log`.
- **Ingest is upload plus wait.** The reports printed the wait alone, which
  is not how long a load takes.
