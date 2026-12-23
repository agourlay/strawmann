# Backlog

Two sections. **Findings** is what is still unmeasured or unexplained, in
priority order, and nothing else: an item that closes is deleted, and its
number is not reused, since commits and code cite items by number ("findings
62"). **Next** is what is ready to build, waiting on a decision, or scheduled,
and points at the findings it answers. Why a choice was made goes to
[`decisions.md`](decisions.md); everything else lives in the commit that did
it and in the test that holds it.

Every finding reads the same way: **Now** is what the current page publishes,
**Known** is what has been measured, **Ruled out** is what was tried and lost
(so it is not tried again), **Open** is the question left.

## At a glance

The current pages are all on Qdrant `dev` e58b886f3 in release mode: the 1130
pairs for BM25 x4 (T2), dbpedia-openai-1m and laion-small-clip, and the 1201
pairs for sift1m and h-and-m (T4). The pin moved to `dev` 534611115 on
2026-12-21 (decisions.md). No corpus is licensed on it yet. The next pair
for each corpus is STALE against these by design.

| # | Finding | Where | Open question | Moves with |
|---|---------|-------|---------------|------------|
| 74 | SQ8 lead lost at high `ef` | dbpedia, h-and-m | twice Qdrant's demand DRAM per query | engine work |
| 75 | Per-query cost on wide rows | laion, h-and-m | what bounds IPC, and the cores a batch loses | engine work |
| 76 | W14-2bit carries no ratio | sift1m | none on this side | qdrant#11882, then a repin |
| 77 | Cost of crossing rejected points | h-and-m W16 | how far to walk before scanning | validate the bridge limit on W16 and W12 |
| 7 | 1% selectivity has no recall trade | h-and-m | occupancy; whether to offer a trade | a decision |
| 8 | Pending tail at d=1536 | dbpedia | the drainer's `ef_construct` search | engine work |
| 11 | W11's rebuild takes over | dbpedia | a tail that outruns the drainer | engine work (item 8) |
| 62 | Pass 1 runs faster | dbpedia | why re-read pages are faster | a decision, then a probe |

Counters below are per query from each label's `rows.json`: demand DRAM is
`perf_dram_fills` x 64 bytes, cores busy is `oncpu_s` over the row's duration.

## Findings

Ranked by what a wrong or missing number costs.

### P1. What costs a number on the headline page

**74. strawmANN lost the SQ8 lead at high `ef`.**

- **Now.** dbpedia 1130: W6 0.98x, W6-ef256 0.91x, W6-ef512 0.88x. h-and-m
  1201 reads the same shape: W6-ef128 0.97x, ef256 0.91x, ef512 0.87x. Both
  still lead at ef 32 and 64 (1.23x and 1.07x, 1.26x and 1.08x).
- **Known, on the current pairs.** strawmANN runs fewer instructions at about
  Qdrant's cycles, stalled on twice the demand DRAM, and holds fewer cores:

  | Row | Instructions | Cycles | IPC | Demand DRAM (KiB) | Cores busy |
  |-----|--------------|--------|-----|-------------------|------------|
  | dbpedia W6 | 1.00M / 1.79M | 1.75M / 1.83M | 0.57 / 0.98 | 2,092 / 1,043 | 7.3 / 7.8 |
  | dbpedia W6-ef256 | 1.76M / 2.90M | 3.15M / 3.15M | 0.56 / 0.92 | 3,857 / 1,883 | 7.2 / 8.0 |
  | dbpedia W6-ef512 | 3.21M / 4.98M | 5.72M / 5.62M | 0.56 / 0.89 | 7,117 / 3,477 | 7.1 / 8.0 |
  | h-and-m W6 | 0.86M / 1.35M | 1.36M / 1.43M | 0.63 / 0.94 | 1,853 / 1,109 | 7.4 / 7.8 |
  | h-and-m W6-ef256 | 1.47M / 2.04M | 2.33M / 2.30M | 0.63 / 0.89 | 3,218 / 1,845 | 7.2 / 7.9 |
  | h-and-m W6-ef512 | 2.65M / 3.33M | 4.06M / 3.93M | 0.65 / 0.85 | 5,517 / 3,215 | 7.1 / 8.0 |

  (strawmANN / Qdrant.) At ef 256 the cycles per query are equal on both
  corpora, so the published 0.91x is the cores-busy ratio alone. h-and-m is
  the same finding as dbpedia, not a second one.
- **Known, how it got here.** The lead went on 1110 (W6 0.94x from 1.13x on
  1008): Qdrant's W6 ran 13 to 19% faster on that pin with a third fewer
  instructions per query (plausibly qdrant#10975's VNNI kernels).
- **Taken.** Prefetching Stage 2's rescore rows whole (ab-1112, now the
  default): +1.7 to +2.1% and -16 to -18% demand DRAM. dbpedia W6's demand
  DRAM read 2,444 KiB on 1110 and reads 2,092 on 1130.
- **Ruled out.** The eighth core. `--workers 8` on dbpedia-100K's ladder
  (ab-1112) read W6 +3.1%, ef256 +2.3% and ef512 +1.4% while cycles per
  query rose 5 to 10%: the rows are bound by memory, and another worker
  shares the same stall (decisions.md, "The 1112 A/B chain's flags").
- **Open.** SQ8's demand DRAM per query, 1.7x to 2.0x Qdrant's at IPC 0.56
  to 0.65. The cores-busy ratio is how the loss shows, not a lever.

**75. Per-query cost on wide rows.**

- **Now.** laion 1130: W4 1.06x and W5 0.88x, where sift1m 1201 reads 1.93x and
  1.60x. h-and-m 1201: W4 0.83x and W5 0.78x. dbpedia 1130: W4 and W5 parity.
- **Known, on the current pairs** (strawmANN / Qdrant):

  | Row | Instructions | Cycles | IPC | Demand DRAM (KiB) | Cores busy |
  |-----|--------------|--------|-----|-------------------|------------|
  | sift1m W4 | 0.80M / 1.11M | 0.56M / 1.06M | 1.43 / 1.04 | 74 / 1,043 | 7.6 / 7.8 |
  | laion W4 | 0.65M / 1.10M | 1.26M / 1.39M | 0.51 / 0.79 | 1,663 / 1,646 | 7.4 / 7.8 |
  | laion W5 | 0.60M / 0.96M | 1.24M / 1.22M | 0.48 / 0.79 | 1,728 / 1,389 | 7.0 / 7.9 |
  | h-and-m W4 | 0.91M / 1.67M | 3.07M / 2.75M | 0.30 / 0.61 | 2,726 / 2,074 | 7.2 / 7.9 |
  | h-and-m W5 | 0.86M / 1.54M | 3.05M / 2.66M | 0.28 / 0.58 | 2,724 / 1,988 | 7.1 / 8.0 |
  | dbpedia W4 | 1.16M / 2.32M | 3.95M / 4.64M | 0.29 / 0.50 | 4,064 / 4,046 | 7.2 / 7.9 |

  - Every wide corpus runs strawmANN at about half Qdrant's instructions and
    about half its IPC. On laion and dbpedia the demand DRAM is equal; on
    h-and-m strawmANN pulls 1.3x Qdrant's and spends 12% more cycles, which
    with 0.7 fewer cores is the 0.83x.
  - Batching: Qdrant's cycles per query fall 12% from W4 to W5 on laion
    (10,792 to 12,860 q/s, +19%) at 7.9 cores; strawmANN's fall 2% and its
    cores busy fall from 7.4 to 7.0 (11,491 to 11,330 q/s). W5's 0.88x is at
    equal cycles per query: it is occupancy.
  - On sift1m `collection.Probe.prefetch` asks for the whole 512-byte row
    (b3ca8d2, demand fills 12,400 to 3,000 a query), while laion's 2 KiB rows
    get their first line, and about 880 rows a query arrive as demand misses
    (measured on 1109).
- **Not a like for like.** The W10 ladder's lead at ef 128 (laion 1.34x) runs
  `-p 8`, where Qdrant holds 5.8 cores against 7.0.
- **Ruled out.** The fan-out of a batch over the workers (ab-1110: serial
  11,160 against fan-out 11,156). A wider fp32 prefetch (ab-1112: -2.1% at
  512 bytes, -10.6% at the whole row, with demand DRAM down 56%), so the
  stall is not misses a wider hint buys back.
- **Open.** What bounds the IPC at about half Qdrant's on equal DRAM per
  query, why h-and-m pulls 1.3x the DRAM, and where a batch's 0.4 cores go.

**76. sift1m's W14-2bit carries no ratio.**

- **Now.** sift1m 1201: recall@10 0.9735 against 0.8741, so the report refuses
  the row as unequal recall.
- **Known.** Qdrant's TurboQuant 2-bit recall fell from 0.944 to 0.874 on
  e58b886f3, bisected to qdrant#11625 (decisions.md). A fix is open as draft
  qdrant#11882 (W14-2bit 0.980 on the branch, perf profile).
- **Open.** On the branch: index build time, and the AVX-512 VNNI and NEON
  kernels. Recheck recall on the 2026-12-21 pin (534611115) with PiPNN
  enabled by default. The branch measurement above used a different binary.

### P2. What the licensed numbers are made of, and what the run costs

**77. When should a two-hop walk give up and scan the matches?**

- **Now.** h-and-m W16 ran at 0.18x to 0.38x Qdrant's throughput on 1201.
  The 2026-12-16 local A/B compared strawmANN `3e38083` against itself with
  the automatic planner. The published Qdrant comparison is unchanged.
- **Known, W16.** Both run orders favoured the default `payload_m=16` over
  `PAYLOAD_M=0`. Medians of two builds per setting from
  `bench/results/hnm-blocks-1216/` (off / on, client p99 at saturation):

  | ef | Queries/s | Gain | Recall@10 | p99 (ms) |
  |----|-----------|------|-----------|----------|
  | 32 | 2,072 / 2,175 | 5.0% | 0.99548 / 0.99825 | 99.7 / 96.8 |
  | 64 | 1,675 / 1,816 | 8.4% | 0.99811 / 0.99927 | 125.3 / 123.6 |
  | 128 | 1,503 / 1,637 | 8.9% | 0.99934 / 0.99972 | 135.8 / 129.5 |
  | 256 | 1,680 / 1,994 | 18.7% | 0.99974 / 0.99985 | 108.8 / 91.9 |
  | 512 | 1,254 / 1,551 | 23.7% | 0.99984 / 0.99994 | 144.7 / 120.1 |

  Blocks saved 5 to 19% of cycles and 7 to 17% of demand DRAM per query.
  The 148 blocks added 6.22M links, about 144 MiB of peak RSS and 48 s
  per rebuild (21 to 69 s). At ef 256 the extra build time pays back
  after about 515,000 queries at saturation if building and serving run
  sequentially.
- **Known, W12.** At 10,000 KiB the minimum block holds 1,250 points.
  The 100 keywords average 1,051 points each. The default pair built zero
  blocks and throughput differed by at most 1.3%. At 7,000 KiB all 100
  values qualified. Across two pairs, blocks cost W12-sel10 11 to 30%
  throughput and 23 to 55% more demand DRAM at fixed ef. With blocks,
  ef 64 reached 4,030 q/s at 0.99948 recall against 3,330 at 0.99897
  for ef 128 without blocks. Keyword assignments varied by upload and
  recall used fixed keywords while the load client drew random ones.
- **Ruled out.** The ef 256 rebound also occurs with blocks disabled.
  Blocks alone cannot explain it.
- **Known, the rebound.** A separate trace on 1216 confirmed all 285
  predicted switches from two-hop at ef 128 to scan at 256 (4,501 to
  5,156 matches). Their summed search time fell from 15.85 to 1.19 s
  while the other 9,715 queries rose from 24.79 to 31.82 s. Just 100
  queries on two shoe filters took 33% of the total at ef 128. Across
  the 285, 94% of expansions crossed rejected neighbours. Forced two-hop
  ran at 117 and 103 q/s on the subset. Forced scans had perfect recall
  but both timing runs exceeded the foreign-load budget.
- **Taken.** For counted filters on the automatic, original-vector
  path, scan if the walk needs more than one bridge per four matches. Each
  bridge can score up to four neighbours. The first full W16 pass
  measured 2,415 q/s at ef 256 and 1,971 at 512 (+21% and +27% over
  the earlier medians). The host flagged ef 32, 64 and 128 on this
  pass. Both ef 128 candidate timings (2,774 and 2,746 q/s) and the
  fresh control (1,562 q/s) were flagged, so the ef 128 gain still
  needs a quiet rerun. Recall@10 held across the ladder. Local
  measurements and flags are in `bench/results/hnm-plan-1216/`.
- **Known, Qdrant source review (dev `dee95af44`).** The W16 harness
  leaves ACORN off. Qdrant chooses a scan or graph search from cardinality
  estimates and, when needed, sampling (`hnsw/read_view/dispatch.rs`).
  It can start at a matching entry point or filtered seeds (`graph.rs`).
  ACORN limits work per expansion in both `graph_layers.rs` and
  `graph_layers_batched.rs`. We found no switch back to a scan based on
  cumulative traversal work. Whether either graph path has the same
  slowdown on the 285 queries remains unmeasured.
- **Open.** How does the bridge limit trade work already spent walking
  against the cost of scanning the covered prefix on other distributions?

**7. At 1% selectivity strawmANN offers only the exact answer.**

- **Now.** W12-sel1 leads at recall 1.0000 on sift1m (2.14x), laion (1.20x)
  and dbpedia (2.76x), and reads 0.93x on h-and-m, flat across `ef` in both
  engines. On dbpedia Qdrant's ef 32 point serves 3,825 q/s at recall 0.9819
  against strawmANN's 3,840 at 1.0000, so under load the trade Qdrant offers
  buys it nothing there.
- **Known.** strawmANN scans the ~1,900 matches at every `ef`, flat at recall
  1.0000, because below `1/m0` the walk strands (0.888 recall at twice the
  cost, in-process), while Qdrant's walk trades recall for speed. At d=1536
  the scan is 0.96 ms on one core, reading 11.7 MB of scattered rows at about
  12 GB/s. With two in flight (0925) Qdrant's ef 64 point read 0.79x at recall
  0.9963; since 2026-10-06 the W12 rows run W4's client (64 in flight), where
  the scan's cost per query decides it rather than its latency.
- **Ruled out.** An SQ8 pre-score: `bench12` is unquantized, and the SQ8
  bounds were only fixed at this width on the 0927 pair (T4 `|Δscore|` p50
  9.7e-4, from 4.9e-1). Software prefetch in `searchSelected` (2026-09-24:
  0.75x to 0.80x).
- **Known, h-and-m 1201.** The 0.93x is occupancy, not the scan's cost: equal
  cycles per query (2.57M against 2.60M) on 7.2 cores busy against 7.9, with
  0.64M instructions against 1.57M and 3,510 KiB of demand DRAM against 2,050.
- **Open.** Whether to offer a recall trade at all, now that no page shows
  one winning. Splitting one query's scan across idle workers would cut the
  latency but is an occupancy choice, not a cheaper scan (see Next).

**8. The exhaustive pending tail costs 15x at d=1536.**

- **Now.** dbpedia 1130: W11-steady 520 q/s over the append against Qdrant's
  498 (no ratio published on the row).
- **Known.** Until a point is indexed every query scans it: on 0927 a 5%
  append took search from 3,570 to 244 q/s over 49,500 pending vectors (304
  MB). Since 2026-09-29 a background drainer links the tail into the live
  graph (`collection.drainTail`, decisions.md), started by a search, an info
  call, or (since 2026-09-30) an upsert to a `.ready` collection.
  - At d=128 and d=512 it keeps up with the writer while a search runs
    (`drain linked=58000 ... pending=0` on sift1m), so W11-steady never
    crosses `rebuild_ratio` there and measures the incremental path
    (`workloads.W11_STEADY_RATIO`).
  - At d=1536 it links about 1,020 points/s against the search while the
    writer sends 1,900 (1130 pass 1: `drain linked=82200 chunks=87 ms=79497
    pending=106700`, 1,034 points/s over W11-steady and W11 together). During the append search reads within 8
    to 17% of `--no-drain` (412 and 445 against 381 q/s); 22 s after it the
    tail is gone and search runs 900 to 1,800 q/s, where `--no-drain` stays at
    134.
  - In-process at d=1536 (2026-11-11) a drained point costs 1,564 us: 1,065
    in its `ef_construct` search and 477 in re-pruning full neighbour lists.
- **Ruled out.** `--prune-memo`: cut the re-prune to 149 us with the same
  graph, flat through the server (ab-1112: W11-steady 518 to 524, W11 154 to
  153), reverted.
- **Open.** The in-append half at d=1536: at about 2 ms of core per insertion,
  keeping up with 1,900 points/s is about four of the eight cores. The
  `ef_construct` search is the lever left.

**11. W11's rebuild takes over where the writer outruns the drainer.**

- **Now.** dbpedia 1130: W11 111 q/s over the append against Qdrant's 66 (no
  ratio published on the row). No other corpus rebuilds inside W11: on
  sift1m, laion and h-and-m every drain ends at `pending=0`.
- **Known.** W11's fifth of the corpus arrives at 3,300 points/s, faster than
  the drainer links (item 8), so the tail crosses `rebuild_ratio` and a
  rebuild takes over. It still does not publish within the row: every 1130
  pass ends on `rebuild start points=1176300 pending=106776` (1,177,820 and
  1,178,900 in the other two), `extending from 1069524`, and no `published`,
  so the queries scan a pending tail of about 107,000 vectors.
- **Known, the build's priority.** Since 2026-09-25 builds run at nice 10, as
  Qdrant's HNSW builds do (decisions.md). Run-queue wait over the row was
  1,568 s at normal priority (0925), 867 s at nice 10 (0927), and reads 509 to
  512 s on 1130 against Qdrant's 1,283 to 1,377 s.
- **Open.** Search during a rebuild that does not publish within the row.
  Anything that lets the drainer keep up (item 8) removes the rebuild from
  the row.

**62. strawmANN's first pass of a dbpedia night runs faster.**

- **Now.** 1130 shows it at about 3%: pass 1 reads W10-ef32 10,306 against
  10,050 and 10,016, W10-ef128 3,690 against 3,598 and 3,575, W4 3,676 against
  3,605 and 3,591, at fewer cycles (W10-ef32 1.34M against 1.37M and 1.38M) and
  flat instructions (0.467M, 0.465M, 0.465M). It is again the only pass whose
  cgroup was reclaimed: 73,535 pages stolen by W10 against 0, 0.27 GB of
  engine swap against 0, file RSS 26.7 against 28.4 GB. Less pressure than
  1110 (19.0 GB), and a smaller effect. W11-steady reads 560 against 520 and
  517.
- **Known, on 1110 and 1008 (5 to 9%).** The same work at fewer cycles. On
  1110 pass 1 read W10-ef32 10,617 against 10,029 and 10,087 (cycles per query 1.26M against 1.38M,
  instructions flat at 467k), W10-ef128 +7%, W4 +2.5%; 1008 reads the same.
  W11-steady reads 600 against 574 and 566 (the former item 3): the drainer
  and the tail start every pass in the same state and the engine's total
  instructions over the row are equal, so pass 1's lower instructions per
  query there are the drainer's fixed cost spread over more queries.
- **Known, the cause is memory.** Pass 1 is the only pass that starts after
  strawmANN's arena wipe of 0.64 GB rather than a Qdrant pass and a 7.6 GB
  one, and it runs under pressure: about 10 GB less file RSS at W10 (19.0
  against 29.4 GB), 1.2 GB less anonymous, W1 with 30,576 major faults against
  0, and a recall sweep that paged 2.77M faults against 0.75M and 0.84M.
  Qdrant's W10 is flat at 31.2 GB file RSS every pass. h-and-m 1109's slow
  pass 3 is its most resident (4.3 against 3.6 and 3.4 GB file RSS).
- **Confirmed on purpose.** ab-1112's reclaim-dbpedia (one upload, three
  rounds each): W10-ef128 3,636 resident against 3,851 after the engine's
  cgroup was reclaimed and read back (+5.9%), W10-ef32 10,150 against 10,821
  (+6.6%), at equal instructions per query.
- **Ruled out.** Huge pages: `anon_huge_bytes` and `file_pmd_bytes` are 0 on
  every row of every pass.
- **Instrumented.** Since 2026-11-11 each row records the host's
  `MemAvailable` and used swap and the engine's `VmSwap`
  (`procstat.memory_state`).
- **Open.** Why re-read pages run faster than the ones the engine wrote, and
  whether every pass should start from the same state (see Next).

## Next

### To build

- **A/B the 2026-12-22 review.** The whole-codebase review landed bug fixes
  and moved code in the hot paths (047eb2b against the last commit of that
  day), and nothing was measured. `searchOne`, the walk and the kernels compile
  to the same instructions, but `Collection`, `Graph` and the filter
  `Condition` changed layout. Rows, by what moved: W3 and W4 (the reader
  counter has a cache line of its own), W2 (the build and the drainer share
  one claim loop), W12 with an unindexed filter, W24 and BM25 ingest (the
  tokenizer picks a splitter through a union), W25 (fusion and MMR split).
- **A/B the 2026-12-23 review with it.** Its engine fixes are unmeasured too.
  A walk that ends below `ef` now scans (rows with a selective filter that
  still walks: W12, W16), a query whose prefetch or MMR stage has a filter is
  run again when a hit was overwritten meanwhile (W25 under writes), and each
  row commit tests whether stored bytes are counted (W1, W11). The
  second review of that day adds a tombstone copy per filtered query, an upper
  bound for the planner under a group round (W27), selections from boolean and
  uuid postings, a filtered frontier that drops an eighth when full, and a repeat for
  any MMR or formula query whose hit was overwritten (decisions.md, "What a
  filter knows of its selection"): filtered rows W12, W16, W27 and W28. The
  differ and the text differ changed as well, and ran against no live engine:
  run both once before the next published pair.
- **Speed-only changes the review left for an A/B.** `flushOut` arming epoll
  when nothing is pending, the queue's pop paths, `Frontier.push` sifting up,
  the unused `turbo.Scalars.xm`, and PQ's two table builders.
- **Price the drainer's scratch.** `drainLive` makes a builder per thread for
  every chunk, which zeroes 4 bytes per point of capacity. A trickle of
  single upserts pays that each time. Keep the builders for the length of
  `drainTail` if a measurement says it matters.
- **Validate the bridge limit (item 77).** Repeat the h-and-m W16 ladder
  in reverse build order on a quiet host. Check laion W16 and h-and-m
  W12 with blocks on and off. Reuse identical W12 assignments and query
  filters for throughput and recall across arms. Check broad filters
  and concurrent writes, including a graph with a pending tail.
- **Check Qdrant on the same filters (item 77).** Replay the 285 queries
  at ef 128 and 256 on the full h-and-m index. Report the 100 shoe queries
  separately. Compare default filtered HNSW, explicit ACORN and exact scan
  at the same top 10. Use the conformance client to send ACORN on dataset
  queries and verify which path ran. Compare recall, latency, filter
  checks and distance computations. Only prototype a cumulative work
  limit if a graph path repeatedly costs more than scanning the matches.
- **Price the extra links (item 77).** Compare `PAYLOAD_M=4` and `8` with
  0 and 16 at matched recall, including build time and peak RSS. Test
  skipping redundant blocks during construction and limiting link
  expansion during search separately. Keep the current defaults pending
  those checks, then rerun the h-and-m pair against pinned Qdrant.
- **Run W17 (sparse) on a night.** Built 2026-12-11 (decisions.md, "Sparse
  vectors are served"), unmeasured: `FEATURES=sparse` on any vector corpus.
  strawmANN scores term at a time with no pruning; Qdrant's posting-list
  iteration is the comparison.
- **Run W20 (multivector) on a night.** Built 2026-12-11 (decisions.md,
  "Multivectors scored by MaxSim are served"), unmeasured:
  `FEATURES=multivector` on any corpus. The 2026-12-14 feature runs have
  Qdrant's half only: strawmANN then refused the multivector placement, which
  it accepts now. strawmANN scores MaxSim with one dot
  product per pair and no batching across a point's sub-vectors; Qdrant's
  per-pair scorer is the comparison, and its multivector build cost too.
- **Run W21 (range) on a night.** Built 2026-12-11 (decisions.md, "An
  integer index answers range filters"), unmeasured: `FEATURES=range` on any
  vector corpus. The integer row spans every selectivity, so it is the
  planner's comparison as much as the index's.
- **Run W23 (deletes) on a night.** Built 2026-12-12 (decisions.md,
  "Deletes past Qdrant's threshold vacuum the graph"): `FEATURES=deletes`.
  bfb is pinned to the draft qdrant/bfb#198 (stacked on #197); repin on dev
  once both merge.
- **Run W24 (text match) on a night.** Built 2026-12-12 (decisions.md,
  "Full-text match filters, as Qdrant answers them"): `FEATURES=text` on any
  vector corpus. The 20k smoke had strawmANN ahead on the narrow filter and
  level on the wide one; Qdrant answers the wide one from its index too, so
  that row compares the two indexes' intersection.
- **Land bfb's `group_by`, then run W27 (groups).** Built 2026-12-13
  (decisions.md, "Groups, as Qdrant answers them"): bfb branch
  qdrant/bfb#199 (347ba46, stacked on #198) awaits review; then repin bfb,
  drop `groups` from `BFB_LACKS` and run `FEATURES=groups`.
- **Land bfb's `order_by`, then run W28 (order).** Built 2026-12-14
  (decisions.md, "Order by, as Qdrant answers it"): bfb
  qdrant/bfb#201 (34fd4cd, stacked on #199) awaits review; then
  repin bfb, drop `order` from `BFB_LACKS` and run `FEATURES=order`.
- **Qdrant: group-by keeps collecting after its best groups are known.**
  Profiled 2026-12-14 on W27's shape (sift 20k, `doc` of 1,000, 10 groups
  of 3): the driver (lib/shard/src/grouping/driver.rs) always runs its five
  collect rounds unless the best groups fill, but each collect round returns
  the nearest points not fetched yet, so no group first seen after a round
  that saw `limit` groups can outrank them. Moving to fill once `limit`
  groups are seen took a REST replay of the driver from 6 or 7 searches a
  query to 2 or 3, with the same groups and hits as Qdrant's own answer in
  200 of 200 queries. Next: prototype it in Qdrant and A/B on a 1M corpus
  at the shipped threshold (20k sits at it: every collect round scans).
  The profile also has each search convert its `HasId` exclusion three
  times (estimate, optimizer cardinality, converter), 4.4%.
- **Qdrant: an index on a mixed key changes `except` results, and so groups.**
  Found 2026-12-13 by the groups parity check, reduced 2026-12-14: with a
  keyword index on a key, `match: { except: [strings] }` drops every point
  whose value there is not a string (an integer, a double, the integer of
  `[1, "a"]`), which the unindexed check admits; an integer index does the
  same to strings and doubles under `except: [ints]`. The group-by driver's
  collect rounds skip full groups with exactly such an `except`, hence the
  groups differences. Known upstream: #9068 (keyword, closed as not
  planned: one value type per indexed field) and #11750 (integer, open; a
  REST reproduction of both, and the group-by effect, commented 2026-12-14). strawmANN keeps the unindexed answer.
- **Run W26 (sample) on a night.** Built 2026-12-13 (decisions.md, "Random
  samples, as Qdrant answers them"): `FEATURES=sample` on any corpus. A
  20k smoke at 64 in flight had strawmANN ahead unfiltered and level on
  the filtered rows.
- **Run W25 (rerank) on a night.** Built 2026-12-12 (decisions.md, "MMR
  and formula queries, as Qdrant answers them"): `FEATURES=rerank` on any
  vector corpus. MMR costs `candidates x picks` stored-row comparisons, the
  formula one payload read per candidate.
- **Run W22 (disk) on a night, then cold.** Built 2026-12-11 (decisions.md,
  "The graph and the quantized codes take Qdrant's placements"): `FEATURES=disk`
  measures the mapped path warm. A read from disk needs the page cache dropped
  between upload and search on both engines, and `fadvise` from outside cannot
  reach strawmANN's unnamed files: a cgroup memory limit or a server-side drop
  is the likely way.
- **Give W18 (tenants) a recall join.** Its rows carry no ratio: bfb's
  tenants are random and no ground truth is restricted to one. W12's graded
  ground truth (`recall.py`, restricted per keyword) is the route, if bfb's
  keyword draw per point can be reproduced offline.
- **Land Qdrant's DBSF fix on a distance metric.** Confirmed on dev
  dee95af44 (decisions.md, "Prefetch fused by RRF and DBSF"): `score_fusion`
  normalises postprocessed scores larger-better, so on euclid and manhattan
  DBSF ranks the farthest points first. Draft qdrant/qdrant#12086 negates a
  smaller-better source before normalising it, at the collection level, the
  local shard and edge. strawmANN follows once it lands.
- **W16's unfiltered half.** Recall@10 0.9655 against Qdrant's 0.9728 on
  laion at ef 32, measured in-process at 5ae0616; the night's recall files
  carry no per-bucket split, so 1130 only confirms the whole row (0.9702
  against 0.9730, 0.73x to 0.96x). It is untouched by the filtered walk and
  most of laion's W16 gap.
- **Reclaim a text index's stale postings.** Overwriting or deleting a point
  leaves its postings in place until the index is rebuilt (on load), and from
  the first one every posting a query walks is checked against its document
  (src/text/index.zig). A collection whose texts are rewritten grows without
  bound and scores ever slower.
- **Refuse a full-text match of more than 64 tokens under the field's own
  tokenizer.** The decoder counts with the default one, so a query that a
  `code`, `whitespace` or `prefix` (phrase) index splits into more than 64
  tokens passes and matches nothing. The index is known only once the filter
  is bound (`preparePredicate`), which has no way to refuse a request.

### Waiting on a decision

- **Occupancy at 1% selectivity (findings 7).** Splitting one query's scan
  across idle workers is an occupancy choice, not a cheaper scan.
- **One start state for every pass (findings 62).** Reclaiming before each
  pass would level the passes. It is an operator decision: it changes the
  stamp.

### Next nights

Nothing scheduled. The next pairs run on Qdrant `dev` 534611115
(`QDRANT_BINARY=~/.cache/strawmann/qdrant-ab/bin/qdrant-dev-534611115`,
bfb 4a5ae54, the pin since 2026-12-12; corrected 2026-12-22), and each
corpus's §8 phase licenses the pin for it.

### Before any night

- After any reboot, `sudo bench/setup.py apply` (governor, boost), then
  `bench/setup.py check` right before setting the timer.
- Mask `apt-daily-upgrade.timer` for the night (unmask after), or add the
  permanent `Delegate=` drop-in.
- Close the other Claude and Codex sessions, Firefox and Slack.
