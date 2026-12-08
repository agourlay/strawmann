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
pairs for sift1m and h-and-m (T4).

| # | Finding | Where | Open question | Moves with |
|---|---------|-------|---------------|------------|
| 74 | SQ8 lead lost at high `ef` | dbpedia, h-and-m | SQ8's DRAM per query against Qdrant's | engine work |
| 75 | Per-query cost on wide rows | laion, h-and-m | what bounds IPC at equal DRAM | engine work |
| 76 | W14-2bit carries no ratio | sift1m | none on this side | qdrant#11882, then a repin |
| 7 | 1% selectivity has no recall trade | h-and-m | whether to offer one | a decision |
| 8 | Pending tail at d=1536 | dbpedia | the drainer's `ef_construct` search | engine work |
| 11 | W11's rebuild takes over | dbpedia | a tail that outruns the drainer | engine work (item 8) |
| 62 | Pass 1 runs 5 to 9% faster | dbpedia | why re-read pages are faster | a decision, then a probe |

## Findings

Ranked by what a wrong or missing number costs.

### P1. What costs a number on the headline page

**74. strawmANN lost the SQ8 lead at high `ef`.**

- **Now.** dbpedia 1130: W6 0.98x, W6-ef256 0.91x, W6-ef512 0.88x. h-and-m
  1201 reads the same shape: W6-ef128 0.97x, ef256 0.91x, ef512 0.87x. Both
  still lead at ef 32 and 64 (1.23x and 1.07x, 1.26x and 1.08x).
- **Known.** The lead went on 1110 (W6 0.94x from 1.13x on 1008, matched-recall
  SQ8 0.80x to 0.90x from recall 0.967 up). Qdrant's W6 ran 13 to 19% faster on
  that pin with a third fewer instructions per query (plausibly qdrant#10975's
  VNNI kernels). strawmANN still runs fewer instructions (0.96M against 1.79M)
  at equal cycles, but pulls 2.3x the demand DRAM per query (2,444 against
  1,056 KiB) at IPC 0.53 against 0.99, on 7.1 cores busy against 7.9.
- **Taken.** Prefetching Stage 2's rescore rows whole (ab-1112, now the
  default): +1.7 to +2.1% and -16 to -18% demand DRAM.
- **Ruled out.** `--workers 8` (decisions.md, "The 1112 A/B chain's flags").
- **Open.** SQ8's per-query DRAM against Qdrant's, the 6 to 14% left. Whether
  h-and-m's loss is the same cause is not measured.

**75. Per-query cost on wide rows.**

- **Now.** laion 1130: W4 1.06x and W5 0.88x, where sift1m 1201 reads 1.93x and
  1.60x. h-and-m 1201 reads W4 0.83x and W5 0.78x, not yet attributed.
- **Known, on laion 1109.** Qdrant gains 18% from batching (W4 10,933 to W5
  12,939) and strawmANN nothing (11,247 to 11,095). Both engines hold about 7
  cores on W4 (0.97x), so 1.03x is the work ratio (1.06x). strawmANN runs 40%
  fewer instructions per query (0.66M against 1.10M) at IPC 0.51 against 0.79,
  on the same demand DRAM (1,766 against 1,708 KiB). On sift1m it pulls 64 KiB
  against 1,089 at IPC 1.48: there `collection.Probe.prefetch` asks for the
  whole 512-byte row (b3ca8d2, demand fills 12,400 to 3,000 a query), while
  laion's 2 KiB rows get their first line, and about 880 rows a query arrive
  as demand misses.
- **Not a like for like.** The W10 ladder's lead at ef 128 (1.34x) runs `-p 8`,
  where Qdrant holds 5.8 cores against 7.0.
- **Ruled out.** The fan-out of a batch over the workers (ab-1110: serial
  11,160 against fan-out 11,156). Occupancy (equal cores on W4). A wider fp32
  prefetch (ab-1112: -2.1% at 512 bytes, -10.6% at the whole row, with demand
  DRAM down 56%), so the stall is not misses a wider hint buys back.
- **Open.** What bounds laion's IPC at 0.52 against Qdrant's 0.80 at the same
  DRAM per query, and whether h-and-m's W4 is the same stall.

**76. sift1m's W14-2bit carries no ratio.**

- **Now.** sift1m 1201: recall@10 0.9735 against 0.8741, so the report refuses
  the row as unequal recall.
- **Known.** Qdrant's TurboQuant 2-bit recall fell from 0.944 to 0.874 on
  e58b886f3, bisected to qdrant#11625 (decisions.md). A fix is open as draft
  qdrant#11882 (W14-2bit 0.980 on the branch, perf profile).
- **Open.** On the branch: index build time, and the AVX-512 VNNI and NEON
  kernels. The row reads again once a fix lands and the pin moves.

### P2. What the licensed numbers are made of, and what the run costs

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
- **Open.** h-and-m's 0.93x at equal recall, and whether to offer a recall
  trade at all. Splitting one query's scan across idle workers would cut the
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
    writer sends 1,900. During the append search reads within 8 to 17% of
    `--no-drain` (412 and 445 against 381 q/s); 22 s after it the tail is gone
    and search runs 900 to 1,800 q/s, where `--no-drain` stays at 134.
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
  ratio published on the row).
- **Known.** W11's fifth of the corpus arrives at 3,300 points/s, faster than
  the drainer links (item 8), so the tail crosses `rebuild_ratio` and a
  rebuild takes over. Since 2026-09-25 builds run at nice 10, as Qdrant's
  HNSW builds do (decisions.md): at normal priority the build's eight threads
  cost the search workers 1,568 s of run-queue wait over the row (0925). At
  nice 10 the wait fell to 867 s (0927) but the build never published within
  the row (`rebuild start points=1089100 pending=99100` and no `published`,
  in every pass), so every query scanned the whole pending tail.
- **Open.** Search during a rebuild that does not publish within the row.
  Anything that lets the drainer keep up (item 8) removes the rebuild from
  the row.

**62. strawmANN's first pass of a dbpedia night runs 5 to 9% faster.**

- **Known.** The same work at fewer cycles. On 1110 pass 1 read W10-ef32
  10,617 against 10,029 and 10,087 (cycles per query 1.26M against 1.38M,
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

- **Per-value links for indexed keyword fields (Qdrant's payload blocks).**
  Answers h-and-m's W16 (1201: 0.18x to 0.38x). Its filters match a median
  1,712 of 105,100 points (p25 200, p90 15,659) and do not follow the query:
  in 47% of the tests matching 1,250 to 10,000 points, none of the 100 nearest
  pass. Qdrant scans under its threshold (1,250 points at d=2048) and
  otherwise walks a graph with extra links per keyword value
  (`hnsw/build/payload_blocks.rs` at b4ebd966f), so it stays inside the
  matching set. strawmANN scans up to about 1,500 to 5,000 matches and
  two-hops the rest (27 to 35% of the tests) through rejected points: about
  20M cycles each at ef 32 against the model's 1.6M, most of auto's 8.4M a
  query.
- **W16's unfiltered half.** Recall@10 0.9655 against Qdrant's 0.9728 on
  laion at ef 32, untouched by the filtered walk and now most of laion's W16
  gap (1130: 0.73x to 0.96x).

### Waiting on a decision

- **Occupancy at 1% selectivity (findings 7).** Splitting one query's scan
  across idle workers is an occupancy choice, not a cheaper scan.
- **One start state for every pass (findings 62).** Reclaiming before each
  pass would level the passes. It is an operator decision: it changes the
  stamp.

### Next nights

Nothing scheduled.

### Before any night

- After any reboot, `sudo bench/setup.py apply` (governor, boost), then
  `bench/setup.py check` right before setting the timer.
- Mask `apt-daily-upgrade.timer` for the night (unmask after), or add the
  permanent `Delegate=` drop-in.
- Close the other Claude and Codex sessions, Firefox and Slack.
