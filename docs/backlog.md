# Backlog

Two sections. **Findings** is what is still unmeasured or unexplained, in
priority order, and nothing else: an item that closes is deleted, and its
number is not reused, since commits and code cite items by number ("findings
62"). **Next** is what is ready to run, waiting on a decision, or being built,
and points at the findings it answers. Why a choice was made goes to
[`decisions.md`](decisions.md); everything else lives in the commit that did
it and in the test that holds it.

## Findings

Ranked by what a wrong or missing number costs.

### P1. What costs a number on the headline page

The current pages are all on Qdrant `dev` e58b886f3 in release mode: the 1130
pairs for BM25 x4 (T2), dbpedia-openai-1m and laion-small-clip and the 1201
pairs for sift1m and h-and-m (T4). What they publish wrongly, or still refuse
and could not:

**74. strawmANN lost the SQ8 lead on dbpedia.** On 1110 W6 reads parity
(0.94x; 1008: 1.13x) and W6-ef256 and ef512 0.88x and 0.86x, matched-recall SQ8
0.80x to 0.90x from recall 0.967 up. Qdrant's W6 ran 13 to 19% faster on the
new pin with a third fewer instructions per query (plausibly qdrant#10975's
VNNI kernels). strawmANN still runs fewer instructions (0.96M against 1.79M)
at equal cycles, but pulls 2.3x the demand DRAM per query (2,444 against
1,056 KiB) at IPC 0.53 against 0.99, on 7.1 cores busy against 7.9. Stage 2's
rescore rows were one suspect: prefetching them whole (ab-1112, now the
default) bought +1.7 to +2.1% and -16 to -18% demand DRAM, and `--workers 8`
was not taken (decisions.md, "The 1112 A/B chain's flags"). Open: SQ8's
per-query DRAM against Qdrant's, the 6 to 14% left.

**75. laion's per-query cost.** laion 1109 W4 reads 1.03x where sift1m reads
1.94x, so W5 reads 0.86x: Qdrant gains 18% from batching (W4 10,933 to W5
12,939) and strawmANN nothing (11,247 to 11,095). The fan-out of a batch over
the workers is not the cause (ab-1110: serial 11,160 against fan-out 11,156).
Occupancy is not it: on W4 both engines hold about 7 cores (0.97x), so
1.03x is the work ratio (1.06x). strawmANN runs 40% fewer instructions per
query (0.66M against 1.10M) at IPC 0.51 against 0.79, on the same demand
DRAM (1,766 against 1,708 KiB). On sift1m it pulls 64 KiB against 1,089 at
IPC 1.48: there `collection.Probe.prefetch` asks for the whole 512-byte row
(b3ca8d2, demand fills 12,400 to 3,000 a query), while laion's 2 KiB rows
get their first line, and about 880 rows a query arrive as demand misses.
The W10 ladder's 1.36x at ef 128 runs `-p 8`, where Qdrant holds 5.3 cores,
so it is not W4's like for like. A wider fp32 prefetch was refuted
(ab-1112: -2.1% at 512 bytes, -10.6% at the whole row, with demand DRAM down
56%), so laion's stall is not misses a wider hint buys back. Open: what bounds
laion's IPC at 0.52 against Qdrant's 0.80 at the same DRAM per query.

**76. sift1m's W14-2bit carries no ratio.** Qdrant's TurboQuant 2-bit
recall@10 fell from 0.944 to 0.874 on e58b886f3, bisected to qdrant#11625
(decisions.md), so the report refuses the row as unequal recall. A fix is
open as draft qdrant#11882 (W14-2bit 0.980 on the branch, perf profile);
still unmeasured there: index build time, and the AVX-512 VNNI and NEON
kernels. The row reads again once a fix lands and the pin moves.

### P2. What the licensed numbers are made of, and what the run costs

**7. At 1% selectivity strawmANN offers only the exact answer.** On 0925,
with trusted postings (202841c) and the ACORN-1 walk (15bddf7), `W12-sel10`
reads 811 q/s and leads at matched recall up to 0.988 (1.44x to 1.78x; not
established above 0.994), and `W12-sel1` reads 1,873. What is left is sel1's
sweep: strawmANN scans the ~1,900 matches at every `ef`, flat at recall
1.0000, because below `1/m0` the walk strands (0.888 recall at twice the
cost, in-process), while Qdrant's walk trades recall for speed and at `ef` 64
serves 2,383 q/s at 0.9963. That point reads 0.79x and is a trade strawmANN
has no setting for; at equal recall it leads (1.61x at 0.9999). The query is
latency-bound at the client's two in flight, 0.96 ms on one core reading 11.7
MB of scattered rows at about 12 GB/s. Since 2026-10-06 the W12 rows run W4's
client (64 in flight), so the next pairs read sel1 under load, where the
exact scan's cost per query decides it rather than its latency. Two ways to offer the trade were looked
at on 2026-09-25 and not taken: an SQ8 pre-score needs codes `bench12` does not
have (it is unquantized), and a first stage whose SQ8 bounds were only fixed
at this width on the 0927 pair (T4 `|Δscore|` p50 9.7e-4, from 4.9e-1);
splitting one query's scan across the idle workers would cut the latency but
is an occupancy choice, not a cheaper scan, and is the user's call. Software
prefetch in `searchSelected` was measured on 2026-09-24 and lost (0.75x to
0.80x).

**8. The exhaustive pending tail costs 15x at d=1536.** During a 5% append
strawmANN's search fell from 3,570 to 244 qps on 0927, every query scanning
49,500 pending vectors (304 MB at this width), and below `rebuild_ratio` the
tail never left: nothing indexes it until a rebuild the ratio does not call.
Since 2026-09-29 a background drainer links the tail into the live graph
(`collection.drainTail`, `decisions.md`). Measured on dbpedia-1m in-process
(random queries, W11-steady's 49,500 points at 1,900 points/s): it links
about 1,020 points/s against the search, so during the append it is behind
and search reads within 8 to 17% of `--no-drain` (412 and 445 against 381
q/s); 22 s after the append the tail is gone and search runs 900 to 1,800
q/s, where `--no-drain` stays at 134 for as long as the tail stands. On the dbpedia
0930 pair W11-steady read 580 q/s over the append (Qdrant 504), and about 850
over the 17 to 21 s the search outlived it; the first night cannot say how
much of that is the drainer, since W11 changed definition with it and there
is no `--no-drain` arm. At d=128 and d=512 the drainer kept up with the writer
while a search ran (`drain linked=58000 ... pending=0` on sift1m).

The drainer started only from a search or an info call, so once W11's search
ended the rest of its tail waited for the read-back's rebuild (`rebuild start
points=1250000 pending=179100` on sift1m); since 2026-09-30 an upsert to a
`.ready` collection starts it too. At the sift1m and laion rates W11 then
never crosses `rebuild_ratio`, so it measures the incremental path there and
the rebuild only where the writer outruns the drainer
(`workloads.W11_STEADY_RATIO`). What is open is the in-append half at d=1536:
at 2 ms of core per insertion, keeping up with 1,900 points/s is about four of
the eight cores.

2026-11-11: in-process at d=1536 a drained point cost 1,564 us, 1,065 of
them in its ef_construct search and 477 in re-pruning full neighbour lists.
`--prune-memo` cut the re-prune to 149 us with the same graph but read flat
through the server (ab-1112: W11-steady 518 to 524, W11 154 to 153) and was
reverted; the search is the lever left.

**11. strawmANN's index build ran at the search workers' priority during
`W11`.** On 0925 strawmANN's `W11` served 102 q/s against Qdrant's 216, with
1,568 s of run-queue wait over the row: the append's extending builds ran
eight threads at normal priority on the search workers' eight CPUs. Since
2026-09-25 builds run at nice 10, as Qdrant's HNSW builds do (`decisions.md`).
On 0927 the run-queue wait fell to 867 s, and the search got slower: 50 q/s
against Qdrant's 99, at 313M cycles per query. The deprioritised build never
published within the row (`rebuild start points=1089100 pending=99100` and no
`published`, in every pass), so every query scanned the whole pending tail
(item 8). Nice 10 bought the search workers their CPUs back and spent them on
the exhaustive tail. The drainer (item 8) does not reach this row: W11's fifth of the
corpus arrives at 3,300 points/s, faster than it links, so the tail crosses
`rebuild_ratio` and the rebuild takes over as before.

**62. strawmANN's first pass of a dbpedia night runs 5 to 9% faster.** The
same work at fewer cycles: on 1110 pass 1 read W10-ef32 10,617 against 10,029
and 10,087 (cycles per query 1.26M against 1.38M, instructions flat at 467k),
W10-ef128 +7%, W4 +2.5% and W11-steady 600 against 574 and 566 (the item 3
spread, closed into this one: the drainer and the tail start every pass in the
same state, and the engine's total instructions over the row are equal, so
pass 1's lower instructions per query are the drainer's fixed cost spread
over more queries). 1008 reads the same. 0929 and 0930 read the mirror image,
pass 3 slow, and their per-pass directories are gone. Huge pages are not it:
`anon_huge_bytes` and `file_pmd_bytes` are 0 on every row of every pass.

What sets pass 1 apart is memory. It is the night's first pass, the only one
that starts after strawmANN's arena wipe of 0.64 GB rather than a Qdrant pass
and a 7.6 GB one, and it runs under pressure: about 10 GB less file RSS at W10
(19.0 against 29.4 GB), 1.2 GB less anonymous, W1 with 30,576 major faults
against 0, and a recall sweep that paged 2.77M faults against 0.75M and
0.84M. The pass whose pages were reclaimed and read back runs faster than the
ones whose pages stayed resident since the engine wrote them; h-and-m 1109's
slow pass 3 is its most resident (4.3 against 3.6 and 3.4 GB file RSS).
Qdrant's W10 is flat at 31.2 GB file RSS every pass. Since 2026-11-11 each row
records the host's `MemAvailable` and used swap and the engine's `VmSwap`
(`procstat.memory_state`).

Confirmed on purpose by ab-1112's reclaim-dbpedia (one upload, three rounds
each): W10-ef128 3,636 resident against 3,851 after the engine's cgroup was
reclaimed and read back (+5.9%), W10-ef32 10,150 against 10,821 (+6.6%), at
equal instructions per query. Open: why re-read pages run faster than the
ones the engine wrote, and whether every pass should start from the same
state (an operator decision; it changes the stamp).

## Next

### Before the next night

- After any reboot, `sudo bench/setup.py apply` (governor, boost), then
  `bench/setup.py check` right before setting the timer.
- Mask `apt-daily-upgrade.timer` for the night (unmask after), or add the
  permanent `Delegate=` drop-in.
- Close the other Claude and Codex sessions, Firefox and Slack.

### Next nights

Nothing scheduled.

### Waiting on a decision

- **Occupancy at 1% selectivity (findings 7):** splitting one query's scan
  across idle workers is an occupancy choice, not a cheaper scan.

### To build

- **Per-value links for indexed keyword fields (Qdrant's payload blocks):**
  h-and-m's W16 filters match a median 1,712 of 105,100 points (p25 200,
  p90 15,659) and do not follow the query: in 47% of the tests matching
  1,250 to 10,000 points, none of the 100 nearest pass. Qdrant scans under
  its threshold (1,250 points at d=2048) and otherwise walks a graph with
  extra links per keyword value (`hnsw/build/payload_blocks.rs` at
  b4ebd966f), so it stays inside the matching set. strawmANN scans up to
  about 1,500 to 5,000 matches and two-hops the rest (27 to 35% of the
  tests) through rejected points: about 20M cycles each at ef 32 against
  the model's 1.6M, most of auto's 8.4M a query.
- **W16's unfiltered half:** recall@10 0.9655 against Qdrant's 0.9728 on
  laion at ef 32, untouched by the filtered walk and now most of W16's gap.
