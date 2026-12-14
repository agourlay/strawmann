#!/usr/bin/env python3
"""§4's workload table, W0-W13, as data rather than as shell.

This replaces `run-w0-w13.sh` and `run-workload.sh`, which both encoded §4's
table independently, two definitions of the same matrix, free to drift, and
they had. The table is now a list of `Workload` objects: one definition, read by
the runner, the comparison and anything else that needs it.

Bash was the wrong tool for this. Every real bug in the runner came from
something bash makes awkward:

  * `-n` sizes both the upload and the query loop, so search rows need a
    separate invocation, expressed here as two workloads with a shared
    collection rather than as duplicated command lines;
  * bfb reports `rps` (batch requests) and `qps` (queries), and reading the
    wrong one turned a 2.2x speedup into an apparent 7x regression. The unit is
    a field here, not a grep;
  * per-row load tracking, foreign-process detection and JSON parsing are all
    things `awk` can do and none it does clearly.

`bench/setup.py` is the §7.1 host gate: it reads `/sys` and `/proc` and stamps
its verdict into every result directory.

Every row also records what the engine cost in storage and I/O, via
`procstat`: bytes on disk, peak RSS, and block-layer operations and bytes per
row. `--storage <path>` (or `$STORAGE_DIR`) says where the engine's data lives
when that cannot be discovered; a qdrant container's bind mount is found
automatically.

Usage:
    workloads.py list
    workloads.py run <uri> <label> [W3 W4 ...]
    workloads.py run <uri> <label> --report     also write the HTML report
    workloads.py run <uri> <label> --storage "$STRAWMANN_CACHE/qdrant-storage"
    workloads.py run <uri> <label> --sink       also record rows in the §8 sink
    workloads.py run <uri> <label> --min-duration   re-run rows shorter than 2 s with more queries
    workloads.py run <uri> <label> --n-factor 4     multiply every search row's -n
    workloads.py run <uri> <label> --no-warmup      skip the discarded warm-up pass (§7.1)
    workloads.py backfill <label>               recover latency from a finished run
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# `bench/`, for `setup.py`: the gate's own constants and process lists, so the
# two samplers cannot disagree about what "ours" or "over budget" means.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The modules the code that lived here used, which callers and tests still
# reach as `workloads.<module>`.
import subprocess  # noqa: F401
import time  # noqa: F401

import perfstat  # noqa: F401

import paths  # noqa: F401
import procstat  # noqa: F401
import provenance  # noqa: F401

# Split along its leaf groups, all re-exported here: the row schema, bfb's
# output parsers and the host-load sampler first, then the modules in
# `SPLIT_MODULES`. `fullrun` still runs this file as a script; a module that
# imports `workloads` beside it gets a second copy of this file, and both read
# the one `context.CTX` that `main` binds.
from bfb_output import (  # noqa: F401  re-exported
    PERCENTILES,
    WAIT_INDEX_FLOOR_S,
    background_of,
    latency_of,
    percentiles_us,
    phases_of,
    precision_of,
    time_to_green_floored,
    wall_qps_of,
)
from host_load import (  # noqa: F401  re-exported
    _OUR_SCRIPT_NAMES,
    _OUR_SCRIPTS,
    _OURS,
    FOREIGN_BUDGET_CORES,
    FOREIGN_NAME_PCT,
    CpuSample,
    _is_ours,
    _system_busy_s,
    cpu_sample,
    foreign_between,
    foreign_from_ps,
    foreign_load,
    load_pct,
    load_per_core_pct,
    poll,
    read_load1,
)
from identity import (  # noqa: F401  re-exported
    BUILD_KEYS,
    STAMP_KEYS,
    STAMP_KEYS_SINCE,
    stamp_hash,
)
from row_schema import Gate, LoadMode, Result, Status  # noqa: F401  re-exported
from workload_types import (  # noqa: F401  re-exported
    Direction,
    FeatureSpec,
    OversamplingPolicy,
    Placement,
    RpsSource,
    SegmentPolicy,
    TextSpec,
    Workload,
    flags,
)

#: The modules split out of this one, in the order they import each other.
#: Each name this module re-exports from one of them is read there.
SPLIT_MODULES = (
    "context",
    "w11",
    "bfb_pin",
    "qdrant_config",
    "row_args",
    "tables_features",
    "tables",
    "commands",
    "runner",
    "cli",
)

# A reload reloads the split modules first, in that order, as it reloaded
# their code when it lived here: the environment is read again (`CTX`), and
# each binds again the modules (`paths`, `provenance`) a test may have
# replaced since. A first import does not: it shares the context already read,
# which is also what `fullrun`'s second copy of this file (under `__main__`)
# needs.
if "_IMPORTED" in globals():
    for _name in SPLIT_MODULES:
        importlib.reload(sys.modules[_name])
_IMPORTED = True

from bfb_pin import (  # noqa: E402, F401  re-exported
    BFB_CLIENT,
    BFB_COMMIT,
    BFB_PIN,
    HARNESS_CLIENT,
    check_bfb_pin,
    stale_bfb_binary,
)
from cli import (  # noqa: E402, F401  re-exported
    arm_started,
    backfill,
    build_identity,
    foreign_dataset,
    harness_stamp,
    main,
    write_report,
)
from commands import (  # noqa: E402, F401  re-exported
    GENERATOR_CEILING_QPS,
    SATURATION_ROW,
    _placement_of,
    command_for,
    resolve_rps,
    saturation_qps,
    scale_n,
    warmup_command,
    with_placement,
)
from context import (  # noqa: E402, F401  re-exported
    CTX,
    QDRANT_MIN_FULL_SCAN_KB,
    Context,
    corpus,
    corpus_queries,
    corpus_rows,
    upload_n,
    w12_n,
)
from qdrant_config import (  # noqa: E402, F401  re-exported
    EF_LADDER,
    INDEX_FINISH_POLL_S,
    QDRANT_REST_PORT,
    TEXT_FIELD,
    TEXT_PARITY_KEY,
    W15_COLLECTION,
    W15_LADDER,
    W16_ACORN,
    W16_COLLECTION,
    W16_EF,
    W16_MAX_LIMIT,
    _cmdline_int,
    _qdrant_rest,
    _tests_source,
    collection_flags,
    collection_settings,
    config_collection_header,
    create_flags,
    final_indexing_threshold_kb,
    finish_qdrant_index,
    max_segment_size_kb,
    payload_index_suppressed,
    payload_m_config,
    policy_means,
    required_capacity,
    search_config,
    segments,
    strawmann_start_requirements,
    tests_search_config,
    tests_upload_config,
    text_search_config,
    text_upload_config,
    two_phase_upload,
    upload_indexing_threshold_kb,
    use_dataset,
    use_oversampling_policy,
    use_run_context,
    use_segment_policy,
    w15_indexing_threshold_kb,
    w16_limit,
    w16_n,
    with_index_finish,
)
from row_args import (  # noqa: E402, F401  re-exported
    BFB_DEFAULT_CONNECTIONS,
    BFB_DEFAULT_PARALLEL,
    BFB_DEFAULT_THREADS,
    _flag_int,
    _flag_value,
    batch_size_of,
    client_concurrency,
    collection_of,
    created_collection_of,
    declined_upstream,
    ef_of,
    exact_of,
    load_mode_of,
    n_of,
    quant_of,
    static_notes,
    unimplemented_detail,
)
from runner import (  # noqa: E402, F401  re-exported
    _QPS,
    _RPS,
    _UNIMPL,
    ENGINE_IDLE_CORES,
    ENGINE_IDLE_STABLE,
    ENGINE_IDLE_TIMEOUT_S,
    ENGINE_IDLE_WINDOW_S,
    GATE_TIMEOUT_S,
    MIN_ROW_S,
    RETRY_SETTLE_SAMPLE_S,
    RETRY_SETTLE_TIMEOUT_S,
    RowRequest,
    contaminated_action,
    env_hash_of_gate,
    min_duration_action,
    run_gate_with_retry,
    run_one,
    settle_engine,
    settle_for_retry,
    settle_load_for_retry,
    transient_gate_failure,
    unmeasured_blanked,
)
from tables import (  # noqa: E402, F401  re-exported
    BM25_B,
    BM25_K1,
    ISOLATED_ENCODINGS,
    MATCHED_OVERSAMPLING,
    W15_RECALL_PARITY,
    C,
    TextVariant,
    _matched_oversampling,
    _pool_oversampling,
    bfb_common,
    by_id,
    collections_droppable_after_rows,
    collections_droppable_after_sweeps,
    collections_read_after_rows,
    feature_groups,
    identical_invocations,
    isolated_collections,
    isolated_encoding_rows,
    isolated_groups,
    pool_oversampling,
    quantized_collections,
    rows_writing_dead_collections,
    table,
    tests_table,
    text_table,
    text_variant,
    text_variants,
    upload_collections,
    widest_per_configuration,
)
from tables_features import (  # noqa: E402, F401  re-exported
    BFB_LACKS,
    DELETE_FRACTION,
    DELETES_RATIO_POLICY,
    DISK_RATIO_POLICY,
    FEATURE_PLACEHOLDER_DIM,
    FEATURE_TABLES,
    GROUPS_RATIO_POLICY,
    HYBRID_DENSE_NAME,
    HYBRID_RATIO_POLICY,
    HYBRID_STAGE_LIMIT,
    MULTI_DIM,
    MULTI_DOC,
    MULTI_QUERY,
    MULTI_RATIO_POLICY,
    ORDER_PRICE_MAX,
    ORDER_RATIO_POLICY,
    RANGE_FLOAT_FIELD,
    RANGE_INT_FIELD,
    RANGE_MAX,
    RANGE_RATIO_POLICY,
    RERANK_CANDIDATES,
    RERANK_FORMULA,
    RERANK_RATIO_POLICY,
    SAMPLE_RATIO_POLICY,
    SPARSE_DOC_TERMS,
    SPARSE_NAME,
    SPARSE_QUERY_TERMS,
    SPARSE_VOCAB,
    TENANT_FIELD,
    TENANT_PAYLOAD_M,
    TENANT_RATIO_POLICY,
    TENANTS,
    TEXT_MATCH_RATIO_POLICY,
    TEXT_MATCH_WORDS,
    TEXT_NARROW,
    TEXT_WIDE,
    VACUUM_OPTIMIZERS,
    W17_COLLECTION,
    W18_COLLECTION,
    W18_CONTROL_COLLECTION,
    W19_COLLECTION,
    W20_COLLECTION,
    W21_COLLECTION,
    W22_COLLECTION,
    W23_COLLECTION,
    W24_COLLECTION,
    W25_COLLECTION,
    W26_COLLECTION,
    W27_COLLECTION,
    W28_COLLECTION,
    deletes_n,
    deletes_table,
    disk_table,
    feature_n,
    feature_scroll_config,
    feature_search_config,
    feature_table,
    feature_upload_config,
    groups_table,
    hybrid_table,
    multivector_table,
    order_table,
    range_table,
    rerank_table,
    sample_table,
    sparse_query_source,
    sparse_table,
    sparse_vectors_config,
    tenants_table,
    text_match_table,
)
from w11 import (  # noqa: E402, F401  re-exported
    W11_BATCH,
    W11_MIN_OVERLAP,
    W11_STEADY_RATIO,
    run_search_until,
    search_completions,
    w11_append_rate,
    w11_n,
    w11_steady_n,
    w11_stop_at,
    w11_throttle,
    write_window_qps,
)

# `CREATE` is `collection_flags()` frozen at import, and again by each `use_*`
# that moves it.
CTX.CREATE = create_flags()


def __getattr__(name: str):
    """The names that moved to `CTX`, still answered as `workloads.NAME`."""
    if name in Context.NAMES:
        return getattr(CTX, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _bound_in_split(name: str) -> str | None:
    """The split module that binds `name`, if one does (modules and dunders
    aside: every module binds those)."""
    if name.startswith("__"):
        return None
    return next((m for m in SPLIT_MODULES if name in vars(sys.modules[m])
                 and not isinstance(vars(sys.modules[m])[name], types.ModuleType)), None)


class _Module(types.ModuleType):
    """Refuses a `setattr` of a name `CTX` holds or a split module binds: it
    would rebind a global here that the code reading it does not look at, and
    a test patch that did so would pass while the code under test kept the
    real value."""

    def __setattr__(self, name: str, value) -> None:
        if name in Context.NAMES:
            raise AttributeError(f"workloads.{name} is read from context.CTX: set CTX.{name} "
                                 "(in a test, harness_fixtures.workloads_patch)")
        if (where := _bound_in_split(name)) is not None:
            raise AttributeError(f"workloads.{name} is re-exported from {where}, where it is "
                                 "read: patch every module that binds it "
                                 "(in a test, harness_fixtures.workloads_patch)")
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Module

if __name__ == "__main__":
    sys.exit(main(sys.argv))
