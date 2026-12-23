//! §3: "**Payload**: opaque, append-only blob per point, phase 2." And M7's
//! keyword index, which is what turns W12 from a row this engine declines into
//! a filtered-search row.
//!
//! ## What is stored
//!
//! The map entries of `PointStruct.payload` (`map<string, Value>`, field 3),
//! **as they arrived on the wire**, framed one after another as
//! `[varint len][entry bytes]`. An entry is a protobuf map entry, a nested
//! message with `key = 1` (string) and `value = 2` (`qdrant.Value`), and the
//! response messages carry the same map under a different field number
//! (`ScoredPoint.payload = 2`, `RetrievedPoint.payload = 2`), so `with_payload`
//! is a re-tag and a copy, never a decode and re-encode. Opaque, as §3 says:
//! nothing here knows what a `Value` *means* beyond the two kinds a filter can
//! ask about.
//!
//! ## Where it lives
//!
//! An append-only chunk arena. Chunks are allocated as they fill and never
//! moved, so a reader holding a slice into one is safe for as long as the
//! store exists; a point's slot is a single `u64` (chunk-relative offset and
//! length packed), published with release ordering *after* the bytes are
//! written, so a reader that can see the slot can see the blob. Overwriting a
//! point's payload appends a new blob and repoints the slot; the old bytes are
//! garbage until the store is freed, which is §3's "no compaction" applied to
//! payloads. The write side runs under `Collection.write_lock`; the read side
//! takes no lock (§6.3).
//!
//! ## The index
//!
//! Per indexed field, a posting list per value: `keyword` maps string to
//! offsets, `integer` maps `i64` to offsets. Postings are **hints, never
//! truth**: an overwrite leaves the old value's posting in place rather than
//! searching it out (a linear scan of a posting list on every overwrite is the
//! cost W11 would pay for an index it does not use), so every offset a posting
//! yields is re-checked against the point's actual blob before it is admitted,
//! unless no write has yet made any posting stale (`Store.exact_postings`).
//! The index can only over-approximate, never miss, and an unindexed filter is
//! answered by evaluating the blob directly, so the answer does not depend on
//! whether `CreateFieldIndex` was ever called, only its cost does. That is
//! Qdrant's contract too, and decisions.md records what the unindexed cost is:
//! a scan of every point per query.
//!
//! Only the postings take a lock (a `RwLock`, read for the length of one
//! `select` and written for one insert), because the maps behind them are
//! rehashed as they grow, and a reader on a map mid-rehash is a use-after-free.

const value_mod = @import("value.zig");
const path_mod = @import("path.zig");
const filter_mod = @import("filter.zig");
const field_index_mod = @import("field_index.zig");
const store_mod = @import("store.zig");
const select_mod = @import("payload_select.zig");

pub const value_double = value_mod.value_double;
pub const value_integer = value_mod.value_integer;
pub const value_string = value_mod.value_string;
pub const value_struct = value_mod.value_struct;
pub const value_list = value_mod.value_list;
pub const Match = filter_mod.Match;
pub const TextKind = filter_mod.TextKind;
pub const TextMatch = filter_mod.TextMatch;
pub const max_text_query_tokens = filter_mod.max_text_query_tokens;
pub const max_text_query_bytes = filter_mod.max_text_query_bytes;
pub const Range = value_mod.Range;
pub const ValuesCount = filter_mod.ValuesCount;
pub const Instant = value_mod.Instant;
pub const DatetimeRange = value_mod.DatetimeRange;
pub const instantFromTimestamp = value_mod.instantFromTimestamp;
pub const parseDatetime = value_mod.parseDatetime;
pub const PathStep = path_mod.PathStep;
pub const max_path_steps = path_mod.max_path_steps;
pub const PathError = path_mod.PathError;
pub const parsePath = path_mod.parsePath;
pub const Condition = filter_mod.Condition;
pub const max_conditions = filter_mod.max_conditions;
pub const Filter = filter_mod.Filter;
pub const FlatFilter = filter_mod.FlatFilter;
pub const KeyElem = value_mod.KeyElem;
pub const KeyKinds = filter_mod.KeyKinds;
pub const forEachKeyElem = filter_mod.forEachKeyElem;
pub const allEmptyAt = filter_mod.allEmptyAt;
pub const OrderKind = field_index_mod.OrderKind;
pub const OrderValue = value_mod.OrderValue;
pub const orderedCmp = value_mod.orderedCmp;
pub const OrderKey = field_index_mod.OrderKey;
pub const forEachOrderValue = field_index_mod.forEachOrderValue;
pub const MicrosEntry = field_index_mod.MicrosEntry;
pub const order_settle_min = field_index_mod.order_settle_min;
pub const OrderEntries = field_index_mod.OrderEntries;
pub const valueNumber = value_mod.valueNumber;
pub const BlobIterator = value_mod.BlobIterator;
pub const WireEntries = value_mod.WireEntries;
pub const splitEntry = value_mod.splitEntry;
pub const frameInto = value_mod.frameInto;
pub const Kind = field_index_mod.Kind;
pub const IntegerMode = value_mod.IntegerMode;
pub const ScalarKind = field_index_mod.ScalarKind;
pub const FloatEntry = field_index_mod.FloatEntry;
pub const max_blob = value_mod.max_blob;
pub const Store = store_mod.Store;
pub const select = select_mod.select;
pub const postingLen = select_mod.postingLen;
pub const forEachPayloadBlock = @import("payload_blocks.zig").forEachPayloadBlock;
pub const blockKey = @import("payload_blocks.zig").blockKey;
pub const BitsCtx = select_mod.BitsCtx;
pub const testBit = select_mod.testBit;
pub const EvalCtx = select_mod.EvalCtx;
/// For the tests of the step bound outside core (`proto/messages_test.zig`).
pub const wildcardPath = @import("payload_testing.zig").wildcardPath;

test {
    _ = value_mod;
    _ = path_mod;
    _ = filter_mod;
    _ = field_index_mod;
    _ = store_mod;
    _ = select_mod;
}
