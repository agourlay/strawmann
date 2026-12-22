//! §3 / §6.4, the data model and storage.

const std = @import("std");

pub const ids = @import("ids.zig");
pub const collection = @import("collection.zig");
pub const scroll = @import("scroll.zig");
pub const groups = @import("groups.zig");
pub const order = @import("order.zig");
pub const quantized_search = @import("quantized_search.zig");
pub const persist = @import("persist.zig");
pub const quantized = @import("quantized.zig");
pub const storage = @import("storage.zig");
pub const payload = @import("payload.zig");
pub const formula = @import("formula.zig");
pub const sparse = @import("sparse.zig");
pub const multivector = @import("multivector.zig");

pub const ExternalId = ids.ExternalId;
pub const IdSpace = ids.IdSpace;
pub const Collection = collection.Collection;
pub const Config = collection.Config;
pub const Status = collection.Status;
pub const Changes = @import("changes.zig").Changes;

test {
    std.testing.refAllDecls(@This());
    _ = @import("collection_test.zig");
    _ = @import("index_build_test.zig");
    _ = @import("vector_space_test.zig");
    _ = @import("path_test.zig");
    _ = @import("filter_test.zig");
    _ = @import("text_match.zig");
    _ = @import("value_test.zig");
    _ = @import("field_index_test.zig");
    _ = @import("store_test.zig");
    _ = ids;
    _ = collection;
    _ = @import("vector_space.zig");
    _ = @import("index_build.zig");
    _ = @import("exact_scan.zig");
    _ = @import("exact_gather.zig");
    _ = quantized_search;
    _ = @import("quantized_search_test.zig");
    _ = persist;
    _ = @import("persist_test.zig");
    _ = quantized;
    _ = storage;
    _ = payload;
    _ = formula;
    _ = sparse;
    _ = multivector;
}
