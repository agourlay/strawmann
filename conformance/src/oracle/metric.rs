//! §8.3's metrics and Qdrant's cosine preprocessing, as the oracle scores them.

/// §8.3's metrics, in the oracle's own terms.
///
/// The oracle computes the **returned score** — what a client sees — not the
/// internal similarity. That is deliberate: the differ compares what came off
/// the wire, and translating Qdrant's returned score back into an internal
/// similarity to compare it would introduce a transformation that could itself
/// be wrong.
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::ValueEnum,
)]
pub enum Metric {
    Dot,
    Cosine,
    #[value(alias = "l2", alias = "euclidean")]
    Euclid,
    #[value(alias = "l1")]
    Manhattan,
}

impl Metric {
    /// Inverse of `as_str`, for reading the dataset descriptor.
    ///
    /// Returns `None` rather than defaulting: a metric this does not recognise
    /// means the descriptor names a distance the oracle cannot compute, and
    /// silently picking one would produce a ground truth for the wrong metric.
    ///
    /// The command line's table, so the descriptor and `--metric` cannot
    /// drift apart (`euclidean` was once legal in one and refused in the
    /// other).
    pub fn parse(s: &str) -> Option<Self> {
        <Metric as clap::ValueEnum>::from_str(s, false).ok()
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Dot => "dot",
            Metric::Cosine => "cosine",
            Metric::Euclid => "euclid",
            Metric::Manhattan => "manhattan",
        }
    }

    /// True when a *lower* returned score is a better match.
    ///
    /// §8.3: Euclid and Manhattan return distances, so their returned scores
    /// are order-reversed relative to the internal similarity the engines rank
    /// on. Getting this backwards inverts every result list.
    pub fn lower_is_better(self) -> bool {
        matches!(self, Metric::Euclid | Metric::Manhattan)
    }

    /// Does ingest normalise the stored vector? §8.3's preprocess column.
    pub fn normalises_at_ingest(self) -> bool {
        self == Metric::Cosine
    }
}

/// Reproduce Qdrant's cosine preprocessing exactly, in the oracle.
///
/// §8.3, trap 3: "Qdrant computes `length = Σx²` and, if
/// `length < f32::EPSILON || |length − 1.0| ≤ 1e-6`, **returns the vector
/// untouched**. Note it tests the *squared* length against 1.0 before taking
/// the square root."
///
/// The oracle must reproduce this **in f32**, not in f64, even though every
/// other computation here is f64. The short-circuit is a discontinuous
/// decision driven by an f32 accumulation; computing the length in f64 would
/// put a different population of vectors on each side of the boundary, and the
/// oracle would then disagree with both engines about which vectors were
/// normalised at all.
///
/// And in **Qdrant's order**, which is not the scalar loop. On every host in
/// the comparison (AVX+FMA, §7.1) and at every dimension ≥ 32, Qdrant
/// takes `cosine_preprocess_avx`, as strawmANN's `src/dist/norm.zig` does bit
/// for bit. Until 2026-09-28 this function used the scalar order. At d=2048 a
/// strict left-to-right f32 sum scales every stored vector by up to ~2e-6, so
/// the oracle scored a vector against itself at 1.0000019 and swapped two
/// h-and-m neighbours 1.7e-7 apart at rank 10, where both engines agreed with
/// each other and with an exact cosine: T1 failed on the oracle's error.
///
/// The scaling follows the path too: from d=32 the pinned Qdrant (dev
/// 534611115, after PR #8650) multiplies by `1.0 / length.sqrt()`; the SSE
/// and scalar paths still divide. `src/dist/norm.zig`'s `scaleFor` is the
/// engine's copy of this choice.
pub fn cosine_preprocess(v: &[f32]) -> Vec<f32> {
    let length = squared_length(v);
    if length < f32::EPSILON || (length - 1.0).abs() <= 1.0e-6 {
        return v.to_vec();
    }
    // Qdrant #12099 recomputes an overflowing length in f64. The
    // components are rounded back to the stored f32 representation.
    if length.is_infinite() {
        let norm = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        #[allow(clippy::cast_possible_truncation)]
        return v.iter().map(|&x| (f64::from(x) / norm) as f32).collect();
    }
    if v.len() >= 32 {
        let inv_length = 1.0 / length.sqrt();
        v.iter().map(|x| x * inv_length).collect()
    } else {
        let length = length.sqrt();
        v.iter().map(|x| x / length).collect()
    }
}

/// `Σ xᵢ²` in the order Qdrant 1.19's `CosineMetric::preprocess` computes it on
/// an AVX+FMA x86-64 host: `cosine_preprocess_avx` from d=32
/// (`MIN_DIM_SIZE_AVX`), `cosine_preprocess_sse` from d=16 (`MIN_DIM_SIZE_SIMD`),
/// the scalar loop below that. The same choice as `norm.pathFor`.
pub fn squared_length(v: &[f32]) -> f32 {
    if v.len() >= 32 {
        squared_length_avx(v)
    } else if v.len() >= 16 {
        squared_length_sse(v)
    } else {
        squared_length_scalar(v)
    }
}

/// `simple.rs::cosine_preprocess`: one f32 accumulator, left to right.
pub fn squared_length_scalar(v: &[f32]) -> f32 {
    let mut length: f32 = 0.0;
    for &x in v {
        length += x * x;
    }
    length
}

/// `simple_avx.rs::cosine_preprocess_avx`: four 8-lane `vfmadd231ps`
/// accumulators over blocks of 32, reduced by `four_way_hsum` (`(a+b)+(c+d)`
/// lane-wise, then `hsum256_ps_avx`: `((x0+x4)+(x1+x5))+((x2+x6)+(x3+x7))`),
/// then the `dim % 32` tail added left to right. `f32::mul_add` rounds once,
/// as the hardware fused step does.
pub fn squared_length_avx(v: &[f32]) -> f32 {
    let n = v.len();
    let m = n - n % 32;
    let mut acc = [[0f32; 8]; 4];
    let mut i = 0;
    while i < m {
        for (k, lanes) in acc.iter_mut().enumerate() {
            for (l, a) in lanes.iter_mut().enumerate() {
                let x = v[i + k * 8 + l];
                *a = x.mul_add(x, *a);
            }
        }
        i += 32;
    }
    let mut total = [0f32; 8];
    for l in 0..8 {
        total[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    let lr: [f32; 4] = std::array::from_fn(|l| total[l + 4] + total[l]);
    let mut length = (lr[0] + lr[1]) + (lr[2] + lr[3]);
    for &x in &v[m..] {
        length += x * x;
    }
    length
}

/// `simple_sse.rs::cosine_preprocess_sse`: four 4-lane `mulps` + `addps`
/// accumulators over blocks of 16 (two roundings a step, no FMA), each reduced
/// by `hsum128_ps_sse` (`movehl` then `shuffle 0x55`, so `(x0+x2)+(x1+x3)`,
/// as `norm.zig`'s `hsum128`) and the four partials added left to
/// right, then the `dim % 16` tail.
pub fn squared_length_sse(v: &[f32]) -> f32 {
    let n = v.len();
    let m = n - n % 16;
    let mut acc = [[0f32; 4]; 4];
    let mut i = 0;
    while i < m {
        for (k, lanes) in acc.iter_mut().enumerate() {
            for (l, a) in lanes.iter_mut().enumerate() {
                let x = v[i + k * 4 + l];
                *a += x * x;
            }
        }
        i += 16;
    }
    let h = |x: [f32; 4]| (x[0] + x[2]) + (x[1] + x[3]);
    let mut length = h(acc[0]) + h(acc[1]) + h(acc[2]) + h(acc[3]);
    for &x in &v[m..] {
        length += x * x;
    }
    length
}

/// Apply a metric's ingest preprocessing.
pub fn preprocess(metric: Metric, v: &[f32]) -> Vec<f32> {
    if metric.normalises_at_ingest() {
        cosine_preprocess(v)
    } else {
        v.to_vec()
    }
}

/// The exact returned score between a query and a stored vector, in f64.
///
/// Both inputs must already have been through `preprocess`.
pub fn score(metric: Metric, q: &[f32], v: &[f32]) -> f64 {
    debug_assert_eq!(q.len(), v.len());
    match metric {
        // §8.3: Dot and Cosine return the similarity unchanged.
        Metric::Dot | Metric::Cosine => {
            let mut acc = 0.0f64;
            for i in 0..q.len() {
                acc += f64::from(q[i]) * f64::from(v[i]);
            }
            acc
        }
        // §8.3: Euclid ranks on −Σ(a−b)² and returns √(Σ(a−b)²). Computed
        // directly, never via |a|²+|b|²−2ab — see §8.3 trap 2.
        Metric::Euclid => {
            let mut acc = 0.0f64;
            for i in 0..q.len() {
                let d = f64::from(q[i]) - f64::from(v[i]);
                acc += d * d;
            }
            acc.sqrt()
        }
        // §8.3: Manhattan returns Σ|a−b|.
        Metric::Manhattan => {
            let mut acc = 0.0f64;
            for i in 0..q.len() {
                acc += (f64::from(q[i]) - f64::from(v[i])).abs();
            }
            acc
        }
    }
}
