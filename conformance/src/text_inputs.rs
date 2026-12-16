/// The tokenizer options decisions.md puts in scope: the `word` tokenizer, with
/// lowercasing, English stopwords and the English Snowball stemmer, each on or
/// off. Qdrant's defaults are lowercase on and the other two off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextParams {
    pub lowercase: bool,
    pub english_stopwords: bool,
    pub english_stemmer: bool,
}

impl Default for TextParams {
    fn default() -> Self {
        Self {
            lowercase: true,
            english_stopwords: false,
            english_stemmer: false,
        }
    }
}

/// The `parity` keyword point `point` carries: `keyword_0` on even rows and
/// `keyword_1` on odd, the values bfb's keyword filter draws at cardinality 2.
/// The text collections the differ loads and the benchmark's `bfb/` layouts
/// (`datasets.py`'s `write_bfb_text`) hold the same rule.
pub fn parity_of(point: usize) -> &'static str {
    if point.is_multiple_of(2) {
        "keyword_0"
    } else {
        "keyword_1"
    }
}
