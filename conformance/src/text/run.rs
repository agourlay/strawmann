//! The text commands (decisions.md, 2026-10-07): the BM25 oracle's truth,
//! one engine against it, both engines against it and each other, and the
//! fixtures strawmANN's tokenizer and stemmer are checked against.

use crate::common::{write_file, write_json};
use crate::{differ, engine, relevance, text};
use std::path::{Path, PathBuf};
/// One line of the text conformance row.
use text::TierOutcome as TextTier;

/// The corpus, the queries and the BM25 settings every text command takes.
///
/// `--limit` stays with each command: its default is 100 for `bm25-truth` and
/// 10 for the two that query an engine.
#[derive(clap::Args)]
pub struct TextArgs {
    #[arg(long)]
    pub corpus: PathBuf,
    #[arg(long)]
    pub queries: PathBuf,
    /// Lowercase tokens: the text index's `lowercase`, on by default in Qdrant.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub lowercase: bool,
    /// Drop English stopwords: the index's `stopwords: english`.
    #[arg(long)]
    pub english_stopwords: bool,
    /// Stem with the English Snowball stemmer: the index's `stemmer: english`.
    #[arg(long)]
    pub english_stemmer: bool,
    #[arg(long, default_value_t = text::DEFAULT_K1)]
    pub k1: f64,
    #[arg(long, default_value_t = text::DEFAULT_B)]
    pub b: f64,
}

impl TextArgs {
    pub fn params(&self) -> text::TextParams {
        text::TextParams {
            lowercase: self.lowercase,
            english_stopwords: self.english_stopwords,
            english_stemmer: self.english_stemmer,
        }
    }

    pub fn settings(&self, limit: usize) -> text::Bm25Settings {
        text::Bm25Settings {
            params: self.params(),
            k1: self.k1,
            b: self.b,
            limit,
        }
    }
}

/// `bm25-truth`'s arguments.
#[derive(clap::Args)]
pub struct Bm25TruthRun {
    #[command(flatten)]
    pub text: TextArgs,
    #[arg(long, default_value_t = 100)]
    pub limit: usize,
    #[arg(long)]
    pub out: PathBuf,
}

/// `text-relevance`'s arguments.
#[derive(clap::Args)]
pub struct TextRelevanceRun {
    #[arg(long, default_value = "http://localhost:6334")]
    pub engine: String,
    #[arg(long, default_value = "engine")]
    pub label: String,
    #[arg(long, default_value = "text_relevance")]
    pub collection: String,
    /// The payload field the corpus is stored under and the text index is on.
    #[arg(long, default_value = "body")]
    pub field: String,
    #[command(flatten)]
    pub text: TextArgs,
    /// `bm25-truth`'s output for the same corpus, queries and settings.
    /// Absent, the truth is computed here, from the index this command builds
    /// anyway to score what the engine returns.
    #[arg(long, conflicts_with = "parity")]
    pub truth: Option<PathBuf>,
    /// Query with the filter `parity == <value>` (`keyword_0` keeps the even
    /// rows, `keyword_1` the odd), against a truth over those rows alone.
    #[arg(long, value_parser = ["keyword_0", "keyword_1"])]
    pub parity: Option<String>,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// Relative score difference within which a point outside the truth
    /// still counts as a hit: a tie at the cut, in `f32`.
    #[arg(long, default_value_t = 1e-5)]
    pub tie_epsilon: f64,
    /// Query the collection as it is, without recreating it.
    #[arg(long)]
    pub skip_upload: bool,
    /// `qrels.tsv` in row space: report nDCG@10 and MRR@10 beside recall.
    #[arg(long)]
    pub qrels: Option<PathBuf>,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

/// `text-differ`'s arguments.
#[derive(clap::Args)]
pub struct TextDifferRun {
    #[arg(long, default_value = "http://localhost:6344")]
    pub strawmann: String,
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant: String,
    #[arg(long, default_value = "text_differ")]
    pub collection: String,
    #[arg(long, default_value = "body")]
    pub field: String,
    #[command(flatten)]
    pub text: TextArgs,
    /// `bm25-truth`'s output; absent, computed here from the oracle's index.
    #[arg(long)]
    pub truth: Option<PathBuf>,
    #[arg(long)]
    pub qrels: Option<PathBuf>,
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// T1: the largest relative difference from the oracle a score may show.
    /// `f32` summation over a few terms sits near 1e-7.
    #[arg(long, default_value_t = 1e-5)]
    pub value_epsilon: f64,
    /// T2: scores this close (relative) are a tie, free to come back in
    /// either order.
    #[arg(long, default_value_t = 1e-5)]
    pub tie_epsilon: f64,
    /// Queries the metamorphic properties run over, from the start.
    #[arg(long, default_value_t = 100)]
    pub metamorphic_queries: usize,
    #[arg(long)]
    pub skip_upload: bool,
    /// The corpus's name, which the row the sink records is bound to.
    #[arg(long, default_value = "unknown")]
    pub dataset: String,
    #[arg(long)]
    pub json: Option<PathBuf>,
}

/// `stem-vocabulary`'s arguments.
#[derive(clap::Args)]
pub struct StemVocabularyRun {
    /// A `corpus.jsonl`, tokenized as the text index does before stemming
    /// (word split, lowercase). Repeatable.
    #[arg(long)]
    pub corpus: Vec<PathBuf>,
    /// A file of one word per line, taken as written. Repeatable.
    #[arg(long)]
    pub words: Vec<PathBuf>,
    #[arg(long)]
    pub out: PathBuf,
}

/// `token-sample`'s arguments.
#[derive(clap::Args)]
pub struct TokenSampleRun {
    /// `corpus.jsonl` files whose values are sampled. Repeatable.
    #[arg(long)]
    pub corpus: Vec<PathBuf>,
    /// A file of one text per line, every line kept. Repeatable.
    #[arg(long)]
    pub texts: Vec<PathBuf>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub lowercase: bool,
    #[arg(long)]
    pub english_stopwords: bool,
    #[arg(long)]
    pub english_stemmer: bool,
    /// Keep only values holding a non-ASCII character, where the Unicode
    /// tables decide.
    #[arg(long)]
    pub non_ascii_only: bool,
    /// Cut each value to at most this many characters (at a character
    /// boundary), to keep a committed fixture small.
    #[arg(long)]
    pub max_chars: Option<usize>,
    /// Stop after this many values.
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long)]
    pub out: PathBuf,
}

/// `unicode-tables`' arguments.
#[derive(clap::Args)]
pub struct UnicodeTablesRun {
    #[arg(long)]
    pub out: PathBuf,
}

/// BM25's parameter ranges. Every command that takes `--k1` and `--b` asks:
/// the truth command alone used to, so the two engine-facing ones sent values
/// it would have refused.
fn check_bm25_params(k1: f64, b: f64) -> anyhow::Result<()> {
    anyhow::ensure!(k1.is_finite() && k1 >= 0.0, "--k1 must be >= 0, got {k1}");
    anyhow::ensure!(
        (0.0..=1.0).contains(&b),
        "--b must be within [0, 1], got {b}"
    );
    Ok(())
}

/// The parity filter of a text collection: `parity == value`
/// (`engine::TEXT_PARITY_KEY`).
fn parity_filter(value: &str) -> qdrant_client::qdrant::Filter {
    qdrant_client::qdrant::Filter::must([qdrant_client::qdrant::Condition::matches(
        engine::TEXT_PARITY_KEY,
        value.to_string(),
    )])
}

/// What every engine-facing text command reads and builds before it connects.
struct TextInputs {
    docs: Vec<Vec<String>>,
    corpus_checksum: u64,
    queries: Vec<String>,
    query_checksum: u64,
    index: text::Bm25Index,
    truth: text::Bm25Truth,
}

/// The corpus, the queries, the oracle's index over them, and the truth:
/// `truth_path` when given (refused when it was computed for anything else),
/// else from the index over the points `allowed` keeps.
fn load_text_inputs(
    t: &TextArgs,
    truth_path: Option<&Path>,
    limit: usize,
    allowed: Option<&(dyn Fn(usize) -> bool + Sync)>,
) -> anyhow::Result<TextInputs> {
    check_bm25_params(t.k1, t.b)?;
    let params = t.params();
    let (docs, corpus_checksum) = text::read_corpus(&t.corpus)?;
    let (queries, query_checksum) = text::read_queries(&t.queries)?;
    let index = text::Bm25Index::build(params, &docs);
    let truth = match truth_path {
        Some(path) => load_bm25_truth(
            path,
            params,
            t.k1,
            t.b,
            limit,
            corpus_checksum,
            query_checksum,
        )?,
        None => text::Bm25Truth::from_index(
            &index,
            t.settings(limit),
            corpus_checksum,
            &queries,
            query_checksum,
            allowed,
        ),
    };
    Ok(TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    })
}

/// Recreate `collection` as a text collection on `eng`, load `docs` into it
/// and wait for green.
async fn load_text_collection(
    eng: &engine::Engine,
    collection: &str,
    field: &str,
    params: text::TextParams,
    docs: &[Vec<String>],
    timeout_secs: u64,
) -> anyhow::Result<()> {
    eprintln!(
        "[{}] loading {} documents into {}",
        eng.label,
        docs.len(),
        collection
    );
    eng.recreate_text_collection(collection, field, params, docs.len() as u64)
        .await?;
    eng.upsert_text(collection, field, docs).await?;
    eng.wait_green(collection, timeout_secs).await
}

pub fn run_bm25_truth(a: Bm25TruthRun) -> anyhow::Result<()> {
    let t = &a.text;
    check_bm25_params(t.k1, t.b)?;
    let settings = t.settings(a.limit);
    let (docs, corpus_checksum) = text::read_corpus(&t.corpus)?;
    let (queries, query_checksum) = text::read_queries(&t.queries)?;
    let truth =
        text::Bm25Truth::compute(settings, &docs, corpus_checksum, &queries, query_checksum);
    write_file(&a.out, serde_json::to_string(&truth)?)?;
    eprintln!(
        "wrote {}: {} queries over {} documents (avgdl {}), k1 {} b {}",
        a.out.display(),
        queries.len(),
        truth.documents,
        truth
            .avgdl
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        t.k1,
        t.b
    );
    Ok(())
}

/// Maximal runs of consecutive code points satisfying `keep`.
fn code_point_ranges(keep: impl Fn(char) -> bool) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for cp in 0u32..=0x10FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        if !keep(c) {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 + 1 == cp => last.1 = cp,
            _ => out.push((cp, cp)),
        }
    }
    out
}

pub fn run_unicode_tables(a: &UnicodeTablesRun) -> anyhow::Result<()> {
    use std::fmt::Write as _;
    // `str::to_lowercase` maps U+03A3 to final sigma by its context, through
    // `Case_Ignorable` and `Cased`, which std does not expose. Its behaviour
    // does: before a final `Σ`, a skipped character leaves the decision to
    // what precedes it, and a cased one decides it. "AcΣ" ends in ς when `c`
    // is skipped or cased, "cΣ" only when `c` is cased and not skipped.
    let sigma_final = |s: String| s.to_lowercase().ends_with('\u{3C2}');
    let skip = |c: char| sigma_final(format!("A{c}\u{3A3}")) && !sigma_final(format!("{c}\u{3A3}"));
    let cased = |c: char| sigma_final(format!("A{c}\u{3A3}")) && sigma_final(format!("{c}\u{3A3}"));
    let (major, minor, update) = char::UNICODE_VERSION;
    let mut z = String::new();
    writeln!(
        z,
        "//! Unicode tables for the `word` tokenizer, generated by `conformance unicode-tables`\n\
         //! from the Rust standard library (Unicode {major}.{minor}.{update}): what Qdrant's\n\
         //! `char::is_alphanumeric` and `str::to_lowercase` do when built by the same rustc.\n\
         //! Do not edit: regenerate.\n\n\
         pub const unicode_version = [3]u8{{ {major}, {minor}, {update} }};\n"
    )?;
    let mut ranges = |name: &str, doc: &str, rs: Vec<(u32, u32)>| -> anyhow::Result<()> {
        writeln!(z, "/// {doc}\npub const {name} = [_][2]u21{{")?;
        for (lo, hi) in rs {
            writeln!(z, "    .{{ 0x{lo:X}, 0x{hi:X} }},")?;
        }
        writeln!(z, "}};\n")?;
        Ok(())
    };
    ranges(
        "alphanumeric",
        "`char::is_alphanumeric`, as inclusive ranges.",
        code_point_ranges(char::is_alphanumeric),
    )?;
    ranges(
        "sigma_skip",
        "Characters final sigma's context skips (Case_Ignorable).",
        code_point_ranges(skip),
    )?;
    ranges(
        "sigma_cased",
        "Cased characters that are not skipped: they decide final sigma.",
        code_point_ranges(cased),
    )?;
    writeln!(
        z,
        "/// `char::to_lowercase` for every character it changes: up to three code points.\n\
         pub const Lower = struct {{ cp: u21, len: u2, to: [3]u21 }};\n\
         pub const lowercase = [_]Lower{{"
    )?;
    for cp in 0u32..=0x10FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let to: Vec<char> = c.to_lowercase().collect();
        if to.len() == 1 && to[0] == c {
            continue;
        }
        anyhow::ensure!(
            to.len() <= 3,
            "U+{cp:04X} lowercases to {} code points",
            to.len()
        );
        let mut pad = [0u32; 3];
        for (i, t) in to.iter().enumerate() {
            pad[i] = *t as u32;
        }
        writeln!(
            z,
            "    .{{ .cp = 0x{cp:X}, .len = {}, .to = .{{ 0x{:X}, 0x{:X}, 0x{:X} }} }},",
            to.len(),
            pad[0],
            pad[1],
            pad[2]
        )?;
    }
    writeln!(z, "}};")?;
    std::fs::write(&a.out, z)?;
    eprintln!(
        "wrote {} (Unicode {major}.{minor}.{update})",
        a.out.display()
    );
    Ok(())
}

pub fn run_token_sample(a: TokenSampleRun) -> anyhow::Result<()> {
    let tokenizer = text::Tokenizer::new(text::TextParams {
        lowercase: a.lowercase,
        english_stopwords: a.english_stopwords,
        english_stemmer: a.english_stemmer,
    });
    let mut texts: Vec<String> = Vec::new();
    for path in &a.texts {
        let list = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        texts.extend(list.lines().map(str::to_string));
    }
    for path in &a.corpus {
        let (docs, _) = text::read_corpus(path)?;
        texts.extend(docs.into_iter().flatten());
    }
    let mut out = String::new();
    let mut n = 0usize;
    for value in texts {
        if a.limit.is_some_and(|l| n >= l) {
            break;
        }
        if a.non_ascii_only && value.is_ascii() {
            continue;
        }
        let value: String = match a.max_chars {
            Some(m) => value.chars().take(m).collect(),
            None => value,
        };
        let line = serde_json::json!({ "text": value, "tokens": tokenizer.tokens(&value) });
        out.push_str(&line.to_string());
        out.push('\n');
        n += 1;
    }
    write_file(&a.out, out)?;
    eprintln!("wrote {}: {n} values", a.out.display());
    Ok(())
}

pub fn run_stem_vocabulary(a: StemVocabularyRun) -> anyhow::Result<()> {
    let tokenizer = text::Tokenizer::new(text::TextParams::default());
    let mut words = std::collections::BTreeSet::new();
    for path in &a.corpus {
        let (docs, _) = text::read_corpus(path)?;
        for value in docs.iter().flatten() {
            words.extend(tokenizer.tokens(value));
        }
    }
    for path in &a.words {
        let list = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        words.extend(list.lines().map(str::to_string));
    }
    let stemmer = rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::English);
    let mut out = String::new();
    for word in &words {
        anyhow::ensure!(
            !word.contains(['\t', '\n']),
            "a word holds a tab or a newline: {word:?}"
        );
        out.push_str(word);
        out.push('\t');
        out.push_str(&stemmer.stem(word));
        out.push('\n');
    }
    write_file(&a.out, out)?;
    eprintln!("wrote {}: {} words", a.out.display(), words.len());
    Ok(())
}

/// A `bm25-truth` file, refused when it was computed for anything other than
/// this run's corpus, queries, tokenizer, `k1`/`b` and at least its depth
/// (§4.3: a truth speaks for what it was computed from and nothing else).
#[allow(clippy::too_many_arguments)]
fn load_bm25_truth(
    path: &std::path::Path,
    params: text::TextParams,
    k1: f64,
    b: f64,
    limit: usize,
    corpus_checksum: u64,
    query_checksum: u64,
) -> anyhow::Result<text::Bm25Truth> {
    let truth: text::Bm25Truth = serde_json::from_slice(
        &std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?,
    )
    .map_err(|e| anyhow::anyhow!("{} is not a bm25-truth file: {e}", path.display()))?;
    let mismatch = [
        (truth.revision != text::ORACLE_REVISION, "oracle revision"),
        (
            truth.corpus_checksum != format!("{corpus_checksum:x}"),
            "corpus",
        ),
        (
            truth.query_checksum != format!("{query_checksum:x}"),
            "queries",
        ),
        (
            (
                truth.lowercase,
                truth.english_stopwords,
                truth.english_stemmer,
            ) != (
                params.lowercase,
                params.english_stopwords,
                params.english_stemmer,
            ),
            "tokenizer",
        ),
        (truth.k1 != k1 || truth.b != b, "k1/b"),
        (truth.limit < limit, "depth"),
    ];
    if let Some((_, what)) = mismatch.iter().find(|m| m.0) {
        anyhow::bail!(
            "{}: computed for another {what} than this run's (§4.3)",
            path.display()
        );
    }
    Ok(truth)
}

/// T1 and T2 of one engine's rankings over `queries` against `want`.
fn text_tiers(
    index: &text::Bm25Index,
    queries: &[String],
    want: &[Vec<(u32, f64)>],
    got: &[relevance::Returned],
    k1: f64,
    b: f64,
    a: &TextDifferRun,
) -> (f64, usize, usize) {
    let mut max_rel = 0.0f64;
    let mut rank_mismatches = 0;
    let mut non_matching = 0;
    for (q, query) in queries.iter().enumerate() {
        let w = &want[q][..want[q].len().min(a.limit)];
        let c = index.check_ranking(query, w, &got[q], k1, b, a.tie_epsilon);
        max_rel = max_rel.max(c.max_rel_delta);
        rank_mismatches += usize::from(c.rank_mismatch);
        non_matching += usize::from(c.non_matching);
    }
    (max_rel, rank_mismatches, non_matching)
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_text_differ(a: TextDifferRun) -> anyhow::Result<()> {
    let TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    } = load_text_inputs(&a.text, a.truth.as_deref(), a.limit, None)?;
    let params = a.text.params();
    let engines = [
        engine::Engine::connect("strawmann", &a.strawmann)?,
        engine::Engine::connect("qdrant", &a.qdrant)?,
    ];
    if !a.skip_upload {
        for eng in &engines {
            load_text_collection(eng, &a.collection, &a.field, params, &docs, 900).await?;
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let (k1, b) = (a.text.k1 as f32, a.text.b as f32);
    let mut tiers: Vec<TextTier> = Vec::new();

    // T0: the two refusals a text query has, answered with the same status.
    let probe = queries.first().map_or("alpha", String::as_str);
    let mut statuses = Vec::new();
    for eng in &engines {
        statuses.push((
            eng.text_query_status(&a.collection, None, probe).await,
            eng.text_query_status(&a.collection, Some("no_such_field"), probe)
                .await,
        ));
    }
    tiers.push(TextTier {
        skipped: false,
        tier: "T0 refusal statuses",
        engine: "both".into(),
        pass: statuses[0] == statuses[1] && statuses[0].0 != 0 && statuses[0].1 != 0,
        detail: format!(
            "no `using`: strawmann {} qdrant {}; field without a text index: strawmann {} qdrant {}",
            statuses[0].0, statuses[1].0, statuses[0].1, statuses[1].1
        ),
    });

    // T1 and T2 over the whole query set.
    let mut results = Vec::new();
    let mut strawmann_max_rel = 0.0f64;
    for eng in &engines {
        let got = eng
            .query_text(&a.collection, &a.field, &queries, a.limit as u64, k1, b)
            .await?;
        let (max_rel, rank, nm) =
            text_tiers(&index, &queries, &truth.hits, &got, a.text.k1, a.text.b, &a);
        if eng.label == "strawmann" {
            strawmann_max_rel = max_rel;
        }
        tiers.push(TextTier {
            skipped: false,
            tier: "T1 score value",
            engine: eng.label.clone(),
            pass: max_rel <= a.value_epsilon && nm == 0,
            detail: format!(
                "max relative |Δscore| {max_rel:.3e} (ε {:.0e}); {nm} points hold no query term",
                a.value_epsilon
            ),
        });
        tiers.push(TextTier {
            skipped: false,
            tier: "T2 tie-aware rank",
            engine: eng.label.clone(),
            pass: rank == 0,
            detail: format!(
                "{rank} of {} queries outside the truth's score sequence",
                queries.len()
            ),
        });
        results.push(got);
    }
    let same_order = results[0]
        .iter()
        .zip(&results[1])
        .filter(|(x, y)| x.ids == y.ids)
        .count();

    // Metamorphic, over the first queries: each against the oracle under the
    // same change.
    let mq: Vec<String> = queries
        .iter()
        .take(a.metamorphic_queries)
        .cloned()
        .collect();
    let doubled: Vec<String> = mq.iter().map(|q| format!("{q} {q}")).collect();
    let even = parity_filter("keyword_0");
    let even_only = |p: usize| p.is_multiple_of(2);
    let oracle =
        |k: f64, bb: f64, allowed: Option<&dyn Fn(usize) -> bool>| -> Vec<Vec<(u32, f64)>> {
            mq.iter()
                .map(|q| index.search(q, k, bb, a.limit, allowed))
                .collect()
        };
    let unfiltered = oracle(a.text.k1, a.text.b, None);
    let filtered = oracle(a.text.k1, a.text.b, Some(&even_only));
    let b0 = oracle(2.0, 0.0, None);
    let k0 = oracle(0.0, a.text.b, None);
    for eng in &engines {
        let lim = a.limit as u64;
        let runs = [
            (
                "M duplicate query terms",
                eng.query_text(&a.collection, &a.field, &doubled, lim, k1, b)
                    .await?,
                &unfiltered,
                a.text.k1,
                a.text.b,
            ),
            (
                "M filter narrows, statistics stay",
                eng.query_text_filtered(&a.collection, &a.field, &mq, lim, k1, b, Some(&even))
                    .await?,
                &filtered,
                a.text.k1,
                a.text.b,
            ),
            (
                "M b = 0 ignores length",
                eng.query_text(&a.collection, &a.field, &mq, lim, 2.0, 0.0)
                    .await?,
                &b0,
                2.0,
                0.0,
            ),
            (
                "M k1 = 0 is idf alone",
                eng.query_text(&a.collection, &a.field, &mq, lim, 0.0, b)
                    .await?,
                &k0,
                0.0,
                a.text.b,
            ),
        ];
        for (name, got, want, kk, bb) in runs {
            let (max_rel, rank, nm) = text_tiers(&index, &mq, want, &got, kk, bb, &a);
            tiers.push(TextTier {
                skipped: false,
                tier: name,
                engine: eng.label.clone(),
                pass: max_rel <= a.value_epsilon && rank == 0 && nm == 0,
                detail: format!(
                    "{rank} of {} queries off, max relative |Δscore| {max_rel:.3e}",
                    mq.len()
                ),
            });
        }
    }
    // Delete then compare, last: it changes both collections. Every tenth
    // point goes; the oracle is rebuilt without them, rows unchanged.
    // strawmANN keeps exact statistics and is held to it; Qdrant's immutable
    // index keeps a deleted point's df until a rebuild (decisions.md), so its
    // line is reported and gates nothing.
    let gone: Vec<u64> = (0..docs.len() as u64).step_by(10).collect();
    let mut kept_docs = docs.clone();
    for &g in &gone {
        kept_docs[g as usize].clear();
    }
    let after = text::Bm25Index::build(params, &kept_docs);
    let after_truth: Vec<Vec<(u32, f64)>> = mq
        .iter()
        .map(|q| after.search(q, a.text.k1, a.text.b, a.limit, None))
        .collect();
    for eng in &engines {
        eng.delete_points(&a.collection, &gone).await?;
        let got = eng
            .query_text(&a.collection, &a.field, &mq, a.limit as u64, k1, b)
            .await?;
        let (max_rel, rank, nm) =
            text_tiers(&after, &mq, &after_truth, &got, a.text.k1, a.text.b, &a);
        let pass = max_rel <= a.value_epsilon && rank == 0 && nm == 0;
        let reported = eng.label == "qdrant";
        tiers.push(TextTier {
            skipped: reported,
            tier: "M delete then compare",
            engine: eng.label.clone(),
            pass: pass && !reported,
            detail: format!(
                "{} of {} points deleted; {rank} of {} queries off, max relative |Δscore| {max_rel:.3e}{}",
                gone.len(),
                docs.len(),
                mq.len(),
                match (reported, pass) {
                    (true, true) => "; agreed, reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                    (true, false) => "; reported only: Qdrant's immutable segments keep a deleted point's df until a rebuild",
                    _ => "",
                }
            ),
        });
    }

    // Semantic relevance, reported, not gated: two tied points may differ in
    // judgement, so a legitimate tie swap can move nDCG.
    let mut semantic = Vec::new();
    if let Some(path) = &a.qrels {
        let (qrels, _) = text::read_qrels(path)?;
        for (eng, got) in engines.iter().zip(&results) {
            let s = relevance::evaluate_semantic(&qrels, got, queries.len());
            semantic.push(serde_json::json!({ "engine": eng.label, "ndcg_at_10": s.ndcg_at_10, "mrr_at_10": s.mrr_at_10 }));
        }
    }

    let licenses = tiers.iter().all(|t| t.pass || t.skipped);
    for t in &tiers {
        println!(
            "{} {:<36} {:<9} {}",
            if t.skipped {
                "NOTE"
            } else if t.pass {
                "PASS"
            } else {
                "FAIL"
            },
            t.tier,
            t.engine,
            t.detail
        );
    }
    println!(
        "engines agree on the exact order of {same_order}/{} queries (ties may differ)",
        queries.len()
    );
    for s in &semantic {
        println!("semantic: {s}");
    }
    println!(
        "§7.4: {} a strawmann-vs-Qdrant comparison of the text query",
        if licenses {
            "LICENSES"
        } else {
            "does NOT license"
        }
    );
    if let Some(path) = &a.json {
        // The build identity, as the vector differ reads it (`fullrun.py`
        // sets all three).
        let differ::BuildIdentity {
            qdrant_version,
            strawmann_commit,
            isa_build,
        } = differ::BuildIdentity::from_env();
        let conf = text::TextConformanceRow {
            dataset: &a.dataset,
            params,
            k1: a.text.k1,
            b: a.text.b,
            limit: a.limit,
            value_epsilon: a.value_epsilon,
            tie_epsilon: a.tie_epsilon,
            qdrant_version: &qdrant_version,
            strawmann_commit: &strawmann_commit,
            isa_build: &isa_build,
            corpus_checksum,
            query_checksum,
            tiers: &tiers,
        };
        let t1 = tiers
            .iter()
            .find(|t| t.tier == "T1 score value" && t.engine == "strawmann");
        let row = serde_json::json!({
            // The fields `results.py` records, as the vector differ writes
            // them: the sink licenses a text row from its strawmANN T1.
            "hash": format!("{:016x}", conf.hash()),
            "dataset": a.dataset,
            "metric": "BM25",
            "dim": 0,
            "qdrant_version": qdrant_version,
            "strawmann_commit": strawmann_commit,
            "isa_build": isa_build,
            "tier_reached": conf.tier_reached(),
            "licenses_perf": conf.licenses_perf(),
            "base_checksum": format!("{corpus_checksum:016x}"),
            "detail": t1.map(|t| t.detail.clone()).unwrap_or_default(),
            "max_delta": strawmann_max_rel,
            // T1's tolerance, in the vector row's fields, so the report states
            // the delta against it; `text-t1` tells it which sentence to use.
            "epsilon": a.value_epsilon,
            "epsilon_relative": true,
            "epsilon_source": "text-t1",
            "oracle_revision": text::ORACLE_REVISION,
            "corpus_checksum": format!("{corpus_checksum:016x}"),
            "query_checksum": format!("{query_checksum:016x}"),
            "lowercase": params.lowercase,
            "english_stopwords": params.english_stopwords,
            "english_stemmer": params.english_stemmer,
            "k1": a.text.k1, "b": a.text.b, "limit": a.limit,
            "value_epsilon": a.value_epsilon, "tie_epsilon": a.tie_epsilon,
            "tiers": tiers,
            "same_order": same_order, "queries": queries.len(),
            "semantic": semantic,
            "licenses_comparative": licenses,
        });
        write_json(path, &row)?;
    }
    anyhow::ensure!(licenses, "text conformance failed");
    Ok(())
}

#[tokio::main(flavor = "multi_thread")]
pub async fn run_text_relevance(a: TextRelevanceRun) -> anyhow::Result<()> {
    let parity = a.parity.clone();
    let allowed = move |p: usize| parity.as_deref() == Some(text::parity_of(p));
    let allowed: Option<&(dyn Fn(usize) -> bool + Sync)> = a.parity.as_ref().map(|_| &allowed as _);
    let TextInputs {
        docs,
        corpus_checksum,
        queries,
        query_checksum,
        index,
        truth,
    } = load_text_inputs(&a.text, a.truth.as_deref(), a.limit, allowed)?;
    let filter = a.parity.as_deref().map(parity_filter);
    let eng = engine::Engine::connect_quiet(&a.label, &a.engine)?;
    if !a.skip_upload {
        load_text_collection(&eng, &a.collection, &a.field, a.text.params(), &docs, 600).await?;
    }
    #[allow(clippy::cast_possible_truncation)]
    let returned = eng
        .query_text_filtered(
            &a.collection,
            &a.field,
            &queries,
            a.limit as u64,
            a.text.k1 as f32,
            a.text.b as f32,
            filter.as_ref(),
        )
        .await?;
    let mut agreement =
        text::agreement(&index, &truth, &queries, &returned, a.limit, a.tie_epsilon);
    if let Some(path) = &a.qrels {
        let (qrels, _) = text::read_qrels(path)?;
        anyhow::ensure!(
            qrels.iter().all(|q| q.query < queries.len()),
            "{}: judges a query past the {} in {}",
            path.display(),
            queries.len(),
            a.text.queries.display()
        );
        let oracle: Vec<relevance::Returned> = truth
            .hits
            .iter()
            .map(|h| relevance::Returned {
                ids: h.iter().map(|x| x.0).collect(),
                scores: h.iter().map(|x| x.1).collect(),
            })
            .collect();
        agreement.semantic = Some(relevance::evaluate_semantic(
            &qrels,
            &returned,
            queries.len(),
        ));
        agreement.oracle_semantic =
            Some(relevance::evaluate_semantic(&qrels, &oracle, queries.len()));
    }
    println!(
        "[{}] text recall@{} {:.4} | exact order {}/{} | short lists {} | non-matching {} | \
         |Δscore| max {:.3e} p99 {:.3e} (rel max {:.3e} p99 {:.3e}) over {} points",
        a.label,
        a.limit,
        agreement.recall,
        agreement.exact_order,
        agreement.queries,
        agreement.short_lists,
        agreement.non_matching,
        agreement.max_abs_delta,
        agreement.p99_abs_delta,
        agreement.max_rel_delta,
        agreement.p99_rel_delta,
        agreement.scored_points
    );
    if let (Some(s), Some(o)) = (&agreement.semantic, &agreement.oracle_semantic) {
        println!(
            "[{}] nDCG@10 {:.4} MRR@10 {:.4} over {} judged queries (oracle BM25: nDCG@10 {:.4} MRR@10 {:.4})",
            a.label, s.ndcg_at_10, s.mrr_at_10, s.queries, o.ndcg_at_10, o.mrr_at_10
        );
    }
    if let Some(path) = &a.json {
        // What was searched beside how it agreed, so a reader joins a row
        // only to the variant it ran.
        let mut row = serde_json::to_value(&agreement)?;
        row["collection"] = a.collection.clone().into();
        row["k1"] = a.text.k1.into();
        row["b"] = a.text.b.into();
        row["parity"] = a.parity.clone().into();
        row["corpus_checksum"] = format!("{corpus_checksum:016x}").into();
        row["query_checksum"] = format!("{query_checksum:016x}").into();
        write_json(path, &row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_params_are_range_checked() {
        assert!(check_bm25_params(1.2, 0.75).is_ok());
        assert!(check_bm25_params(0.0, 0.0).is_ok());
        assert!(check_bm25_params(-0.1, 0.75).is_err());
        assert!(check_bm25_params(f64::NAN, 0.75).is_err());
        assert!(check_bm25_params(1.2, 1.5).is_err());
    }
}
