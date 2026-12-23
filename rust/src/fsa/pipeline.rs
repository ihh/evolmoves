//! Port of `ts/fsa/pipeline.ts` `initialAlignmentPipeline` (the `init` warm-start) + the
//! `ts/cli/evolmoves.ts` init helpers (`parseFasta` / `isAligned` / `encodeWithGaps`).
//!
//! Pure (no wasm).  Produces the SAME `HistoryData` the TS CLI `init` writes via
//! `initialAlignmentPipelineAuto` → `historyToStockholm`, byte-for-byte on the common
//! single-char (DNA/protein) path.  The pipeline's ONLY RNG is `select_pairs` (annealing
//! takes none; viterbi-sl/profile-nj are deterministic given the selected pairs).
//!
//! Aligners ported here: `fsa` (pair_posteriors → sequence_annealing) and `viterbi-sl`
//! (Viterbi at t_ML + single-linkage progressive MSA, the DEFAULT).  `profile-nj` is
//! DEFERRED-BY-NAME (see the native `init` handler).
//!
//! Byte-identity notes:
//! - `select_pairs` with `fullThreshold=16` + strategy `auto` ⇒ ≤16 seqs take
//!   `select_pairs_full` (no RNG, fully deterministic).
//! - the single-linkage `links` are stable-sorted by odds DESC (ties keep pair order),
//!   matching TS `Array.sort`.  Columns use STABLE ids (TS relies on Map-reference identity
//!   across splices; Rust indices would shift, so we keep an append-only `col_store` + an
//!   `order` Vec of ids).
//! - the assembled `HistoryData` Vec orders are #12-irrelevant (all consumed into maps by
//!   `History::from_data`; `history_to_stockholm` sorts nodes ascending).

use crate::numerics::detm::DetMath;
use crate::engine::{HistoryData, PairwiseData};
use crate::fsa::amap::{sequence_annealing, AnnealingArgs, PairPosterior};
use crate::fsa::bionj::bionj;
use crate::fsa::distance::distances_from_msa;
use crate::fsa::fitch::fitch_presence;
use crate::fsa::newton::newton_on_log_tau;
use crate::fsa::pair_fb::{build_pair_hmm_params, forward_backward, PairHMMParams};
use crate::fsa::pair_posteriors::pair_posteriors;
use crate::fsa::pair_selection::{select_pairs, FsaRng, Pair, Strategy};
use crate::fsa::viterbi::pair_viterbi;
use crate::numerics::rng::MersenneTwister;
use crate::tree::{parse_branch, Node, Tree};
use rustc_hash::{FxHashMap, FxHashSet};

pub type Real = f64;

/// The (lambda, mu, r) + dense A×A Q + pi the pipeline needs (the TS `FSAModelParams`).
pub struct FsaModelParams {
    pub lambda: Real,
    pub mu: Real,
    pub r: Real,
    pub qsub: Vec<Vec<Real>>,
    pub pi: Vec<Real>,
}

pub enum Aligner {
    Fsa,
    ViterbiSl,
    ProfileNj,
}

/// Pre-supplied tree (the `--newick` path): skip BioNJ.
pub struct PresupTree {
    pub tree: Tree,
    pub branch_length: FxHashMap<u64, Real>,
    /// node id → name (first-appearance / parse order).
    pub node_names: Vec<String>,
}

pub struct PipelineInput<'a> {
    pub sequences: &'a [Vec<u32>],
    pub names: &'a [String],
    pub params: FsaModelParams,
    /// Pre-aligned input (the `isAligned` path): col assignments per leaf + nCols.
    pub presup_msa: Option<(Vec<Vec<u32>>, u32)>,
    pub presup_tree: Option<PresupTree>,
    pub tau_init: Real,
    pub posterior_threshold: Real,
    pub n_newton_iters: usize,
    pub pair_strategy: Strategy,
    pub aligner: Aligner,
    pub gap_factor: Real,
    pub top_k_factor: Option<Real>,
    pub match_prob_threshold: Option<Real>,
    pub seed: u32,
}

/// MT19937 adapter so `select_pairs` can draw (byte-compatible with TS `mersenneTwisterRNG`).
struct MtRng(MersenneTwister);
impl FsaRng for MtRng {
    fn next_f64(&mut self) -> Real {
        self.0.random()
    }
}

const MIN_WARMSTART_BRANCH_LENGTH: Real = 1e-3;

// ============================================================
// init CLI helpers (ts/cli/evolmoves.ts parseFasta / isAligned / encode)
// ============================================================

pub struct ParsedFasta {
    pub names: Vec<String>,
    pub seqs: Vec<String>,
}

/// Port of `parseFasta`: `>name …` headers (name = first whitespace token), sequence lines
/// concatenated; blank lines skipped.
pub fn parse_fasta(s: &str) -> ParsedFasta {
    let mut names: Vec<String> = Vec::new();
    let mut seqs: Vec<String> = Vec::new();
    for raw in s.split('\n') {
        let line = raw.trim_end_matches('\r').trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            let name = rest.trim().split_whitespace().next().unwrap_or("").to_string();
            names.push(name);
            seqs.push(String::new());
        } else if !names.is_empty() {
            let last = seqs.len() - 1;
            seqs[last].push_str(line);
        }
    }
    ParsedFasta { names, seqs }
}

/// Port of `isAligned`: ≥2 rows, all equal length, ≥1 gap.
pub fn is_aligned(seqs: &[String]) -> bool {
    if seqs.len() < 2 {
        return false;
    }
    let l = seqs[0].chars().count();
    seqs.iter().all(|s| s.chars().count() == l) && seqs.iter().any(|s| s.contains('-'))
}

/// Which of the `init` warm-start's TWO decodes to apply — W6.A-5.
///
/// ⛔ **A TAG, not a closure**, per this project's hard rule (`CLAUDE.md`): the reference passes a
/// `decodeChar` CALLBACK to `encodeWithGaps`, which would be a stored-closure-shaped port.  The two
/// behaviours are a closed set, so they are data and the dispatch is a `match`.
///
/// ★ **Why `init` needs two decodes of the same input, which is the non-obvious part.** The FSA
/// pipeline indexes an A×A substitution matrix, so it must never see a residue index ≥ A — a
/// degenerate code has to COLLAPSE to a representative base.  But collapsing is a GUIDE-ONLY
/// convenience: the warm start that gets WRITTEN must still carry the user's `X`/`N`/`B`, or `init`
/// silently changes the data and the ambiguity never reaches the `mcmc` likelihood (reference issue
/// #41).  So the same string is decoded twice — once collapsed for the pipeline, once observed for the
/// writer — and the two runs are positionally parallel because the gap/skip decision is identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitDecode {
    /// A degenerate/wildcard code collapses to the FIRST base of its expansion (what the pipeline sees).
    Collapsed,
    /// The extended-alphabet index is kept verbatim (what the output writer sees).
    Observed,
}

/// Port of `encodeWithGaps`'s `decodeChar` branch — the `init` TOLERANT decode (W6.A-5).
///
/// ⚠ **The gap set is WIDER here than in [`encode_with_gaps`], and that is the reference's behaviour,
/// not an accident.** The untolerant path skips a hardcoded `-`/`.`; `iupac::decode_residue` tests the
/// CENTRAL `DEFAULT_GAP_CHARS` (`-`, `.`, `~`), so a tilde gap is skipped too.
///
/// ⚠ `'*'` is skipped before the decode, matching the reference's `initDecodeObserved`: it is the
/// internal-node PLACEHOLDER this project's own Stockholm writer emits, so an input DERIVED from a warm
/// start must not read it as a residue.
///
/// ⛔ **CORRECTED:** an earlier version of this said the native `init` *"could not re-read its own
/// writer's output"*.  ✔ That is false and an adversarial review caught it — `init` reads **FASTA
/// only** (`parse_fasta`), while the writer emits **Stockholm**, so no round trip exists to be broken.
/// What is true is narrower and still worth the branch: a FASTA extracted from an alignment can carry
/// `*`, and before this it was a hard refusal.
pub fn encode_with_gaps_tolerant(
    s: &str,
    ext: &crate::iupac::ExtendedAlphabet,
    mode: crate::iupac::InputTolerance,
    which: InitDecode,
    token_width: usize,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut residues: Vec<u32> = Vec::new();
    let mut col_map: Vec<u32> = Vec::new();
    // ★★ MULTI-CHAR (CODON) TOKENS — PORTED 2026-12-22.  The reference reads a row through
    //    `tolerantInput(alphabet, strict)`, whose tokenizer is the GENERIC fixed-width one
    //    (`tokenizeFixedWidth`, task #36), so a 61-codon alphabet consumes THREE characters per
    //    column.  This loop used to walk `s.chars()`, which is why codon `init` was refused.
    // ⚠ `token_width == 1` takes the identical path it always did (one scalar per token), so every
    //    single-char caller is byte-identical BY CONSTRUCTION, not by measurement.
    let chars: Vec<char> = s.chars().collect();
    if token_width == 0 {
        return Err("encode_with_gaps_tolerant: token width 0".to_string());
    }
    if chars.len() % token_width != 0 {
        return Err(format!(
            "sequence length {} is not a whole number of {token_width}-character tokens — the model's \
             alphabet is multi-character, so each column consumes {token_width} characters.",
            chars.len()));
    }
    for (k, tok) in chars.chunks(token_width).enumerate() {
        // ⛔ **A NON-BMP CHARACTER IS REFUSED BY NAME, and this is a DECLARED NARROWING rather than an
        //    oversight — it closes a SILENT divergence this very function opened.**
        //
        //    The port is ASCII/BMP-faithful by a pre-existing, repo-wide declaration
        //    (`sequence.rs`: *"the TS reference indexes strings by UTF-16 code units … whereas we
        //    iterate by Unicode scalar values"*).  For an ASTRAL character the two differ in COUNT:
        //    JS sees TWO code units, each an unknown ⇒ TWO wildcards; Rust sees ONE scalar ⇒ ONE.
        //    ✔ MEASURED on a protein FASTA containing U+1F600: reference rows `arnxx` (and siblings
        //    padded to width), native `arnx` — a DIFFERENT alignment, both at exit 0.
        //
        //    ⚠ Before W6.A-5 this input was refused LOUDLY (`Symbol '…' not in alphabet`); making the
        //    decode tolerant turned that into a silent cross-tier divergence, which is strictly worse.
        //    Matching the reference instead would mean porting UTF-16 indexing through the encoder AND
        //    `n_cols` — i.e. re-litigating a declared repo-wide scope decision, for input that is not
        //    biological sequence.  So the narrowing is NAMED here and the failure is loud again.
        if let Some(ch) = tok.iter().copied().find(|c| *c as u32 > 0xFFFF) {
            return Err(format!(
                "Non-BMP character U+{:04X} in input: this port is ASCII/BMP-faithful (see \
                 `sequence.rs`), and the reference would decode it as TWO wildcard residues where \
                 this decodes ONE, giving a different alignment. Refusing rather than diverging \
                 silently. Remove the character, or report it if you have a real use for it.",
                ch as u32
            ));
        }
        // The internal-node placeholder, never a residue.  ⚠ Tested over the WHOLE token
        // (`"***"` for a codon alphabet), which is what the writer emits.
        if tok.iter().all(|c| *c == '*') {
            continue;
        }
        // ⚠ A GAP is an ALL-GAP TOKEN (`"---"`), the central `is_gap_token` rule — `decode_residue`
        //   only recognises a SINGLE gap character, so a multi-char gap must be tested here.  (At
        //   width 1 the two tests coincide exactly.)
        let text: String = tok.iter().collect();
        if tok.iter().all(|c| crate::sequence::is_gap_char(*c, &crate::sequence::DEFAULT_GAP_CHARS)) {
            continue;
        }
        let idx = crate::iupac::decode_residue(&text, ext, mode, false)?;
        if idx < 0 {
            continue; // a gap
        }
        let idx = idx as usize;
        let emit = match which {
            InitDecode::Observed => idx,
            InitDecode::Collapsed if idx < ext.base_size => idx,
            // A degenerate/wildcard code → the first base of its expansion.  The `unwrap_or(0)` mirrors
            // the reference's `bases && bases.length > 0 ? bases[0] : 0`; it is unreachable, because
            // `extended_observed_alphabet` gives every extended index a non-empty expansion.
            InitDecode::Collapsed => ext
                .expansion
                .iter()
                .find(|(e, _)| *e == idx)
                .and_then(|(_, bases)| bases.first().copied())
                .unwrap_or(0),
        };
        residues.push(emit as u32);
        col_map.push(k as u32);
    }
    Ok((residues, col_map))
}

/// Port of `encodeWithGaps` for the common single-char path with the `init` tolerant decode
/// (uppercase/case-insensitive index; gaps `-`/`.` skipped; IUPAC-collapse DEFERRED — base
/// residues only, byte-identical for non-ambiguous DNA/protein input).  Returns
/// (residues, col_map).
///
/// ⚠ **This is the reference's `decodeChar === undefined` branch, and `init` no longer uses it** —
/// see [`encode_with_gaps_tolerant`].
///
/// ⛔ **CORRECTED 2026-11-25:** the first version of this note said it was *"kept because the codon
/// path and other callers still take it"*.  ✔ MEASURED — both halves false: there is NO codon caller
/// (the codon path is `encode_codon_with_gaps`), and there is exactly **ONE** caller in the whole
/// crate, `bin/evolmoves/model.rs`'s tree-less `mcmc` BioNJ warm start.  It is kept because THAT
/// caller must stay STRICT: the reference's counterpart there (`alignedInputToMSA`) takes no tolerance
/// argument at all, so widening this function would have silently widened a path the reference does
/// not widen.  One caller, one reason — stated as such instead of as a plural.
pub fn encode_with_gaps(s: &str, alphabet: &[String]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut residues: Vec<u32> = Vec::new();
    let mut col_map: Vec<u32> = Vec::new();
    for (k, ch) in s.chars().enumerate() {
        if ch == '-' || ch == '.' {
            continue;
        }
        let idx = index_of_residue(alphabet, ch);
        match idx {
            Some(i) => {
                residues.push(i as u32);
                col_map.push(k as u32);
            }
            None => return Err(format!("Symbol '{}' not in alphabet {}", ch, alphabet.join(""))),
        }
    }
    Ok((residues, col_map))
}

/// Case-insensitive single-char alphabet lookup (mirrors TS `indexOfResidue`).
fn index_of_residue(alphabet: &[String], ch: char) -> Option<usize> {
    let cu = ch.to_ascii_uppercase();
    let cl = ch.to_ascii_lowercase();
    alphabet.iter().position(|a| {
        a.len() == 1 && {
            let ac = a.chars().next().unwrap();
            ac == ch || ac == cu || ac == cl
        }
    })
}

// ============================================================
// Pipeline helpers
// ============================================================

/// MSA = per-column node→residue-position map (TS `MSAColumn[]`).
type Msa = Vec<FxHashMap<Node, usize>>;

/// Port of `MSALengths`.
fn msa_lengths(msa: &Msa) -> FxHashMap<Node, usize> {
    let mut lengths: FxHashMap<Node, usize> = FxHashMap::default();
    for col in msa {
        for (&node, &pos) in col {
            let prev = *lengths.get(&node).unwrap_or(&0);
            if pos + 1 > prev {
                lengths.insert(node, pos + 1);
            }
        }
    }
    lengths
}

/// Port of `GetPair`: canonical pairs `[loPos, hiPos]` in column order (== sorted-by-loPos,
/// since a node's residue positions increase monotonically with column index).
fn get_pair(msa: &Msa, lo: Node, hi: Node) -> Vec<[usize; 2]> {
    let mut pairs: Vec<[usize; 2]> = Vec::new();
    for col in msa {
        if let (Some(&a), Some(&b)) = (col.get(&lo), col.get(&hi)) {
            pairs.push([a, b]);
        }
    }
    pairs
}

/// Port of `buildMSAFromColAssignments`.
fn build_msa_from_col_assignments(
    col_assignments: &[Vec<u32>],
    n_cols: usize,
    internal_nodes: &[Node],
    internal_presence: Option<&[Vec<bool>]>,
) -> Msa {
    let mut msa: Msa = (0..n_cols).map(|_| FxHashMap::default()).collect();
    for (si, cols) in col_assignments.iter().enumerate() {
        for (k, &col) in cols.iter().enumerate() {
            msa[col as usize].insert(si as Node, k);
        }
    }
    if let Some(pres) = internal_presence {
        let mut internal_pos = vec![0usize; internal_nodes.len()];
        for col in 0..n_cols {
            for (ni, &node) in internal_nodes.iter().enumerate() {
                if pres[col][node as usize] {
                    msa[col].insert(node, internal_pos[ni]);
                    internal_pos[ni] += 1;
                }
            }
        }
    }
    msa
}

/// Postorder internal nodes rooted at `root` (children before parents), using ascending-sorted
/// adjacency.  The internal ORDER is output-irrelevant here (Fitch presence + MSA assignments
/// are per-node-independent; `history_to_stockholm` sorts rows by node id) — we sort only for
/// determinism.
fn postorder_internal(tree: &Tree, root: Node, leaves: &FxHashSet<Node>, n_nodes: usize) -> Vec<Node> {
    let mut adj: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for &b in tree {
        let (i, j) = parse_branch(b);
        adj[i as usize].push(j);
        adj[j as usize].push(i);
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
    }
    let mut order: Vec<Node> = Vec::new();
    let mut visited = vec![false; n_nodes];
    // iterative DFS (children before parent)
    fn dfs(
        n: Node,
        parent: i64,
        adj: &[Vec<Node>],
        visited: &mut [bool],
        leaves: &FxHashSet<Node>,
        order: &mut Vec<Node>,
    ) {
        if visited[n as usize] {
            return;
        }
        visited[n as usize] = true;
        for &c in &adj[n as usize] {
            if c as i64 != parent {
                dfs(c, n as i64, adj, visited, leaves, order);
            }
        }
        if !leaves.contains(&n) {
            order.push(n);
        }
    }
    dfs(root, -1, &adj, &mut visited, leaves, &mut order);
    order
}

// ============================================================
// viterbi-sl aligner (single-linkage progressive MSA)
// ============================================================

/// One pairwise-alignment column: which residue (if any) of the in-MSA partner / the new seq.
#[derive(Clone, Copy)]
struct PairCol {
    a: Option<usize>, // residue of sequences[link.a] (= X)
    b: Option<usize>, // residue of sequences[link.b] (= Y)
}

struct Link {
    a: usize,
    b: usize,
    odds: Real,
    columns: Vec<PairCol>,
}

/// t_ML for a pair: FB at tau_init → counts → Newton on log τ (reuses the ported kernels).
fn estimate_tml(x: &[u32], y: &[u32], p: &FsaModelParams, tau_init: Real, n_iters: usize) -> Real {
    let params = build_pair_hmm_params(p.lambda, p.mu, p.r, tau_init, &p.qsub, &p.pi);
    let fb = forward_backward(x, y, &params, 2.0, None);
    newton_on_log_tau(p.lambda, p.mu, p.r, tau_init, &p.qsub, &fb.n, &fb.w, n_iters, true).tau
}

/// Reconstruct the ordered PairCol list from the Rust `pair_viterbi` `kinds` (pushed during
/// traceback ⇒ REVERSE order; walk forward after reversing).  M=1→both, I=2→Y(b), D=3→X(a).
fn viterbi_columns(x_len: usize, y_len: usize, params: &PairHMMParams, x: &[u32], y: &[u32]) -> (Vec<PairCol>, Real) {
    let vit = pair_viterbi(x, y, params);
    // `pair_viterbi` already reverses `kinds` to FORWARD column order, so iterate as-is (a second
    // `.rev()` here mirrored every alignment — B's lone gap landed at col 9 instead of ~40).
    let mut cols: Vec<PairCol> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    for &k in vit.kinds.iter() {
        match k {
            1 => {
                cols.push(PairCol { a: Some(i), b: Some(j) });
                i += 1;
                j += 1;
            }
            2 => {
                cols.push(PairCol { a: None, b: Some(j) });
                j += 1;
            }
            3 => {
                cols.push(PairCol { a: Some(i), b: None });
                i += 1;
            }
            _ => {}
        }
    }
    debug_assert_eq!(i, x_len);
    debug_assert_eq!(j, y_len);
    (cols, vit.log_joint)
}

fn viterbi_single_linkage_msa(
    sequences: &[Vec<u32>],
    pairs: &[Pair],
    p: &FsaModelParams,
    tau_init: Real,
    n_iters: usize,
) -> (Vec<Vec<u32>>, usize) {
    let n = sequences.len();
    // Score every candidate link: t_ML, Viterbi alignment, log-odds vs the π·π null.
    let mut links: Vec<Link> = Vec::new();
    for &(a, b) in pairs {
        let (a, b) = (a as usize, b as usize);
        let x = &sequences[a];
        let y = &sequences[b];
        let tau = estimate_tml(x, y, p, tau_init, n_iters);
        let params = build_pair_hmm_params(p.lambda, p.mu, p.r, tau, &p.qsub, &p.pi);
        let (cols, log_joint) = viterbi_columns(x.len(), y.len(), &params, x, y);
        // null_ll via det-math ln (fdlibm == TS Util.log); the odds-sort is tie-sensitive so a
        // bare f64::ln seam here would flip the attach order → a different MSA.
        let null_ll: Real = x.iter().map(|&xi| p.pi[xi as usize].dln()).sum::<Real>()
            + y.iter().map(|&yi| p.pi[yi as usize].dln()).sum::<Real>();
        links.push(Link { a, b, odds: log_joint - null_ll, columns: cols });
    }
    // Stable sort by odds DESC (ties keep pair/insertion order) — matches TS Array.sort.
    links.sort_by(|p, q| q.odds.partial_cmp(&p.odds).unwrap_or(std::cmp::Ordering::Equal));

    // Growing MSA: stable column ids (col_store append-only) + `order` ids in display order.
    let mut col_store: Vec<FxHashMap<Node, usize>> = Vec::new();
    let mut order: Vec<usize> = Vec::new();
    // locate[seq][res] = column id (stable).
    let mut locate: Vec<Vec<Option<usize>>> = sequences.iter().map(|s| vec![None; s.len()]).collect();
    let mut in_msa: FxHashSet<usize> = FxHashSet::default();
    let idx_of = |order: &[usize], id: usize| -> usize { order.iter().position(|&x| x == id).unwrap() };

    let seed_pair = |lk: &Link,
                     col_store: &mut Vec<FxHashMap<Node, usize>>,
                     order: &mut Vec<usize>,
                     locate: &mut Vec<Vec<Option<usize>>>,
                     in_msa: &mut FxHashSet<usize>| {
        for c in &lk.columns {
            let id = col_store.len();
            let mut m: FxHashMap<Node, usize> = FxHashMap::default();
            if let Some(ca) = c.a {
                m.insert(lk.a as Node, ca);
                locate[lk.a][ca] = Some(id);
            }
            if let Some(cb) = c.b {
                m.insert(lk.b as Node, cb);
                locate[lk.b][cb] = Some(id);
            }
            col_store.push(m);
            order.push(id);
        }
        in_msa.insert(lk.a);
        in_msa.insert(lk.b);
    };

    let attach = |lk: &Link,
                  col_store: &mut Vec<FxHashMap<Node, usize>>,
                  order: &mut Vec<usize>,
                  locate: &mut Vec<Vec<Option<usize>>>,
                  in_msa: &mut FxHashSet<usize>| {
        let p_in_msa = in_msa.contains(&lk.a);
        let (pp, zz) = if p_in_msa { (lk.a, lk.b) } else { (lk.b, lk.a) };
        let mut after_idx: i64 = -1;
        for c in &lk.columns {
            // Orient columns so .p is the in-MSA partner, .z the new one.
            let (cp, cz) = if p_in_msa { (c.a, c.b) } else { (c.b, c.a) };
            match (cp, cz) {
                (Some(cp), Some(cz)) => {
                    // match: z joins P's residue column
                    let id = locate[pp][cp].unwrap();
                    col_store[id].insert(zz as Node, cz);
                    locate[zz][cz] = Some(id);
                    after_idx = idx_of(order, id) as i64;
                }
                (Some(cp), None) => {
                    after_idx = idx_of(order, locate[pp][cp].unwrap()) as i64;
                }
                (None, Some(cz)) => {
                    let id = col_store.len();
                    let mut m: FxHashMap<Node, usize> = FxHashMap::default();
                    m.insert(zz as Node, cz);
                    col_store.push(m);
                    locate[zz][cz] = Some(id);
                    order.insert((after_idx + 1) as usize, id);
                    after_idx += 1;
                }
                (None, None) => {}
            }
        }
        in_msa.insert(zz);
    };

    // Prim's single-linkage; seed components by descending odds.
    let mut progressed = true;
    while in_msa.len() < n && progressed {
        progressed = false;
        if in_msa.is_empty() {
            if !links.is_empty() {
                seed_pair(&links[0], &mut col_store, &mut order, &mut locate, &mut in_msa);
                progressed = true;
            } else {
                break;
            }
            continue;
        }
        // best cross-edge (first in sorted order with exactly one endpoint in MSA)
        let best = links
            .iter()
            .find(|lk| in_msa.contains(&lk.a) != in_msa.contains(&lk.b));
        if let Some(lk) = best {
            attach(lk, &mut col_store, &mut order, &mut locate, &mut in_msa);
            progressed = true;
        } else {
            // disconnected: seed a new component with the best edge wholly outside the MSA
            let seed = links.iter().find(|lk| !in_msa.contains(&lk.a) && !in_msa.contains(&lk.b));
            if let Some(lk) = seed {
                seed_pair(lk, &mut col_store, &mut order, &mut locate, &mut in_msa);
                progressed = true;
            }
        }
    }
    // Any sequence with no scored link → append as its own columns.
    for s in 0..n {
        if !in_msa.contains(&s) {
            for res in 0..sequences[s].len() {
                let id = col_store.len();
                let mut m: FxHashMap<Node, usize> = FxHashMap::default();
                m.insert(s as Node, res);
                col_store.push(m);
                locate[s][res] = Some(id);
                order.push(id);
            }
            in_msa.insert(s);
        }
    }

    // Materialise colAssignments: column index = position in `order`.
    let mut col_assignments: Vec<Vec<u32>> = sequences.iter().map(|s| vec![u32::MAX; s.len()]).collect();
    for (c, &id) in order.iter().enumerate() {
        for (&seq, &res) in &col_store[id] {
            col_assignments[seq as usize][res] = c as u32;
        }
    }
    (col_assignments, order.len())
}

// ============================================================
// profile-nj aligner (online NJ over t_ML, profile-Viterbi merges)
// ============================================================

/// Port of `ts/fsa/profile_nj.ts profileNJMSA` — online NJ over the t_ML distance matrix: each round
/// picks the min-Q-criterion pair, profile-Viterbi aligns it, Felsenstein-peels the two column CLVs to
/// the ancestor's PSWM, merges the sub-MSAs, re-estimates distances from the ancestor PSWM to the
/// remaining items.  DETERMINISTIC (draws no rng).  The #12 hazard is `active` iteration order: TS
/// `Set` iterates in insertion order (0..n, then delete bi/bj, add w) — reproduced with an ordered Vec
/// (`retain` drops bi/bj preserving order, then `push(w)`).  `d`/`rsum` are keyed canonically (lo,hi).
fn profile_nj_msa(
    sequences: &[Vec<u32>],
    p: &FsaModelParams,
    tau_init: Real,
    n_iters: usize,
) -> (Vec<Vec<u32>>, usize) {
    use crate::fsa::profile_pair::{pair_fb_profile, pair_viterbi_profile, pull, ProfileCol};
    const MIN_BL: Real = 1e-3;
    let n = sequences.len();
    let a_size = p.pi.len();
    let one_hot = |res: u32| -> ProfileCol {
        let mut c = vec![Real::NEG_INFINITY; a_size];
        c[res as usize] = 0.0;
        c
    };
    let pij = |tau: Real| build_pair_hmm_params(p.lambda, p.mu, p.r, tau, &p.qsub, &p.pi);
    let log_mat = |params: &PairHMMParams| -> Vec<Vec<Real>> {
        (0..a_size)
            .map(|a| (0..a_size).map(|b| { let v = params.p[(a, b)]; if v > 0.0 { v.dln() } else { Real::NEG_INFINITY } }).collect())
            .collect()
    };
    // t_ML between two profiles: FB at tau_init → Newton on log τ (useIndels=true, TS default).
    let t_ml = |x: &[ProfileCol], y: &[ProfileCol]| -> Real {
        let fb = pair_fb_profile(x, y, &pij(tau_init));
        newton_on_log_tau(p.lambda, p.mu, p.r, tau_init, &p.qsub, &fb.n, &fb.w, n_iters, true).tau
    };

    struct Profile {
        clv: Vec<ProfileCol>,
        sub: Vec<FxHashMap<usize, usize>>, // sub[col] = origSeq → residue
    }
    let mut profiles: Vec<Option<Profile>> = (0..n)
        .map(|i| {
            let seq = &sequences[i];
            Some(Profile {
                clv: seq.iter().map(|&r| one_hot(r)).collect(),
                sub: (0..seq.len()).map(|k| { let mut m = FxHashMap::default(); m.insert(i, k); m }).collect(),
            })
        })
        .collect();
    let mut active: Vec<usize> = (0..n).collect();
    let mut d: FxHashMap<(usize, usize), Real> = FxHashMap::default();
    let dk = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
    {
        let act = active.clone();
        for a in 0..act.len() {
            for b in (a + 1)..act.len() {
                let dd = t_ml(
                    &profiles[act[a]].as_ref().unwrap().clv,
                    &profiles[act[b]].as_ref().unwrap().clv,
                );
                d.insert(dk(act[a], act[b]), dd);
            }
        }
    }

    while active.len() > 1 {
        let ids = active.clone();
        let m = ids.len();
        let mut rsum: FxHashMap<usize, Real> = FxHashMap::default();
        for &u in &ids {
            let mut s = 0.0;
            for &k in &ids {
                if k != u {
                    s += *d.get(&dk(u, k)).unwrap();
                }
            }
            rsum.insert(u, s);
        }
        let (mut bi, mut bj) = (ids[0], ids[1]);
        if m > 2 {
            let mut best_q = Real::INFINITY;
            for a in 0..m {
                for b in (a + 1)..m {
                    let (u, v) = (ids[a], ids[b]);
                    let q = (m as Real - 2.0) * *d.get(&dk(u, v)).unwrap()
                        - *rsum.get(&u).unwrap()
                        - *rsum.get(&v).unwrap();
                    if q < best_q {
                        best_q = q;
                        bi = u;
                        bj = v;
                    }
                }
            }
        }
        let duv = *d.get(&dk(bi, bj)).unwrap();
        let (d_iw, d_jw) = if m > 2 {
            let diw = 0.5 * duv + (*rsum.get(&bi).unwrap() - *rsum.get(&bj).unwrap()) / (2.0 * (m as Real - 2.0));
            (diw, duv - diw)
        } else {
            (duv / 2.0, duv / 2.0)
        };
        let d_iw = d_iw.max(MIN_BL);
        let d_jw = d_jw.max(MIN_BL);

        let aln = {
            let u = profiles[bi].as_ref().unwrap();
            let vp = profiles[bj].as_ref().unwrap();
            pair_viterbi_profile(&u.clv, &vp.clv, &pij(duv))
        };
        let log_pu = log_mat(&pij(d_iw));
        let log_pv = log_mat(&pij(d_jw));
        let mut w_clv: Vec<ProfileCol> = Vec::new();
        let mut w_sub: Vec<FxHashMap<usize, usize>> = Vec::new();
        for c in &aln {
            let mut col: FxHashMap<usize, usize> = FxHashMap::default();
            let clv: ProfileCol = match (c.a, c.b) {
                (Some(ca), Some(cb)) => {
                    let u = profiles[bi].as_ref().unwrap();
                    let vp = profiles[bj].as_ref().unwrap();
                    for (&sx, &xr) in &u.sub[ca] {
                        col.insert(sx, xr);
                    }
                    for (&sy, &yr) in &vp.sub[cb] {
                        col.insert(sy, yr);
                    }
                    let mu = pull(&u.clv[ca], &log_pu, a_size);
                    let mv = pull(&vp.clv[cb], &log_pv, a_size);
                    (0..a_size).map(|a| mu[a] + mv[a]).collect()
                }
                (Some(ca), None) => {
                    let u = profiles[bi].as_ref().unwrap();
                    for (&sx, &xr) in &u.sub[ca] {
                        col.insert(sx, xr);
                    }
                    pull(&u.clv[ca], &log_pu, a_size)
                }
                (None, Some(cb)) => {
                    let vp = profiles[bj].as_ref().unwrap();
                    for (&sy, &yr) in &vp.sub[cb] {
                        col.insert(sy, yr);
                    }
                    pull(&vp.clv[cb], &log_pv, a_size)
                }
                (None, None) => unreachable!("profile-Viterbi column with neither residue"),
            };
            w_clv.push(clv);
            w_sub.push(col);
        }
        let w = profiles.len();
        profiles.push(Some(Profile { clv: w_clv, sub: w_sub }));
        active.retain(|&x| x != bi && x != bj);
        for &k in &active {
            let dd = t_ml(
                &profiles[w].as_ref().unwrap().clv,
                &profiles[k].as_ref().unwrap().clv,
            );
            d.insert(dk(w, k), dd);
        }
        active.push(w);
        profiles[bi] = None;
        profiles[bj] = None;
    }

    let root_id = active[0];
    let root = profiles[root_id].as_ref().unwrap();
    let mut col_assignments: Vec<Vec<u32>> = sequences.iter().map(|s| vec![u32::MAX; s.len()]).collect();
    for c in 0..root.sub.len() {
        for (&seq, &res) in &root.sub[c] {
            col_assignments[seq][res] = c as u32;
        }
    }
    (col_assignments, root.sub.len())
}

// ============================================================
// fsa aligner (pair_posteriors → sequence_annealing)
// ============================================================

fn fsa_anneal_msa(
    sequences: &[Vec<u32>],
    pairs: &[Pair],
    p: &FsaModelParams,
    tau_init: Real,
    posterior_threshold: Real,
    n_newton_iters: usize,
    top_k_factor: Option<Real>,
    gap_factor: Real,
    match_prob_threshold: Option<Real>,
) -> (Vec<Vec<u32>>, usize) {
    let mut pair_map: FxHashMap<(u32, u32), PairPosterior> = FxHashMap::default();
    for &(i, j) in pairs {
        let pp = pair_posteriors(
            &sequences[i as usize],
            &sequences[j as usize],
            p.lambda,
            p.mu,
            p.r,
            &p.qsub,
            &p.pi,
            tau_init,
            posterior_threshold,
            n_newton_iters,
            top_k_factor,
        );
        pair_map.insert(
            (i, j),
            PairPosterior {
                li: sequences[i as usize].len(),
                lj: sequences[j as usize].len(),
                matches: pp.match_post,
            },
        );
    }
    let seq_lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();
    let annealed = sequence_annealing(AnnealingArgs {
        seq_lengths: &seq_lengths,
        pair_posteriors: &pair_map,
        gap_factor,
        edge_weight_threshold: 0.0,
        match_prob_threshold: match_prob_threshold.unwrap_or(0.01),
    });
    (annealed.col_assignments, annealed.n_cols as usize)
}

// ============================================================
// The pipeline
// ============================================================

pub struct PipelineOutput {
    pub history: HistoryData,
    pub n_cols: usize,
    pub n_branches: usize,
    /// node id → name (for `history_to_stockholm`'s `names` arg).
    pub names: Vec<String>,
}

pub fn initial_alignment_pipeline(input: &PipelineInput) -> PipelineOutput {
    let n_seqs = input.sequences.len();
    let p = &input.params;

    // ----- Step A: MSA (unless presupplied) -----
    let (col_assignments, n_cols): (Vec<Vec<u32>>, usize) = if let Some((ca, nc)) = &input.presup_msa {
        (ca.clone(), *nc as usize)
    } else {
        let mut rng = MtRng(MersenneTwister::new(input.seed));
        // TS selectPairs: fullThreshold=16, c=2.0 (defaults the pipeline leaves unset).
        let pairs = select_pairs(n_seqs as u32, &mut rng, input.pair_strategy, 16, 2.0);
        match input.aligner {
            Aligner::Fsa => fsa_anneal_msa(
                input.sequences,
                &pairs,
                p,
                input.tau_init,
                input.posterior_threshold,
                input.n_newton_iters,
                input.top_k_factor,
                input.gap_factor,
                input.match_prob_threshold,
            ),
            Aligner::ViterbiSl => {
                viterbi_single_linkage_msa(input.sequences, &pairs, p, input.tau_init, input.n_newton_iters)
            }
            // profile-NJ ignores `pairs` (it builds its own full t_ML matrix) + draws no rng ⇒ the
            // select_pairs draw above is inert for this aligner; the MSA is deterministic.
            Aligner::ProfileNj => profile_nj_msa(input.sequences, p, input.tau_init, input.n_newton_iters),
        }
    };

    // ----- Step B+C: distances + BioNJ (unless tree supplied) -----
    let tree: Tree;
    let mut branch_length: FxHashMap<u64, Real>;
    let node_names: Vec<String>;
    if let Some(pt) = &input.presup_tree {
        tree = pt.tree.clone();
        branch_length = pt.branch_length.clone();
        node_names = pt.node_names.clone();
    } else {
        let dist = distances_from_msa(
            input.sequences,
            &col_assignments,
            n_cols as u32,
            p.lambda,
            p.mu,
            p.r,
            &p.qsub,
            &p.pi,
            input.tau_init,
            input.n_newton_iters,
            false, // subs-only (the TS distancesFromMSA default)
            crate::fsa::distance::DEFAULT_MIN_ALIGNED_SITES,
            crate::fsa::distance::DEFAULT_FALLBACK_DISTANCE,
        );
        let built = bionj(&dist.d, input.names);
        tree = built.tree;
        branch_length = FxHashMap::default();
        for (&bk, &bl) in &built.branch_lengths {
            branch_length.insert(bk, if bl < MIN_WARMSTART_BRANCH_LENGTH { MIN_WARMSTART_BRANCH_LENGTH } else { bl });
        }
        // node id → name from BioNJ node_names map.
        let mut max_id: Node = 0;
        for &id in built.node_names.node_to_name.keys() {
            if id > max_id {
                max_id = id;
            }
        }
        let mut nn = vec![String::new(); (max_id as usize) + 1];
        for (&id, name) in &built.node_names.node_to_name {
            nn[id as usize] = name.clone();
        }
        node_names = nn;
    }

    // ----- Step D: Fitch parsimony for internal-node presence -----
    let all_nodes: FxHashSet<Node> = get_all_nodes(&tree);
    let max_node = *all_nodes.iter().max().unwrap();
    let n_nodes = (max_node as usize) + 1;
    let leaf_nodes: Vec<Node> = (0..n_seqs as u32).collect();
    let leaf_set: FxHashSet<Node> = leaf_nodes.iter().copied().collect();
    let root = max_node; // project convention: root = max node id
    let internal_order = postorder_internal(&tree, root, &leaf_set, n_nodes);

    let mut leaf_presence: Vec<Vec<bool>> = (0..n_cols).map(|_| vec![false; n_seqs]).collect();
    for (si, cols) in col_assignments.iter().enumerate() {
        for &col in cols {
            leaf_presence[col as usize][si] = true;
        }
    }
    let fitch = fitch_presence(&leaf_presence, &leaf_nodes, &internal_order, &tree, root);

    // ----- Assemble History -----
    let mut internal_plus_root = internal_order.clone();
    internal_plus_root.push(root);
    let msa = build_msa_from_col_assignments(&col_assignments, n_cols, &internal_plus_root, Some(&fitch.presence));

    // seq_len from MSALengths + 0-fill for Fitch-absent nodes.
    let mut seq_len_map = msa_lengths(&msa);
    for &n in &all_nodes {
        seq_len_map.entry(n).or_insert(0);
    }

    // Assemble HistoryData (Vec orders are #12-irrelevant: consumed into maps).
    let edges: Vec<[Node; 2]> = tree
        .iter()
        .map(|&b| {
            let (lo, hi) = parse_branch(b);
            [lo, hi]
        })
        .collect();
    let branch_length_vec: Vec<(Node, Node, Real)> = branch_length
        .iter()
        .map(|(&bk, &bl)| {
            let (lo, hi) = parse_branch(bk);
            (lo, hi, bl)
        })
        .collect();
    let seq_len: Vec<(Node, usize)> = seq_len_map.iter().map(|(&n, &l)| (n, l)).collect();
    let seqs: Vec<(Node, Vec<u32>)> = (0..n_seqs).map(|si| (si as Node, input.sequences[si].clone())).collect();
    let mut pairwise: Vec<PairwiseData> = Vec::new();
    for &b in &tree {
        let (lo, hi) = parse_branch(b);
        pairwise.push(PairwiseData { lo, hi, pairs: get_pair(&msa, lo, hi) });
    }

    let history = HistoryData { edges, branch_length: branch_length_vec, seq_len, seqs, pairwise };

    PipelineOutput { history, n_cols, n_branches: tree.len(), names: node_names }
}

/// All node ids referenced by the tree's branches.
fn get_all_nodes(tree: &Tree) -> FxHashSet<Node> {
    let mut s = FxHashSet::default();
    for &b in tree {
        let (lo, hi) = parse_branch(b);
        s.insert(lo);
        s.insert(hi);
    }
    s
}
