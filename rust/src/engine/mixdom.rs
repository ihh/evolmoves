//! MixDom — the generalised Phylo-HMM O(L²) partition Forward (owns both likelihood factors).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// MixDom — the generalised Phylo-HMM O(L²) partition Forward (§A0, `\secref{mixdom}`).  Owns BOTH
// likelihood factors.  The pure DP is `crate::models::mixdom::mixdom_forward_log_z`; this builds the precompute
// (per-domain Felsenstein U + per-branch TKF91 conditional matrices + per-column TKF types), mirroring
// TS `mixdomPrecompute`, from a History, then calls the DP.  SLICE 1 = the fixed-param forward value.
// ============================================================================

/// One MixDom domain (wire).  The RAW reversible generator `Q_d = buildGtrRateMatrix(exch,freq,
/// normalize=false)` (Q[a,b]=S·π, NO unit-rate norm) is rebuilt from `exch`+`freq` here; π = `freq`.
/// `ext` is the F·F row-major fragment-extension matrix, `frag` the length-F initial fragment dist.
pub struct MixDomDomainR {
    pub ins_rate: f64,
    pub del_rate: f64,
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub ext: Vec<f64>,
    pub frag: Vec<f64>,
}
/// A MixDom model (wire): top-level geometric ratio κ_main, domain-class distribution ν, per-domain
/// models.  `a` = alphabet size, `f` = the (uniform) fragtype count.
pub struct MixDomParamsR {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainR>,
    pub a: usize,
    pub f: usize,
}

/// Resident MixDom state (`--sample-mixdom`, slice 2b).  MixDom OWNS both likelihood factors via the
/// `withIndelOrdering` seam: the target is `exp(mixdom_forward_logz_ordered(H, ψ))`, and the within-gap
/// ordering `ψ` is a resident auxiliary (the `indel.ordering` BranchPaths slot) carried + reconciled on
/// align moves + resampled by the `resampleOrdering` term-op.  The resident `q`/`pi` (EngineState) =
/// `baseParams.sub` and `lambda`/`mu`/`r` = `baseParams.indel` — the DECOUPLED base that shapes the realign
/// PROPOSAL densities + the ψ proposal; `params` (the domain mixture) scores the TARGET via the ordered
/// forward.  FIXED-TOPOLOGY v1 (align + branch-length moves only).  `psi` stored canonical lo→hi per branch.
pub struct MixDomResident {
    pub params: MixDomParamsR,
    pub leaf_names: FxHashMap<Node, String>,
    /// ψ = the within-gap ordering, per branch, stored canonical (lo→hi).  Seeded at construction via a
    /// whole-tree `sample_paths` in `d.edges` ARRAY order (= TS `history.tree` Set order).
    pub psi: FxHashMap<BranchKey, Vec<u8>>,
    /// `indel.resampleOrdering` selection weight (TS default 1); 0 ⇒ the op is absent.
    pub w_resample: f64,
    // ── Slice 4 parameter-training (mixdomTrainTarget).  `params.domains[d].{freq,exch,ins_rate,del_rate}`,
    //    `params.dom_dist` (ν) and `params.kappa_main` are MUTATED by the train moves (the mixdom.* slots);
    //    the forward + E-step re-read them.  Move weights (0 ⇒ the move is absent from selectMove).
    pub w_freq: f64,
    pub w_exch: f64,
    pub w_indel_kappa: f64,
    pub w_indel_rate: f64,
    pub w_nu: f64,
    pub w_kappa_main: f64,
    /// Parameter priors (TS `MixDomTrainOpts`): `h`=λ-prior Exp rate; `a_pi` Dirichlet π^(d) pseudocount;
    /// `(a_s,b_s)` Gamma on S^(d); `alpha_nu` Dirichlet ν pseudocount; `(a_kap,b_kap)` Beta on κ_main.
    pub h: f64,
    pub a_pi: f64,
    pub a_s: f64,
    pub b_s: f64,
    pub alpha_nu: f64,
    pub a_kap: f64,
    pub b_kap: f64,
    /// Adaptation state (mutated at iter 99).  freq: block size `freq_k` + concentration `freq_s` + the
    /// K-throughput tuner (`freq_nadapt`/`freq_last_tput`/`freq_kdir`); exch: block size `exch_k`; the two
    /// indel slides: `kappa_sigma` / `rate_sigma`.
    pub freq_k: usize,
    pub freq_s: f64,
    pub freq_nadapt: u32,
    pub freq_last_tput: f64,
    pub freq_kdir: i64,
    pub exch_k: usize,
    pub kappa_sigma: f64,
    pub rate_sigma: f64,
    /// Per-adapting-move acceptance windows `(proposed, accepted)` since the last adapt: indices
    /// [0]=freq, [1]=exch, [2]=indelKappa, [3]=indelRate (the step() finalise reads them at iter 99).
    pub train_window: [(u32, u32); 4],
}

/// The virtual above-root edge singlet (TKF92 at ext=0): only S/I rows reachable (κ=λ/μ).  == TS
/// `rootSingletLog`.
pub(crate) fn mixdom_root_singlet_log(ins: f64, del: f64) -> [[f64; 5]; 5] {
    let kappa = ins / del;
    let mut m = [[f64::NEG_INFINITY; 5]; 5];
    m[0][2] = kappa.dln();
    m[0][4] = (1.0 - kappa).dln();
    m[2][2] = kappa.dln();
    m[2][4] = (1.0 - kappa).dln();
    m
}

/// MixDom partition Forward `log P(MSA|tree,params)` over the engine's BuildMSA column order — the
/// engine port of TS `mixdomForwardLogZ`.  Builds the precompute (mirroring `mixdomPrecompute`) then
/// calls the pure DP `crate::models::mixdom::mixdom_forward_log_z`.  Owns BOTH factors (the joint on
/// substitution-felsenstein, 0 on indel).  Branch iteration is CANONICAL (ascending BranchKey) — the
/// branch-sum-order landmine; TS `mixdomPrecompute` is canonicalized to match.
pub(crate) fn mixdom_forward_logz(h: &History, p: &MixDomParamsR, table: &ObsTable) -> f64 {
    if h.tree.is_empty() {
        return (1.0 - p.kappa_main).dln();
    }
    let root = canonical_root(&h.tree); // == TS Math.max(...nodes)
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    mixdom_forward_logz_for_columns(h, p, &msa, root, &dir, table)
}

/// The flat MixDom precompute (`MixDomDPInputs`) over an explicit column order — the inputs the pure DP
/// ([`crate::models::mixdom::mixdom_forward_log_z`] / [`crate::models::mixdom::mixdom_segment_posteriors`]) consumes.
pub(crate) struct MixDomPrecomp {
    pub(crate) l: usize,
    pub(crate) ndom: usize,
    pub(crate) nb: usize,
    pub(crate) f: usize,
    pub(crate) log_u: Vec<f64>,
    pub(crate) log_breal: Vec<f64>,
    pub(crate) log_broot: Vec<f64>,
    pub(crate) log_ext: Vec<f64>,
    pub(crate) log_notext: Vec<f64>,
    pub(crate) log_frag: Vec<f64>,
    pub(crate) type_real: Vec<i32>,
    pub(crate) type_root: Vec<i32>,
    pub(crate) profile_id: Vec<i32>,
    pub(crate) log_v: Vec<f64>,
    pub(crate) log_kappa: f64,
    pub(crate) log_1m_kappa: f64,
}

/// Build the MixDom flat precompute over an EXPLICIT column order — the engine port of the precompute half
/// of TS `mixdomForwardLogZForColumns` / `mixdomSegmentPosteriors` (they share one `MixDomDPInputs`).
/// `root`/`dir` key the branch orientation + Felsenstein peel.  `l == 0` ⇒ the DP short-circuits on it.
pub(crate) fn mixdom_precompute_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> MixDomPrecomp {
    let ndom = p.domains.len();
    let a = p.a;
    let f = p.f;
    let log_kappa = p.kappa_main.dln();
    let log_1m_kappa = (1.0 - p.kappa_main).dln();
    let l = msa.len();
    if l == 0 {
        return MixDomPrecomp {
            l: 0, ndom, nb: 0, f, log_u: vec![], log_breal: vec![], log_broot: vec![], log_ext: vec![],
            log_notext: vec![], log_frag: vec![], type_real: vec![], type_root: vec![], profile_id: vec![],
            log_v: p.dom_dist.iter().map(|&x| x.dln()).collect(), log_kappa, log_1m_kappa,
        };
    }
    // Real branches parent→child, CANONICAL (ascending BranchKey) order.
    let mut keys: Vec<BranchKey> = h.tree.iter().copied().collect();
    keys.sort_unstable();
    let nb = keys.len();
    let branches: Vec<(Node, Node)> = keys
        .iter()
        .map(|&k| {
            let (lo, hi) = parse_branch(k);
            if dir.parent.get(&lo) == Some(&hi) { (hi, lo) } else { (lo, hi) }
        })
        .collect();

    // Per-column presence sets (BuildMSA order).
    let present: Vec<FxHashSet<Node>> = msa.iter().map(|col| col.iter().map(|&(n, _)| n).collect()).collect();

    // Dense per-column presence-profile id (first-appearance order over ascending node ids).
    let mut sorted_nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    sorted_nodes.sort_unstable();
    let mut profile_map: std::collections::HashMap<Vec<bool>, i32> = std::collections::HashMap::new();
    let mut profile_id: Vec<i32> = Vec::with_capacity(l);
    for pres in &present {
        let key: Vec<bool> = sorted_nodes.iter().map(|n| pres.contains(n)).collect();
        let next = profile_map.len() as i32;
        profile_id.push(*profile_map.entry(key).or_insert(next));
    }

    // Per-(branch,column) TKF type (M=1,I=2,D=3,UNTOUCHED=-1) + per-column root-edge type (I where present).
    let mut type_real: Vec<i32> = vec![-1; nb * l];
    for (r, &(parent, child)) in branches.iter().enumerate() {
        for (j, pres) in present.iter().enumerate() {
            let ap = pres.contains(&parent);
            let cp = pres.contains(&child);
            type_real[r * l + j] = if ap && cp { 1 } else if ap { 3 } else if cp { 2 } else { -1 };
        }
    }
    let type_root: Vec<i32> = present.iter().map(|pres| if pres.contains(&root) { 2 } else { -1 }).collect();

    // Per-domain tables.
    let mut log_u = vec![f64::NEG_INFINITY; l * ndom];
    let mut log_breal = vec![f64::NEG_INFINITY; nb * ndom * 25];
    let mut log_broot = vec![f64::NEG_INFINITY; ndom * 25];
    let mut log_ext = vec![f64::NEG_INFINITY; ndom * f * f];
    let mut log_notext = vec![f64::NEG_INFINITY; ndom * f];
    let mut log_frag = vec![f64::NEG_INFINITY; ndom * f];
    let log_v: Vec<f64> = p.dom_dist.iter().map(|&x| x.dln()).collect();
    for d in 0..ndom {
        let dom = &p.domains[d];
        // logU: per-column Felsenstein column log-prob under this domain's RAW Q (root = canonical = TS max).
        let q = crate::kernels::block_gibbs::build_gtr_q(&dom.exch, &dom.freq, false);
        let (fparams, branch_mats) = build_felsenstein_params(h, root, &q, &dom.freq, table);
        let mut scratch = FelsensteinProbspaceScratch::new(fparams.n_nodes, a);
        for (j, col) in msa.iter().enumerate() {
            let present_set: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
            let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = h.seqs.get(&n) {
                    if pos < seq.len() {
                        leaf_residues.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot = subtree_root(&present_set, root, &dir);
            log_u[j * ndom + d] =
                column_log_prob_probspace(&fparams, &branch_mats, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        // logBreal (per-branch TKF91 conditional at the branch length, r=0).
        for (r, &k) in keys.iter().enumerate() {
            let t = *h.branch_length.get(&k).unwrap_or(&0.0);
            let cm = crate::kernels::tkf92::tkf91_cond_log_transition(dom.ins_rate, dom.del_rate, t);
            for (from, crow) in cm.iter().enumerate() {
                for (to, &v) in crow.iter().enumerate() {
                    log_breal[((r * ndom + d) * 5 + from) * 5 + to] = v;
                }
            }
        }
        // logBroot (virtual root-edge singlet).
        let rb = mixdom_root_singlet_log(dom.ins_rate, dom.del_rate);
        for (from, rrow) in rb.iter().enumerate() {
            for (to, &v) in rrow.iter().enumerate() {
                log_broot[(d * 5 + from) * 5 + to] = v;
            }
        }
        // logExt / logNotext / logFrag (F uniform; Σ_g over g-order, matching TS reduce).
        for ff in 0..f {
            let mut row_sum = 0.0f64;
            for g in 0..f {
                let x = dom.ext[ff * f + g];
                log_ext[(d * f + ff) * f + g] = x.dln();
                row_sum += x;
            }
            log_notext[d * f + ff] = (1.0 - row_sum).dln();
            log_frag[d * f + ff] = dom.frag[ff].dln();
        }
    }

    MixDomPrecomp {
        l, ndom, nb, f, log_u, log_breal, log_broot, log_ext, log_notext, log_frag, type_real, type_root,
        profile_id, log_v, log_kappa, log_1m_kappa,
    }
}

/// MixDom partition Forward over an EXPLICIT column order (precompute + DP) — the engine port of TS
/// `mixdomForwardLogZForColumns`.  Shared by `mixdom_forward_logz` (BuildMSA order) + `mixdom_forward_logz_ordered`.
pub(crate) fn mixdom_forward_logz_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> f64 {
    let pc = mixdom_precompute_for_columns(h, p, msa, root, dir, table);
    crate::models::mixdom::mixdom_forward_log_z(
        pc.l, pc.ndom, pc.nb, pc.f, &pc.log_u, &pc.log_breal, &pc.log_broot, &pc.log_ext, &pc.log_notext,
        &pc.log_frag, &pc.type_real, &pc.type_root, &pc.profile_id, &pc.log_v, pc.log_kappa, pc.log_1m_kappa,
    )
}

/// MixDom segmentation forward-backward over an explicit column order (the training E-step's
/// responsibilities γ + E[D] + E[n^dom] + logZ) — precompute + [`crate::models::mixdom::mixdom_segment_posteriors`].
pub(crate) fn mixdom_segment_posteriors_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> crate::models::mixdom::MixDomSegPost {
    let pc = mixdom_precompute_for_columns(h, p, msa, root, dir, table);
    crate::models::mixdom::mixdom_segment_posteriors(
        pc.l, pc.ndom, pc.nb, pc.f, &pc.log_u, &pc.log_breal, &pc.log_broot, &pc.log_ext, &pc.log_notext,
        &pc.log_frag, &pc.type_real, &pc.type_root, &pc.profile_id, &pc.log_v, pc.log_kappa, pc.log_1m_kappa,
    )
}

/// The MixDom canonical column order (`\secref{mixdom-colorder}`) under the within-gap ordering ψ — the
/// engine port of TS `mixdomColumnOrder`.  BuildMSA's column-emission mechanics with TWO changes vs
/// `build_msa`: (1) each node's state path comes from ψ oriented anc→desc (canonical lo→hi stored, I↔D
/// transposed when the ancestor is `hi`), root row = `[S, I×seqLen, E]`; (2) the leader-selection
/// postorder visits children in LEAF-LABEL canonical order (least descendant-leaf NAME) — invariant under
/// node relabelling / save-reload, unlike build_msa's max-node postorder.  `psi` is keyed by canonical
/// BranchKey; `leaf_names` supplies leaf node→name.
pub(crate) fn mixdom_column_order(
    h: &History,
    root: Node,
    dir: &Directed,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
) -> Vec<Vec<(Node, usize)>> {
    if h.tree.is_empty() {
        return vec![];
    }
    let nodes = get_tree_nodes(&h.tree);
    // Least descendant-leaf label per node (bottom-up), defining the canonical child order.
    let mut least: FxHashMap<Node, String> = FxHashMap::default();
    fn visit_least(n: Node, dir: &Directed, leaf_names: &FxHashMap<Node, String>, least: &mut FxHashMap<Node, String>) -> String {
        let kids = dir.children.get(&n).map(|v| v.as_slice()).unwrap_or(&[]);
        let label = if kids.is_empty() {
            leaf_names.get(&n).cloned().unwrap_or_else(|| n.to_string())
        } else {
            let mut best: Option<String> = None;
            for &c in kids {
                let cm = visit_least(c, dir, leaf_names, least);
                if best.as_ref().map_or(true, |b| cm < *b) {
                    best = Some(cm);
                }
            }
            best.unwrap()
        };
        least.insert(n, label.clone());
        label
    }
    visit_least(root, dir, leaf_names, &mut least);
    // Leaf-label-ordered postorder (children sorted ascending by least-leaf label).
    let mut post: Vec<Node> = Vec::new();
    fn visit_post(n: Node, dir: &Directed, least: &FxHashMap<Node, String>, out: &mut Vec<Node>) {
        let mut kids: Vec<Node> = dir.children.get(&n).cloned().unwrap_or_default();
        kids.sort_by(|a, b| least[a].cmp(&least[b]));
        for c in kids {
            visit_post(c, dir, least, out);
        }
        out.push(n);
    }
    visit_post(root, dir, &least, &mut post);

    // Per-node state path: root = [S, I×seqLen, E]; each branch's path = ψ oriented anc→desc.
    let mut state_path: FxHashMap<Node, Vec<u8>> = FxHashMap::default();
    let root_len = *h.seq_len.get(&root).unwrap_or(&0);
    let mut rp = Vec::with_capacity(root_len + 2);
    rp.push(ST_S);
    for _ in 0..root_len {
        rp.push(ST_I);
    }
    rp.push(ST_E);
    state_path.insert(root, rp);
    for &bk in h.tree.iter() {
        let (lo, hi) = parse_branch(bk);
        let m = anc(lo, hi, dir);
        let n = desc(lo, hi, dir);
        let stored = psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]);
        // ψ stored canonical lo→hi; get(m,n) returns as-is if m<n (m=lo) else transposed (m=hi).
        let path = if m == lo { stored.to_vec() } else { transpose_smide_state_path(stored) };
        state_path.insert(n, path);
    }

    let mut jc: FxHashMap<Node, usize> = FxHashMap::default();
    let mut kc: FxHashMap<Node, usize> = FxHashMap::default();
    for &n in &nodes {
        jc.insert(n, 0);
        kc.insert(n, 0);
    }
    let mut columns: Vec<Vec<(Node, usize)>> = Vec::new();
    loop {
        let rk = *kc.get(&root).unwrap();
        if state_path[&root][rk] == ST_E {
            break;
        }
        // First leaf-label-postorder node whose NEXT state is an insertion (bounds-guarded:
        // an out-of-range index is TS `undefined !== I` ⇒ skip).
        let mut leader = root;
        for &n in &post {
            let kn = *kc.get(&n).unwrap();
            let sp = &state_path[&n];
            if kn + 1 < sp.len() && sp[kn + 1] == ST_I {
                leader = n;
                break;
            }
        }
        let mut column: Vec<(Node, usize)> = Vec::new();
        let mut stack = vec![leader];
        while let Some(cur) = stack.pop() {
            let knew = *kc.get(&cur).unwrap() + 1;
            kc.insert(cur, knew);
            let state = state_path[&cur][knew];
            if state == ST_M || state == ST_I {
                let jj = *jc.get(&cur).unwrap();
                column.push((cur, jj));
                jc.insert(cur, jj + 1);
            }
            if state != ST_D {
                if let Some(kids) = dir.children.get(&cur) {
                    for &c in kids {
                        stack.push(c);
                    }
                }
            }
        }
        if !column.is_empty() {
            columns.push(column);
        }
    }
    columns
}

/// MixDom partition Forward over the ψ-ORDERED columns — the engine port of TS
/// `mixdomForwardLogZForOrdering`.  Orders the columns by `mixdom_column_order(h, ψ)` then runs the
/// partition Forward precompute + DP on them.  The order-sensitive scorer the joint (H,ψ) sampler uses.
pub(crate) fn mixdom_forward_logz_ordered(
    h: &History,
    p: &MixDomParamsR,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
        return (1.0 - p.kappa_main).dln();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let cols = mixdom_column_order(h, root, &dir, psi, leaf_names);
    mixdom_forward_logz_for_columns(h, p, &cols, root, &dir, table)
}

/// JSON wire form of a MixDom model at the wasm boundary.  `""` ⇒ `None`.  Per-domain `exch` (upper-tri
/// A(A−1)/2) + `freq` (A) rebuild the RAW `Q_d`; `ext` (F·F row-major) + `frag` (F) the fragment chain.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct MixDomDomainWire {
    pub ins_rate: f64,
    pub del_rate: f64,
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub ext: Vec<f64>,
    pub frag: Vec<f64>,
}
#[derive(serde::Deserialize)]
pub struct MixDomWire {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainWire>,
}
/// Parse the wasm MixDom JSON (`""`/malformed/empty-domains ⇒ `None`).  `a`/`f` from domain 0 (uniform).
pub fn parse_mixdom_json(s: &str) -> Option<MixDomParamsR> {
    if s.is_empty() {
        return None;
    }
    let w: MixDomWire = serde_json::from_str(s).ok()?;
    if w.domains.is_empty() {
        return None;
    }
    let a = w.domains[0].freq.len();
    let f = w.domains[0].frag.len();
    let domains: Vec<MixDomDomainR> = w
        .domains
        .into_iter()
        .map(|d| MixDomDomainR { ins_rate: d.ins_rate, del_rate: d.del_rate, exch: d.exch, freq: d.freq, ext: d.ext, frag: d.frag })
        .collect();
    Some(MixDomParamsR { kappa_main: w.kappa_main, dom_dist: w.dom_dist, domains, a, f })
}
/// Value-gate entry: the MixDom partition Forward for a serialized HistoryData + a MixDom model — vs TS
/// `mixdomForwardLogZ` (bit-identical f64).
pub fn mixdom_forward_logz_from_data(d: &HistoryData, p: &MixDomParamsR) -> f64 {
    mixdom_forward_logz(&History::from_data(d), p, &ObsTable::default())
}

/// Wire form of a MixDom TERM (slice 2b): the `MixDomParamsR` fields + the leaf NAMES (the base
/// HistoryData wire lacks them, needed by `mixdom_column_order`'s leaf-label postorder) + the
/// `resampleOrdering` selection weight.  `""` / empty-domains ⇒ `None` (⇒ no MixDom chain).
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct MixDomTermWire {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainWire>,
    pub leaf_names: Vec<(i64, String)>,
    pub w_resample: f64,
    // Slice 4 train move weights (absent ⇒ 0 ⇒ the move is not in selectMove).
    #[serde(default)]
    pub w_freq: f64,
    #[serde(default)]
    pub w_exch: f64,
    #[serde(default)]
    pub w_indel_kappa: f64,
    #[serde(default)]
    pub w_indel_rate: f64,
    #[serde(default)]
    pub w_nu: f64,
    #[serde(default)]
    pub w_kappa_main: f64,
    // Priors + adapt inits (absent ⇒ the TS defaults).
    #[serde(default)]
    pub h: Option<f64>,
    #[serde(default)]
    pub a_pi: Option<f64>,
    #[serde(default)]
    pub a_s: Option<f64>,
    #[serde(default)]
    pub b_s: Option<f64>,
    #[serde(default)]
    pub alpha_nu: Option<f64>,
    #[serde(default)]
    pub a_kap: Option<f64>,
    #[serde(default)]
    pub b_kap: Option<f64>,
    #[serde(default)]
    pub freq_k0: Option<f64>,
    #[serde(default)]
    pub freq_s0: Option<f64>,
    #[serde(default)]
    pub exch_k0: Option<f64>,
    #[serde(default)]
    pub kappa_sigma0: Option<f64>,
    #[serde(default)]
    pub rate_sigma0: Option<f64>,
}
/// Parse the wasm MixDom-TERM JSON into a `MixDomResident` (ψ left EMPTY — `EngineState::new` seeds it
/// at construction via the whole-tree SamplePaths).  `""`/malformed/empty-domains ⇒ `None`.
pub fn parse_mixdom_resident_json(s: &str) -> Option<MixDomResident> {
    if s.is_empty() {
        return None;
    }
    let w: MixDomTermWire = serde_json::from_str(s).ok()?;
    w.to_resident()
}

impl MixDomTermWire {
    /// Build the resident from the wire — ψ left EMPTY (seeded by `EngineState::new`'s whole-tree `SamplePaths`),
    /// the K/S adapt clamps + `unwrap_or` default priors/sigmas.  Returns `None` iff no domains (⇒ no MixDom).
    /// The config-struct native path (`run_mcmc_native`) and the wasm string path (`parse_mixdom_resident_json`)
    /// share this ONE conversion so their defaulting is bit-identical (the sibling `XWire::to_resident` pattern,
    /// which MixDom alone had baked inline).
    pub fn to_resident(self) -> Option<MixDomResident> {
        let w = self;
        if w.domains.is_empty() {
            return None;
        }
        let a = w.domains[0].freq.len();
    let f = w.domains[0].frag.len();
    let domains: Vec<MixDomDomainR> = w
        .domains
        .into_iter()
        .map(|d| MixDomDomainR { ins_rate: d.ins_rate, del_rate: d.del_rate, exch: d.exch, freq: d.freq, ext: d.ext, frag: d.frag })
        .collect();
    let params = MixDomParamsR { kappa_main: w.kappa_main, dom_dist: w.dom_dist, domains, a, f };
    let leaf_names: FxHashMap<Node, String> = w.leaf_names.into_iter().map(|(n, nm)| (n as Node, nm)).collect();
    // Adapt inits (TS MixDomFreqOperator/MixDomExchOperator constructors): K clamped, S floored at 2.
    let n_exch = a * (a - 1) / 2;
    let freq_k0 = w.freq_k0.unwrap_or(4.0);
    let freq_s0 = w.freq_s0.unwrap_or(80.0);
    let exch_k0 = w.exch_k0.unwrap_or(8.0);
    let freq_k = (freq_k0.round() as usize).clamp(2, a.max(2));
    let freq_s = freq_s0.max(2.0);
    let exch_k = (exch_k0.round() as usize).clamp(1, n_exch.max(1));
    Some(MixDomResident {
        params,
        leaf_names,
        psi: FxHashMap::default(),
        w_resample: w.w_resample,
        w_freq: w.w_freq,
        w_exch: w.w_exch,
        w_indel_kappa: w.w_indel_kappa,
        w_indel_rate: w.w_indel_rate,
        w_nu: w.w_nu,
        w_kappa_main: w.w_kappa_main,
        h: w.h.unwrap_or(1.0),
        a_pi: w.a_pi.unwrap_or(1.0),
        a_s: w.a_s.unwrap_or(1.0),
        b_s: w.b_s.unwrap_or(1.0),
        alpha_nu: w.alpha_nu.unwrap_or(1.0),
        a_kap: w.a_kap.unwrap_or(2.0),
        b_kap: w.b_kap.unwrap_or(2.0),
        freq_k,
        freq_s,
        freq_nadapt: 0,
        freq_last_tput: -1.0,
        freq_kdir: 1,
        exch_k,
        kappa_sigma: w.kappa_sigma0.unwrap_or(0.3),
        rate_sigma: w.rate_sigma0.unwrap_or(0.3),
        train_window: [(0, 0); 4],
    })
    }
}

/// Value-gate entry for the ψ-ORDERED MixDom forward.  `psi_rows` = `(lo, hi, states)` canonical lo→hi;
/// `leaf_names` = `(node, name)`.  Vs TS `mixdomForwardLogZForOrdering`.
pub fn mixdom_forward_logz_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> f64 {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    mixdom_forward_logz_ordered(&h, p, &psi, &names, &ObsTable::default())
}

/// Value-gate entry for the MixDom segmentation forward-backward over the ψ-ORDERED columns (the training
/// E-step's γ/E[D]/E[n^dom]/logZ) — vs TS `mixdomSegmentPosteriors(mixdomPrecompute(mixdomColumnOrder(h,ψ)))`.
pub fn mixdom_segment_posteriors_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> crate::models::mixdom::MixDomSegPost {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let cols = mixdom_column_order(&h, root, &dir, &psi, &names);
    mixdom_segment_posteriors_for_columns(&h, p, &cols, root, &dir, &ObsTable::default())
}

/// The MixDom training E-step over the resident (params, ψ) — the shared core of the value gate + the
/// slice-4 train moves.  Returns `(per_domain HR stats, domain_mass, e_d, en_dom)` over the ψ-ORDERED
/// columns weighted by the segmentation-FB γ.  Domain Q = RAW `build_gtr_q(exch,freq,false)`; FB/forward
/// root = canonical_root (max id); HR inside-outside topology root = chooseRoot; the ψ-ordered column node
/// order (NOT build_msa, NOT sorted) matches TS `ColumnNodes`.  = TS `makeTrainEStepCache`'s body.
pub(crate) fn mixdom_estep_core(
    h: &History,
    p: &MixDomParamsR,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
    table: &ObsTable,
) -> (Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>, f64, Vec<f64>) {
    let a = p.a;
    let domain_q: Vec<Vec<f64>> = p.domains.iter().map(|dom| crate::kernels::block_gibbs::build_gtr_q(&dom.exch, &dom.freq, false)).collect();
    let domain_pi: Vec<Vec<f64>> = p.domains.iter().map(|dom| dom.freq.clone()).collect();
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let cols = mixdom_column_order(h, root_c, &dir_c, psi, leaf_names);
    let sp = mixdom_segment_posteriors_for_columns(h, p, &cols, root_c, &dir_c, table);
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &pp) in &dir_hr.parent {
        parent_of[c as usize] = pp as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &cols {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let (per_domain, domain_mass) = crate::kernels::holmes_rubin::holmes_rubin_mixdom_estep(
        a, &domain_q, &domain_pi, &sp.gamma, cols.len(), n_nodes, &parent_of, &branch_len, &col_offsets,
        &col_nodes, &res_offsets, &res_nodes, &res_obs,
    );
    (per_domain, domain_mass, sp.e_d, sp.en_dom)
}

/// The MixDom parameter prior (`\secref{mixdomtrain}`) at the resident `params` — port of TS
/// `mixdomTrainTarget`'s `paramPrior`: per-domain [λ~Exp(h) + κ=λ/μ~U(0,1) stored-coord density
/// `log h − hλ + log λ − 2 log μ`, −∞ unless `0<κ<1 ∧ λ,μ>0`; π^(d)~Dir(a_pi)] + Σ-over-all-domains
/// exch S~Gamma(a_s,b_s) + ν~Dir(alpha_nu) + κ_main~Beta(a_kap,b_kap).  Summation order = TS (domain-major).
pub(crate) fn mixdom_param_prior(md: &MixDomResident) -> f64 {
    let p = &md.params;
    let a = p.a;
    let ndom = p.domains.len();
    let freq_alpha = vec![md.a_pi; a];
    let nu_alpha = vec![md.alpha_nu; ndom];
    let mut lp = 0.0f64;
    for dom in &p.domains {
        let lam = dom.ins_rate;
        let mu = dom.del_rate;
        let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
        if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < 1.0) {
            return f64::NEG_INFINITY;
        }
        lp += md.h.dln() - md.h * lam + lam.dln() - 2.0 * mu.dln();
        lp += crate::kernels::block_gibbs::log_dirichlet_density(&dom.freq, &freq_alpha);
    }
    for dom in &p.domains {
        for &s in &dom.exch {
            lp += crate::kernels::block_gibbs::log_gamma_pdf(s, md.a_s, md.b_s);
        }
    }
    lp += crate::kernels::block_gibbs::log_dirichlet_density(&p.dom_dist, &nu_alpha);
    lp += crate::kernels::block_gibbs::log_beta_pdf(p.kappa_main, md.a_kap, md.b_kap);
    lp
}

/// Public value-gate wrapper for [`mixdom_param_prior`] (vs TS `mixdomTrainTarget(...).logProb`).
pub fn mixdom_param_prior_pub(md: &MixDomResident) -> f64 {
    mixdom_param_prior(md)
}


/// Value-gate entry for the MixDom training E-step (slice 3 part 2): per-domain Holmes-Rubin sufficient
/// stats `(Nij, Ti, rootOcc)` + `domain_mass` — vs TS `holmesRubinMixDomEStep`.
pub fn mixdom_estep_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> (Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>) {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    let (per_domain, domain_mass, _e_d, _en_dom) = mixdom_estep_core(&h, p, &psi, &names, &ObsTable::default());
    (per_domain, domain_mass)
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/mixdom-colorder.test.ts` (`\secref{mixdom-colorder}`).
//
// ✔ `engine/mixdom.rs` has **no `#[cfg(test)]` module at all**, and `mixdom_column_order` has zero test
// callers.  It is the ψ-driven canonical within-gap column order — the thing that makes a MixDom
// likelihood a function of the HISTORY rather than of how the history happened to be built.
// ============================================================================
#[cfg(test)]
mod column_order_tests {
    use super::*;

    /// A 3-leaf star `(0,1,2)3` where leaf 0 carries ONE extra residue — so there is a gap whose
    /// within-gap position is exactly what ψ decides.
    fn star() -> History {
        let d = HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.4), (2, 3, 0.5)],
            seq_len: vec![(0, 3), (1, 2), (2, 2), (3, 2)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1]), (2, vec![1, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1]] },
            ],
        };
        History::from_data(&d)
    }

    fn names() -> FxHashMap<Node, String> {
        [(0u32, "A".to_string()), (1, "B".to_string()), (2, "C".to_string())].into_iter().collect()
    }

    /// ψ for the star, with leaf 0's extra residue placed either LAST or FIRST in its gap.
    /// ⚠ Stored canonically lo→hi, i.e. leaf→root, so the extra LEAF residue is a `D` in that direction.
    fn psi(extra_last: bool) -> FxHashMap<BranchKey, Vec<u8>> {
        let mut m = FxHashMap::default();
        let p0 = if extra_last {
            vec![ST_S, ST_M, ST_M, ST_D, ST_E]
        } else {
            vec![ST_S, ST_D, ST_M, ST_M, ST_E]
        };
        m.insert(make_branch_key(0, 3), p0);
        m.insert(make_branch_key(1, 3), vec![ST_S, ST_M, ST_M, ST_E]);
        m.insert(make_branch_key(2, 3), vec![ST_S, ST_M, ST_M, ST_E]);
        m
    }

    /// A per-column signature: the set of present node ids, sorted.
    fn sig(cols: &[Vec<(Node, usize)>]) -> Vec<Vec<Node>> {
        cols.iter().map(|c| { let mut v: Vec<Node> = c.iter().map(|&(n, _)| n).collect(); v.sort_unstable(); v }).collect()
    }

    /// **ψ DECIDES the within-gap position — the two placements give different column orders.**
    ///
    /// ⛔ This is the property the whole section exists for: a MixDom likelihood reads the columns IN
    /// ORDER (the domain segmentation is a run-length process along the alignment), so if the order
    /// were not a function of ψ the same history would score differently depending on nothing.
    /// Conversely, if ψ did NOT reach the order, the `resampleOrdering` move would be sampling a latent
    /// that changes no density — a move with no target.
    #[test]
    fn psi_decides_where_an_inserted_column_lands_in_the_order() {
        let h = star();
        let root = 3u32;
        let dir = directed_topology(&h.tree, root);
        let nm = names();

        let last = mixdom_column_order(&h, root, &dir, &psi(true), &nm);
        let first = mixdom_column_order(&h, root, &dir, &psi(false), &nm);

        // Same columns, different ORDER.
        assert_eq!(last.len(), 3, "expected 3 columns, got {}", last.len());
        assert_eq!(first.len(), 3);
        let (sl, sf) = (sig(&last), sig(&first));
        assert_ne!(sl, sf, "ψ did not reach the column order: both give {sl:?}");
        let (mut a, mut b) = (sl.clone(), sf.clone());
        a.sort(); b.sort();
        assert_eq!(a, b, "the two orders are not permutations of each other: {sl:?} vs {sf:?}");

        // ⛔ NON-VACUITY: the leaf-0-only column must EXIST, or there is no gap to position.
        assert!(sl.iter().any(|c| c == &vec![0u32]), "no singleton column for the inserted residue: {sl:?}");
    }

    /// **The order is invariant under INTERNAL-NODE RELABELLING, because the tie-break is by leaf NAME.**
    ///
    /// ⛔ That is the difference from `build_msa`, whose postorder visits children by max node id. A
    /// node-id-dependent order would make the MixDom likelihood depend on how the history was BUILT —
    /// the [[canonical-enumeration-ledger-reproducibility]] class, and the reason a save/reload or a
    /// resume could silently re-score an unchanged history.
    ///
    /// ⚠ Pinned on the LEAF-NAME signature, not the node-id one: relabelling moves the ids by
    /// construction, so an id-keyed comparison could only ever fail.
    #[test]
    fn the_column_order_is_invariant_under_internal_node_relabelling() {
        let root = 3u32;
        let nm = names();
        let h = star();
        let dir = directed_topology(&h.tree, root);
        let before = mixdom_column_order(&h, root, &dir, &psi(true), &nm);

        // Relabel: leaves 0,1,2 → 7,9,8 (names follow), root 3 → 5. The TREE and the sequences are
        // unchanged; only the integer labels move.
        let d2 = HistoryData {
            edges: vec![[7, 5], [9, 5], [8, 5]],
            branch_length: vec![(7, 5, 0.3), (9, 5, 0.4), (8, 5, 0.5)],
            seq_len: vec![(7, 3), (9, 2), (8, 2), (5, 2)],
            seqs: vec![(7, vec![0, 1, 2]), (9, vec![0, 1]), (8, vec![1, 1])],
            pairwise: vec![
                PairwiseData { lo: 5, hi: 7, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 5, hi: 9, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 5, hi: 8, pairs: vec![[0, 0], [1, 1]] },
            ],
        };
        let h2 = History::from_data(&d2);
        let dir2 = directed_topology(&h2.tree, 5);
        let nm2: FxHashMap<Node, String> =
            [(7u32, "A".to_string()), (9, "B".to_string()), (8, "C".to_string())].into_iter().collect();
        // ψ relabelled the same way. ⚠ `lo`/`hi` flip for these keys (5 < 7/8/9), so the ancestor is now
        // `lo` and the stored path is root→leaf: the leaf's extra residue is an `I` in that direction.
        let mut p2: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
        p2.insert(make_branch_key(5, 7), vec![ST_S, ST_M, ST_M, ST_I, ST_E]);
        p2.insert(make_branch_key(5, 9), vec![ST_S, ST_M, ST_M, ST_E]);
        p2.insert(make_branch_key(5, 8), vec![ST_S, ST_M, ST_M, ST_E]);
        let after = mixdom_column_order(&h2, 5, &dir2, &p2, &nm2);

        let name_sig = |cols: &[Vec<(Node, usize)>], nm: &FxHashMap<Node, String>| -> Vec<Vec<String>> {
            cols.iter().map(|c| {
                let mut v: Vec<String> = c.iter()
                    .map(|&(n, _)| nm.get(&n).cloned().unwrap_or_else(|| "·".to_string()))
                    .collect();
                v.sort();
                v
            }).collect()
        };
        assert_eq!(
            name_sig(&before, &nm), name_sig(&after, &nm2),
            "the column order moved under a pure relabelling"
        );
        // ⛔ NON-VACUITY: the relabelling must have genuinely MOVED the ids, or this compares a history
        //    with itself.
        assert_ne!(sig(&before), sig(&after), "the two histories carry the same node ids");
    }

    /// **The tie-break reads the NAMES, not the node ids — proven by permuting only the names.**
    ///
    /// ⛔ The relabelling test above establishes invariance, but it cannot distinguish "ordered by leaf
    /// name" from "ordered by node id" on a fixture where the two agree. ✔ MEASURED: replacing the
    /// name-order sort with `kids.sort_unstable()` (ids) left both of the tests above GREEN. This one
    /// permutes the NAME map while holding the history, ψ and every node id fixed — so an id-ordered
    /// implementation cannot move, and a name-ordered one must.
    #[test]
    fn the_child_tie_break_is_by_leaf_name_and_not_by_node_id() {
        // ⚠ A BIFURCATING fixture, and the star above cannot replace it: with one root and three leaf
        //   children there are no sibling SUBTREES whose relative visit order is observable. ✔ Measured
        //   — the first version of this test used the star and could not move at all. Here each cherry
        //   carries its own inserted residue, so which cherry is visited first decides which singleton
        //   column comes first.
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.3), (2, 5, 0.3), (3, 5, 0.3), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 2), (2, 3), (3, 2), (4, 2), (5, 2), (6, 2)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1]), (2, vec![1, 1, 2]), (3, vec![0, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 1, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 3, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 4, hi: 6, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 5, hi: 6, pairs: vec![[0, 0], [1, 1]] },
            ],
        };
        let h = History::from_data(&d);
        let root = 6u32;
        let dir = directed_topology(&h.tree, root);
        let mut psi_t: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
        // The two inserted leaf residues (ancestor is the cherry, so leaf→cherry is a `D`).
        psi_t.insert(make_branch_key(0, 4), vec![ST_S, ST_M, ST_M, ST_D, ST_E]);
        psi_t.insert(make_branch_key(2, 5), vec![ST_S, ST_M, ST_M, ST_D, ST_E]);
        for (a, b) in [(1u32, 4u32), (3, 5), (4, 6), (5, 6)] {
            psi_t.insert(make_branch_key(a, b), vec![ST_S, ST_M, ST_M, ST_E]);
        }

        // Ascending: name order == id order ⇒ cherry 4 (least "A") before cherry 5 (least "C").
        let ascending: FxHashMap<Node, String> = [(0u32, "A"), (1, "B"), (2, "C"), (3, "D")]
            .into_iter().map(|(n, s)| (n, s.to_string())).collect();
        // Permuted: cherry 4's least leaf is now "C" and cherry 5's is "A" ⇒ the visit order REVERSES,
        // while every node id is unchanged.
        let permuted: FxHashMap<Node, String> = [(0u32, "C"), (1, "D"), (2, "A"), (3, "B")]
            .into_iter().map(|(n, s)| (n, s.to_string())).collect();

        let a = mixdom_column_order(&h, root, &dir, &psi_t, &ascending);
        let b = mixdom_column_order(&h, root, &dir, &psi_t, &permuted);
        assert_ne!(
            sig(&a), sig(&b),
            "permuting only the NAMES did not move the order — the tie-break is reading node ids"
        );
        // ⚠ And they must still be the same COLUMNS: a name permutation reorders, it cannot create or
        //   destroy a column.
        let (mut x, mut y) = (sig(&a), sig(&b));
        x.sort(); y.sort();
        assert_eq!(x, y, "a name permutation changed the column SET: {x:?} vs {y:?}");
    }
}
