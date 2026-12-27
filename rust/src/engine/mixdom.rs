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
#[derive(Clone, serde::Serialize, serde::Deserialize)]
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
#[derive(Clone, serde::Serialize, serde::Deserialize)]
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
    /// This term's sampler state — the per-domain parameters and the indel ORDERING ψ.  ★ ψ belongs HERE even though `main.tex` and `ts/priors.ts` both call it an *auxiliary*: it is an OWNED auxiliary, persistent, with its own move (`resampleOrdering`), and `withIndelOrdering` composes it INTO the target — so it is chain state of the AUGMENTED chain, not a per-proposal draw.
    pub sampled: MixDomSampled,
    /// This term's adaptation machinery.  ⚠ INCOMPLETE BY CONSTRUCTION: the LIVE adapted step sizes live in `EngineState::guarded_log_sigma`, a flat per-OP array outside every resident; these are the SEEDS.
    pub adapt: MixDomAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: MixDomPrior,
    /// This term's fixed configuration, including move WEIGHTS.
    pub cfg: MixDomCfg,
}

/// `MixDomResident`'s sampler state — the per-domain parameters and the indel ORDERING ψ.  ★ ψ belongs HERE even though `main.tex` and `ts/priors.ts` both call it an *auxiliary*: it is an OWNED auxiliary, persistent, with its own move (`resampleOrdering`), and `withIndelOrdering` composes it INTO the target — so it is chain state of the AUGMENTED chain, not a per-proposal draw.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MixDomSampled {
    pub params: MixDomParamsR,
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub psi: FxHashMap<BranchKey, Vec<u8>>,
}

/// `MixDomResident`'s adaptation machinery.  ⚠ INCOMPLETE BY CONSTRUCTION: the LIVE adapted step sizes live in `EngineState::guarded_log_sigma`, a flat per-OP array outside every resident; these are the SEEDS.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MixDomAdapt {
    pub freq_k: usize,
    pub freq_s: f64,
    pub freq_nadapt: u32,
    pub freq_last_tput: f64,
    pub freq_kdir: i64,
    pub exch_k: usize,
    pub kappa_sigma: f64,
    pub rate_sigma: f64,
    pub train_window: [(u32, u32); 4],
}

/// `MixDomResident`'s prior hyperparameters — fixed for a run.
pub struct MixDomPrior {
    pub h: f64,
    pub a_pi: f64,
    pub a_s: f64,
    pub b_s: f64,
    pub alpha_nu: f64,
    pub a_kap: f64,
    pub b_kap: f64,
}

/// `MixDomResident`'s fixed configuration, including move WEIGHTS.
pub struct MixDomCfg {
    pub leaf_names: FxHashMap<Node, String>,
    pub w_resample: f64,
    pub w_freq: f64,
    pub w_exch: f64,
    pub w_indel_kappa: f64,
    pub w_indel_rate: f64,
    pub w_nu: f64,
    pub w_kappa_main: f64,
}

/// MixDom: the per-domain indel/substitution parameters.  ⚠ The deepest rendering in the writer —
/// a scalar, a flat vector, and then TWO nested levels per domain (`mixdom.freq{d}_{a}`).
impl crate::engine::slots::SampledSlots for MixDomResident {
    fn slot_names(&self) -> Vec<String> {
        // The reference's names, in the order `mixdom-train.ts` registers them, then the ψ slot
        // `withIndelOrdering` owns.
        ["mixdom.sub.frequencies", "mixdom.sub.exchangeabilities", "mixdom.indel",
         "mixdom.top.kappa", "mixdom.top.nu", "indel.ordering"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ THREE arrays, not one interleaved blob — the shapes `mixDomSlotsFromParams` produces.
        // The port carried `[ins, del, freq…, exch…]` per domain in a single slot, which is not a
        // naming difference: a checkpoint written that way is unreadable by the other tier, and a
        // linkage spec sharing only the per-domain frequencies has no slot to name.
        // ⛔ ψ IS SAMPLED STATE AND WAS NOT DECLARED — a SEVENTH missing declaration, in a resident
        // the previous increment's census counted as already complete.  ✔ MEASURED:
        // `MixDomResumeState` carries `psi` (it must — `resampleOrdering` drifts it, and a resume
        // that reset it would continue a different chain), and `slot_names` listed five slots for
        // six pieces of state.
        //
        // ★ THE CONSISTENCY CENSUS COULD NOT SEE IT, AND THAT IS THE REUSABLE POINT.  It compares
        // `slot_names()` against the KEYS of `sampled_slots()` — i.e. it checks the declaration is
        // SELF-consistent, which a declaration omitting a field is.  Completeness has to be measured
        // against something OUTSIDE the declaration, and the resume mirror is exactly that: an
        // independently-derived answer to "what state must survive a checkpoint".
        //
        // ⚠ Sorted by packed key, matching the reference's codec: `ts/indel-ordering.ts` writes
        // `{[String(branchKey)]: path}` over integer-like keys ⇒ V8 emits ascending NUMERIC.
        let mut psi: Vec<(i64, Vec<i64>)> = self
            .sampled
            .psi
            .iter()
            .map(|(k, path)| (*k as i64, path.iter().map(|x| *x as i64).collect()))
            .collect();
        psi.sort_by_key(|(k, _)| *k);
        let (mut freq, mut exch, mut indel) = (Vec::new(), Vec::new(), Vec::new());
        for d in self.sampled.params.domains.iter() {
            freq.extend(d.freq.iter().copied());
            exch.extend(d.exch.iter().copied());
            indel.push(d.ins_rate);
            indel.push(d.del_rate);
        }
        vec![
            ("mixdom.sub.frequencies".to_string(), SlotValue::RealArray(freq)),
            ("mixdom.sub.exchangeabilities".to_string(), SlotValue::RealArray(exch)),
            ("mixdom.indel".to_string(), SlotValue::RealArray(indel)),
            ("mixdom.top.kappa".to_string(), SlotValue::scalar(self.sampled.params.kappa_main)),
            ("mixdom.top.nu".to_string(), SlotValue::RealArray(self.sampled.params.dom_dist.clone())),
            ("indel.ordering".to_string(), SlotValue::BranchPaths(psi)),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{branch_paths, chunked, reals, scalar};
        let nd = self.sampled.params.domains.len();
        let wf = self.sampled.params.domains.first().map(|d| d.freq.len()).unwrap_or(0);
        let we = self.sampled.params.domains.first().map(|d| d.exch.len()).unwrap_or(0);
        let freq = chunked(reals(slots, "mixdom.sub.frequencies")?, wf, "mixdom.sub.frequencies")?;
        let exch =
            chunked(reals(slots, "mixdom.sub.exchangeabilities")?, we, "mixdom.sub.exchangeabilities")?;
        let indel = reals(slots, "mixdom.indel")?;
        // ⛔ The DOMAIN COUNT is fixed by the model file, so a payload with a different one is a
        // checkpoint from a different model — refused, never truncated to fit.
        if freq.len() != nd || exch.len() != nd || indel.len() != 2 * nd {
            return Err(format!(
                "mixdom payload describes {}/{}/{} domain rows where this run has {nd} domain(s)",
                freq.len(),
                exch.len(),
                indel.len() / 2
            ));
        }
        for (d, dom) in self.sampled.params.domains.iter_mut().enumerate() {
            dom.freq = freq[d].clone();
            dom.exch = exch[d].clone();
            dom.ins_rate = indel[2 * d];
            dom.del_rate = indel[2 * d + 1];
        }
        self.sampled.params.kappa_main = scalar(slots, "mixdom.top.kappa")?;
        self.sampled.params.dom_dist = reals(slots, "mixdom.top.nu")?.to_vec();
        self.sampled.psi = branch_paths(slots, "indel.ordering")?
            .iter()
            .map(|(k, path)| (*k as BranchKey, path.iter().map(|x| *x as u8).collect()))
            .collect();
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out = vec![("mixdom.kappaMain".to_string(), self.sampled.params.kappa_main)];
        out.extend(
            self.sampled.params.dom_dist.iter().enumerate().map(|(d, v)| (format!("mixdom.nu{d}"), *v)),
        );
        for (d, dom) in self.sampled.params.domains.iter().enumerate() {
            out.push((format!("mixdom.lambda{d}"), dom.ins_rate));
            out.push((format!("mixdom.mu{d}"), dom.del_rate));
            out.extend(dom.freq.iter().enumerate().map(|(a, f)| (format!("mixdom.freq{d}_{a}"), *f)));
            out.extend(dom.exch.iter().enumerate().map(|(i, e)| (format!("mixdom.exch{d}_{i}"), *e)));
        }
        out
    }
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

/// ★★ **THE MixDom TARGET** — the ψ-ordered forward TEMPERED on the `'sub'` axis, i.e. the single
/// quantity every MixDom accept scores against.  ⛔ MixDom is NOT a [`SubFactor`] arm, so the
/// 2026-12-25 "the nine owner arms now temper" fix did not reach it and its target was scored
/// UNTEMPERED at every site — which is correct on the cold rung (`t_sub == 1`) and a DIFFERENT LAW on
/// every hot one.
///
/// ✔ The reference's shape is read off its own registration rather than inferred:
/// `ts/substmodels/mixdom.ts` registers the ordered forward as a `'substitution-felsenstein'`
/// override (with `'indel-pairhmm'` overridden to a constant 0), and `ts/mcmc.ts:1148` applies
/// `temperSubLogL(invT_sub, subOverride(…))` to an override's RESULT exactly as it does to
/// Felsenstein's — so the reference's MixDom target IS `orderedLogZ / T_sub`, with the indel half
/// identically 0 at every temperature.
///
/// ⚠ **Byte-neutral for every currently-reachable run, BY CONSTRUCTION rather than by measurement:**
/// [`temper_logsub`] early-returns at `t_sub == 1.0` with no float operation, and the only route to a
/// non-1 `t_sub` for this owner is a hot `--replica` rung.
pub(crate) fn mixdom_target(
    h: &History,
    p: &MixDomParamsR,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
    table: &ObsTable,
    t_sub: f64,
    trait_ref: Option<&TraitModel>,
) -> f64 {
    let owned =
        crate::engine::adapt::temper_logsub(mixdom_forward_logz_ordered(h, p, psi, leaf_names, table), t_sub);
    // \u{2605} The \u{a7}A5 trait factor is the THIRD additive channel, and it is NOT MixDom's to own:
    // `ts/mcmc.ts:1161` combines `logSub + logIndel + logTrait`, where an owner's override supplies the
    // first two and the `'trait-ctmc'` override supplies the third independently.  So it is added AFTER
    // the tempering (the reference tempers it on its OWN axis, `invT_trait` at `ts/mcmc.ts:1123`, which
    // nothing in this engine sets \u{2014} the same pre-existing simplification `engine_likelihood` makes).
    // \u{26d4} `None` takes the UNCHANGED expression rather than `+ 0.0`: `(-0.0) + (+0.0)` is `+0.0`,
    // different bits, so a blanket add would not be byte-neutral for a non-trait run (the I8a lesson).
    match trait_ref {
        None => owned,
        Some(tm) => owned + trait_log_likelihood(h, tm),
    }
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
             sampled: MixDomSampled { params: params, psi: FxHashMap::default() },
             adapt: MixDomAdapt { freq_k: freq_k, freq_s: freq_s, freq_nadapt: 0, freq_last_tput: -1.0, freq_kdir: 1, exch_k: exch_k, kappa_sigma: w.kappa_sigma0.unwrap_or(0.3), rate_sigma: w.rate_sigma0.unwrap_or(0.3), train_window: [(0, 0); 4] },
             prior: MixDomPrior { h: w.h.unwrap_or(1.0), a_pi: w.a_pi.unwrap_or(1.0), a_s: w.a_s.unwrap_or(1.0), b_s: w.b_s.unwrap_or(1.0), alpha_nu: w.alpha_nu.unwrap_or(1.0), a_kap: w.a_kap.unwrap_or(2.0), b_kap: w.b_kap.unwrap_or(2.0) },
             cfg: MixDomCfg { leaf_names: leaf_names, w_resample: w.w_resample, w_freq: w.w_freq, w_exch: w.w_exch, w_indel_kappa: w.w_indel_kappa, w_indel_rate: w.w_indel_rate, w_nu: w.w_nu, w_kappa_main: w.w_kappa_main },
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

/// ★★ THE ψ SEED — extracted so there is ONE derivation with TWO callers.
///
/// `EngineState::new` calls it for a chain that seeds its own ordering; the `[[bin]]` coupled
/// `--families` driver calls {@link mixdom_seed_psi_from_data} to seed EVERY family's ψ up front, on
/// the reference's dedicated stream, before any per-family block runs.
///
/// ⛔ The branch ORDER is `d.edges` ARRAY order (= TS `history.tree` Set order, which
/// `serializeHistory` emits and TS `sampleOrdering` iterates).  The per-branch traceback consumes a
/// VARIABLE number of draws, so the ORDER — not merely the final stream position — is load-bearing:
/// re-ordering the branches changes the ψ values, not just the rng phase.
pub(crate) fn seed_mixdom_psi<R: FnMut() -> f64>(
    rng: &mut R, h: &History, edges: &[[Node; 2]], lambda: f64, mu: f64, r: f64, t_indel: f64,
) -> FxHashMap<BranchKey, Vec<u8>> {
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let order: Vec<BranchKey> = edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
    let (drawn, _lp) = sample_paths(rng, &order, root, h, lambda, mu, r, t_indel);
    let mut psi: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
    for (bk, ad) in drawn {
        let (lo, hi) = parse_branch(bk);
        psi.insert(bk, orient_psi_path(&ad, lo, anc(lo, hi, &dir)));
    }
    psi
}

/// The `[[bin]]`-facing ψ seeder: one `sampleOrdering` draw against `d`, on the supplied stream.
///
/// ★ This is what lets the coupled `--families` driver reproduce the reference's seeding ORDER.
/// `runMultiFamilyMCMC` seeds ψ for every family on ONE dedicated stream
/// (`MT((seed ^ 0x1234567) >>> 0)`) BEFORE any block, so each block starts with ψ already present and
/// never consumes chain rng on it — whereas a chain that seeds its own ψ both picks different values
/// and re-phases its whole move stream.  Rows are canonical `lo→hi`, sorted, matching
/// `MixDomResumeState::psi`.
///
/// ⚠ `t_indel` is 1.0: the reference's `withIndelOrdering` captures the UNTEMPERED base params.
pub fn mixdom_seed_psi_from_data(
    d: &HistoryData, lambda: f64, mu: f64, r: f64, rng: &mut crate::numerics::rng::MersenneTwister,
) -> Vec<(Node, Node, Vec<u8>)> {
    let h = History::from_data(d);
    let psi = seed_mixdom_psi(&mut || rng.random(), &h, &d.edges, lambda, mu, r, 1.0);
    let mut rows: Vec<(Node, Node, Vec<u8>)> =
        psi.into_iter().map(|(bk, p)| { let (lo, hi) = parse_branch(bk); (lo, hi, p) }).collect();
    rows.sort_unstable_by_key(|&(a, b, _)| (a, b));
    rows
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
    // ★★ AN ABSENT ψ FALLS BACK TO `build_msa`, which is the REFERENCE'S OWN BRANCH:
    //    `makeTrainEStepCache` reads `orderingFromExtra(e)` and takes
    //    `ordering ? mixdomColumnOrder(h, ordering) : BuildMSA(h)`.
    //    ⛔ It is REACHED, not defensive.  The coupled `--families` sweep hands its single-ChainState
    //    operators `{ history: families[0].history, extra: currentGlobal }` — `currentGlobal` ALONE
    //    (`ts/multifamily-mcmc.ts:451`), and ψ is a PER-FAMILY slot that lives in `families[f].extra`,
    //    so the proposal's E-step genuinely sees no ordering and segments the PLAIN column order.
    //    FAITHFUL-NOT-OPTIMAL (R-1): segmenting a DIFFERENT column order from the one the target
    //    scores is strictly worse-matched ⇒ lower acceptance.  Matched for faithfulness; queued
    //    in `doc/plans/post-retirement-reform-sweep.md`.
    //    ⚠ The TARGET still uses the ψ order; only the PROPOSAL does not.  That is DB-correct either
    //    way — the reverse-E-step firewall makes ANY occupancy statistic valid, so the choice reaches
    //    mixing and never the stationary law — which is exactly why only a byte comparison separates
    //    them.  Same class as the measured "the reference does not POOL its proposals" finding.
    //    ⚠ Unreachable from a single-family chain: `EngineState::new` seeds ψ before the first
    //    evaluation, so that path keeps the ordered branch and stays byte-identical.
    let cols = if psi.is_empty() {
        let post = crate::tree::postorder_from_dir(&dir_c, root_c);
        build_msa(h, root_c, &dir_c, &post)
    } else {
        mixdom_column_order(h, root_c, &dir_c, psi, leaf_names)
    };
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
    let p = &md.sampled.params;
    let a = p.a;
    let ndom = p.domains.len();
    let freq_alpha = vec![md.prior.a_pi; a];
    let nu_alpha = vec![md.prior.alpha_nu; ndom];
    let mut lp = 0.0f64;
    for dom in &p.domains {
        let lam = dom.ins_rate;
        let mu = dom.del_rate;
        let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
        if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < 1.0) {
            return f64::NEG_INFINITY;
        }
        lp += md.prior.h.dln() - md.prior.h * lam + lam.dln() - 2.0 * mu.dln();
        lp += crate::kernels::block_gibbs::log_dirichlet_density(&dom.freq, &freq_alpha);
    }
    for dom in &p.domains {
        for &s in &dom.exch {
            lp += crate::kernels::block_gibbs::log_gamma_pdf(s, md.prior.a_s, md.prior.b_s);
        }
    }
    lp += crate::kernels::block_gibbs::log_dirichlet_density(&p.dom_dist, &nu_alpha);
    lp += crate::kernels::block_gibbs::log_beta_pdf(p.kappa_main, md.prior.a_kap, md.prior.b_kap);
    lp
}

/// Public value-gate wrapper for [`mixdom_param_prior`] (vs TS `mixdomTrainTarget(...).logProb`).
pub fn mixdom_param_prior_pub(md: &MixDomResident) -> f64 {
    mixdom_param_prior(md)
}


/// Value-gate entry for the MixDom training E-step (slice 3 part 2): per-domain Holmes-Rubin sufficient
/// stats `(Nij, Ti, rootOcc)` + `domain_mass` — vs TS `holmesRubinMixDomEStep`.
/// All FOUR E-step outputs, for the coupled `--families` pooling.
///
/// ⚠ `mixdom_estep_ordered_from_data` DROPS `e_d` and `en_dom`, which the ν-Dirichlet and
/// κ_main-Beta movers consume — so a pooled sweep built on it would silently have no statistics for
/// two of its six movers.
pub fn mixdom_estep_all_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> (Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>, f64, Vec<f64>) {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    mixdom_estep_core(&h, p, &psi, &names, &ObsTable::default())
}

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

/// ★★ **W5-34 — `_stat_mixdom_train_db`: the MixDom TRAINING operators against an importance
/// reference drawn from their own prior.**
///
/// The five operator groups (per-domain frequencies and exchangeabilities, per-domain (λ, μ),
/// the top-level ν, and κ_main) are scored by `mixdom_forward_logz_ordered` on a FIXED `(H, ψ)`.
/// With the history held fixed the target is a pure parameter posterior.
///
/// ⛔⛔ **CORRECTED — this header used to say the reference is "self-normalised importance sampling
/// from the prior … NO SECOND SAMPLER", which is the OPPOSITE of what the cell below does.**  The
/// cell builds exactly a second sampler, and says so at the site: prior IS was MEASURED unusable
/// here (ESS **2 of 120 000** on a structured fixture, and the unstructured fixture that gave a
/// usable ESS could not fail — deleting the frequency arm's Hastings IMPROVED the agreement).  The
/// stale sentence survived the change because nothing checks a doc header against the code beneath
/// it; it is the [[machine-precision-residual-is-a-canary]] discipline applied to prose.  ⇒ the
/// reference is an INDEPENDENT second MH sampler on the same target, sharing no arithmetic with the
/// chain's accept rule.
///
/// ⛔ **The prior the reference draws from is the one `mixdom_param_prior` scores, term for term**,
/// and every hyperparameter is set EXPLICITLY on the wire rather than left to default.  A
/// reference that drew from a slightly different prior would produce a posterior the chain is not
/// targeting, and the disagreement would read as a sampler bug.
///
/// ⚠ **The summaries are BOUNDED on purpose.**  Self-normalised IS in this many dimensions has a
/// heavy weight distribution; an unbounded summary (a raw exchangeability, a raw rate) would have
/// its reference mean dominated by a handful of draws.  Each one here is either already in `[0,1]`
/// or squashed into it, which is what makes the comparison about the sampler rather than about the
/// reference's tail.
#[cfg(test)]
mod train_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;

    const A: usize = 4;
    const NDOM: usize = 2;
    const NEXCH: usize = A * (A - 1) / 2;
    // Prior hyperparameters — pinned on the wire AND used by the reference's draws.
    const H_RATE: f64 = 1.0;
    const A_PI: f64 = 1.0;
    const A_S: f64 = 1.0;
    const B_S: f64 = 1.0;
    const ALPHA_NU: f64 = 1.0;
    const A_KAP: f64 = 2.0;
    const B_KAP: f64 = 2.0;

    /// 4 taxa × 40 DNA columns, GAPLESS, in TWO COMPOSITIONAL REGIMES — columns 0-19 are A/C-rich
    /// (measured `[0.575, 0.275, 0.100, 0.050]`) and 20-39 are G/T-rich (`[0.037, 0.125, 0.412,
    /// 0.425]`).
    ///
    /// ⛔⛔ **The structure is NOT decoration — without it this cell CANNOT FAIL, and that was
    /// MEASURED.**  My first fixture was 10 unstructured columns, on which the posterior sits
    /// essentially on the prior: deleting the Dirichlet-RW Hastings from the per-domain FREQUENCY
    /// arm moved the worst summary from `0.220` to **`0.058`** — i.e. a chain with a broken
    /// acceptance agreed with the reference BETTER than the correct one — and deleting it from the
    /// ν arm gave `0.098`.  Both perturbations plainly RAN (every number moved); there was simply
    /// nothing for the Hastings to correct, because a nearly-flat target makes almost any
    /// proposal's stationary law look right.  ⇒ the two regimes give the domain mixture something
    /// to learn, so the posterior is far enough from the prior for a wrong acceptance to show.
    fn data() -> HistoryData {
        let rows: [[u32; 40]; 4] = [
            [0, 0, 0, 0, 1, 0, 1, 0, 3, 0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 2, 3, 3, 1, 3, 2, 3, 2, 2, 2, 3, 2, 3, 2, 2, 3, 2, 3, 3, 3, 2],
            [0, 0, 0, 0, 1, 0, 1, 0, 3, 0, 2, 1, 0, 0, 1, 0, 0, 2, 1, 2, 1, 3, 1, 2, 3, 2, 2, 2, 0, 3, 3, 3, 2, 3, 2, 2, 1, 3, 3, 2],
            [0, 1, 0, 0, 1, 1, 1, 0, 3, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 2, 3, 3, 1, 2, 3, 3, 2, 2, 0, 3, 2, 3, 2, 2, 3, 1, 1, 3, 2, 2],
            [1, 0, 0, 0, 1, 0, 0, 0, 3, 0, 2, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 2, 1, 3, 3, 3, 2, 2, 0, 3, 2, 3, 2, 2, 3, 1, 1, 3, 2, 2],
        ];
        let m: Vec<[usize; 2]> = (0..40).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.20), (1, 4, 0.25), (2, 5, 0.18), (3, 5, 0.30), (4, 6, 0.15), (5, 6, 0.22),
            ],
            seq_len: (0..7).map(|k| (k, 40)).collect(),
            seqs: (0..4).map(|i| (i as u32, rows[i as usize].to_vec())).collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: m },
            ],
        }
    }

    fn leaf_names() -> Vec<(i64, String)> {
        (0..4).map(|i| (i as i64, format!("L{i}"))).collect()
    }

    /// ψ — the within-gap ordering, one SMIDE state path per branch.
    ///
    /// ⛔ It is NOT optional: `mixdom_forward_logz_ordered` indexes a path per branch and an empty
    /// one panics (`index out of bounds: the len is 0`).  ★ On this fixture it is also not a
    /// CHOICE: the alignment is GAPLESS, so every branch matches all forty positions and the only
    /// state path is `S M¹⁰ E`.  That is what makes a hand-written ψ safe here and what keeps it in
    /// step with the ψ the chain seeds for itself at construction — with no insertion or deletion
    /// anywhere, there is nothing for `SamplePaths` to decide.
    fn psi_rows() -> Vec<(u32, u32, Vec<u8>)> {
        let mut path = vec![0u8];
        path.extend(std::iter::repeat(1u8).take(40));
        path.push(4u8);
        data().edges.iter().map(|e| (e[0], e[1], path.clone())).collect()
    }

    fn gamma(shape: f64, rate: f64, rng: &mut MersenneTwister) -> f64 {
        crate::kernels::block_gibbs::sample_gamma_block(shape, rate, rng)
    }

    fn dirichlet(alpha: f64, n: usize, rng: &mut MersenneTwister) -> Vec<f64> {
        let g: Vec<f64> = (0..n).map(|_| gamma(alpha, 1.0, rng).max(1e-300)).collect();
        let s: f64 = g.iter().sum();
        g.into_iter().map(|x| x / s).collect()
    }

    fn beta(a: f64, b: f64, rng: &mut MersenneTwister) -> f64 {
        let x = gamma(a, 1.0, rng).max(1e-300);
        let y = gamma(b, 1.0, rng).max(1e-300);
        x / (x + y)
    }

    /// One prior draw, in the SAME parameterisation `mixdom_param_prior` scores.
    fn draw_params(rng: &mut MersenneTwister) -> MixDomParamsR {
        let mut domains = Vec::with_capacity(NDOM);
        for _ in 0..NDOM {
            // λ ~ Exp(h); κ = λ/μ ~ U(0,1) ⇒ μ = λ/κ.  This is exactly the `h·e^{−hλ}·λ/μ²` term.
            let lam = gamma(1.0, H_RATE, rng).max(1e-12);
            let kappa = rng.random().clamp(1e-6, 1.0 - 1e-6);
            domains.push(MixDomDomainR {
                ins_rate: lam,
                del_rate: lam / kappa,
                exch: (0..NEXCH).map(|_| gamma(A_S, B_S, rng).max(1e-300)).collect(),
                freq: dirichlet(A_PI, A, rng),
                ext: vec![0.5],
                frag: vec![1.0],
            });
        }
        MixDomParamsR {
            kappa_main: beta(A_KAP, B_KAP, rng),
            dom_dist: dirichlet(ALPHA_NU, NDOM, rng),
            domains,
            a: A,
            f: 1,
        }
    }

    /// The eight BOUNDED summaries, in a fixed order shared by both arms — read through a
    /// CANONICAL domain labelling.
    ///
    /// ⛔⛔ **LABEL SWITCHING, and it is not optional to handle.**  The domains are EXCHANGEABLE in
    /// the likelihood, so the posterior is symmetric under relabelling and two correct samplers can
    /// sit in different labellings of the SAME mode.  ✔ MEASURED on the first version of this cell:
    /// `freq0_0` read chain `0.5793` against the reference's `0.0473` while `freq1_0` read chain
    /// `0.0509` against `0.5741` — the two simply SWAPPED, a 14.5-sd "failure" that was no
    /// disagreement at all.  ⇒ domains are sorted by `freq[0]` DESCENDING before anything
    /// per-domain is read, and `dom_dist` is permuted with them.
    fn summaries(p: &MixDomParamsR) -> Vec<f64> {
        let sq = |x: f64| x / (1.0 + x);
        let mut ord: Vec<usize> = (0..p.domains.len()).collect();
        ord.sort_by(|&a, &b| {
            p.domains[b].freq[0]
                .partial_cmp(&p.domains[a].freq[0])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let (d0, d1) = (&p.domains[ord[0]], &p.domains[ord[1]]);
        vec![
            p.kappa_main,
            p.dom_dist[ord[0]],
            d0.freq[0],
            d1.freq[0],
            d0.ins_rate / d0.del_rate,
            d1.ins_rate / d1.del_rate,
            sq(d0.exch[0]),
            sq(d0.ins_rate),
        ]
    }

    /// ⚠ The harness's `draw` returns ONE vector that is both the summarised coordinates and the
    /// thing `log_w` is handed, so the draw is `[8 summaries ‖ the full parameter vector]` and the
    /// weight reads the TAIL.  The extra coordinates' means are computed and ignored; what matters
    /// is that the weight sees the real parameters rather than a lossy summary of them.
    fn flatten(p: &MixDomParamsR) -> Vec<f64> {
        let mut v = summaries(p);
        v.push(p.kappa_main);
        v.extend_from_slice(&p.dom_dist);
        for d in &p.domains {
            v.push(d.ins_rate);
            v.push(d.del_rate);
            v.extend_from_slice(&d.freq);
            v.extend_from_slice(&d.exch);
        }
        v
    }

    fn unflatten(v: &[f64]) -> MixDomParamsR {
        let mut k = 8usize;
        let kappa_main = v[k];
        k += 1;
        let dom_dist = v[k..k + NDOM].to_vec();
        k += NDOM;
        let mut domains = Vec::with_capacity(NDOM);
        for _ in 0..NDOM {
            let ins_rate = v[k];
            let del_rate = v[k + 1];
            k += 2;
            let freq = v[k..k + A].to_vec();
            k += A;
            let exch = v[k..k + NEXCH].to_vec();
            k += NEXCH;
            domains.push(MixDomDomainR { ins_rate, del_rate, exch, freq, ext: vec![0.5], frag: vec![1.0] });
        }
        MixDomParamsR { kappa_main, dom_dist, domains, a: A, f: 1 }
    }

    fn clone_params(p: &MixDomParamsR) -> MixDomParamsR {
        MixDomParamsR {
            kappa_main: p.kappa_main,
            dom_dist: p.dom_dist.clone(),
            domains: p
                .domains
                .iter()
                .map(|d| MixDomDomainR {
                    ins_rate: d.ins_rate,
                    del_rate: d.del_rate,
                    exch: d.exch.clone(),
                    freq: d.freq.clone(),
                    ext: d.ext.clone(),
                    frag: d.frag.clone(),
                })
                .collect(),
            a: p.a,
            f: p.f,
        }
    }

    fn params_of(w: &MixDomTermWire) -> MixDomParamsR {
        MixDomParamsR {
            kappa_main: w.kappa_main,
            dom_dist: w.dom_dist.clone(),
            domains: w
                .domains
                .iter()
                .map(|d| MixDomDomainR {
                    ins_rate: d.ins_rate,
                    del_rate: d.del_rate,
                    exch: d.exch.clone(),
                    freq: d.freq.clone(),
                    ext: d.ext.clone(),
                    frag: d.frag.clone(),
                })
                .collect(),
            a: A,
            f: 1,
        }
    }

    /// A BLIND proposal over the whole parameter vector, sharing no code with the engine's arms.
    ///
    /// One coordinate group per call, each with its own Hastings:
    ///   * a simplex component (freq or ν): `x' = x·e^{0.3 Z}` with the complement rescaled —
    ///     `hr = s + (n−2)(ln(1−x') − ln(1−x))`
    ///   * an exchangeability or λ: multiplicative log walk — `hr = s`
    ///   * κ (= λ/μ) and κ_main: a logit walk — `hr = ln[x'(1−x')] − ln[x(1−x)]`
    fn blind_propose(p: &MixDomParamsR, rng: &mut MersenneTwister) -> (MixDomParamsR, f64) {
        let mut q = clone_params(p);
        let n = crate::engine::standard_normal(&mut || rng.random());
        let pick = (rng.random() * 5.0) as usize % 5;
        let simplex = |v: &mut Vec<f64>, i: usize, s: f64| -> f64 {
            let xi = v[i] * s.exp();
            if !(xi < 1.0) || !(xi > 0.0) {
                return f64::NEG_INFINITY;
            }
            let scale = (1.0 - xi) / (1.0 - v[i]);
            let old = v[i];
            for x in v.iter_mut() {
                *x *= scale;
            }
            v[i] = xi;
            s + (v.len() as f64 - 2.0) * ((1.0 - xi).ln() - (1.0 - old).ln())
        };
        let logit = |x: &mut f64, s: f64| -> f64 {
            let t = (*x / (1.0 - *x)).ln() + s;
            let y = 1.0 / (1.0 + (-t).exp());
            if !(y > 0.0 && y < 1.0) {
                return f64::NEG_INFINITY;
            }
            let hr = (y * (1.0 - y)).ln() - (*x * (1.0 - *x)).ln();
            *x = y;
            hr
        };
        let hr = match pick {
            0 => {
                let d = (rng.random() * NDOM as f64) as usize % NDOM;
                let a = (rng.random() * A as f64) as usize % A;
                simplex(&mut q.domains[d].freq, a, 0.3 * n)
            }
            1 => {
                let d = (rng.random() * NDOM as f64) as usize % NDOM;
                let e = (rng.random() * NEXCH as f64) as usize % NEXCH;
                let s = 0.4 * n;
                q.domains[d].exch[e] *= s.exp();
                s
            }
            2 => {
                let d = (rng.random() * NDOM as f64) as usize % NDOM;
                let s = 0.3 * n;
                let kappa = q.domains[d].ins_rate / q.domains[d].del_rate;
                q.domains[d].ins_rate *= s.exp();
                q.domains[d].del_rate = q.domains[d].ins_rate / kappa;
                // λ and μ both scale ⇒ the Jacobian of (λ,μ) ↦ (λe^s, μe^s) contributes 2s.
                2.0 * s
            }
            3 => {
                let d = (rng.random() * NDOM as f64) as usize % NDOM;
                let mut kappa = q.domains[d].ins_rate / q.domains[d].del_rate;
                let hr = logit(&mut kappa, 0.3 * n);
                q.domains[d].del_rate = q.domains[d].ins_rate / kappa;
                // μ = λ/κ, so d μ/d κ = −λ/κ² ⇒ |J| = λ/κ²; the ratio contributes −2 ln(κ'/κ).
                hr - 2.0 * (kappa / (p.domains[d].ins_rate / p.domains[d].del_rate)).ln()
            }
            _ => {
                if rng.random() < 0.5 {
                    let i = (rng.random() * NDOM as f64) as usize % NDOM;
                    simplex(&mut q.dom_dist, i, 0.3 * n)
                } else {
                    logit(&mut q.kappa_main, 0.3 * n)
                }
            }
        };
        (q, hr)
    }

    /// ★★ **MEASURED ON BOTH SIDES, and the power is NARROWER than the row claims.**
    ///
    /// The register routes this as covering "five parameter-operator groups".  ✔ Deleting each
    /// arm's proposal Hastings in turn, against a baseline of **0.129**:
    ///
    /// ```text
    ///   arm 89  per-domain FREQUENCIES   0.575   ⇒ CAUGHT  (fails the 0.35 bound)
    ///   arm 90  per-domain exchange.     0.218   ⇒ not caught
    ///   arm 93  top-level ν              0.148   ⇒ not caught
    ///   arm 94  κ_main                   0.136   ⇒ not caught
    /// ```
    ///
    /// ⇒ the bound sits between the baseline and the one perturbation that separates (2.7× headroom
    /// below, 1.6× above).  ⚠ The other three arms are EXERCISED — they move the chain, and their
    /// summaries agree — but this cell does not have the resolution to fail on them: ν and κ_main
    /// are weakly identified on any fixture of this size, so their Hastings corrections are small
    /// against the posterior spread.  Tightening the bound to reach `0.218` would leave ~1.4×
    /// headroom over the baseline and make the gate flaky, which is the trade this file refuses
    /// elsewhere.  Closing those three needs more resolution, not a smaller number.
    const MEAN_TOL: f64 = 0.35;

    const LABELS: [&str; 8] = [
        "kappaMain", "nu0", "freq0_0", "freq1_0", "kappa_dom0", "kappa_dom1", "exch0_0/(1+)", "lam0/(1+)",
    ];

    fn wire(train: bool) -> MixDomTermWire {
        // A deliberately MILD starting model: both domains begin at the uniform frequency and a
        // flat exchangeability, so the chain starts in the bulk of the prior rather than at a mode
        // it could not have found.
        let dom = |lam: f64, mu: f64| MixDomDomainWire {
            ins_rate: lam,
            del_rate: mu,
            exch: vec![1.0; NEXCH],
            freq: vec![1.0 / A as f64; A],
            ext: vec![0.5],
            frag: vec![1.0],
        };
        let w = if train { 1.0 } else { 0.0 };
        MixDomTermWire {
            kappa_main: 0.5,
            dom_dist: vec![0.5, 0.5],
            domains: vec![dom(0.05, 0.10), dom(0.07, 0.14)],
            leaf_names: leaf_names(),
            // ⛔ `w_resample = 0`: ψ must stay FIXED, or the reference — which scores one (H, ψ) —
            //    is no longer the chain's target.
            w_resample: 0.0,
            w_freq: w,
            w_exch: w,
            w_indel_kappa: w,
            w_indel_rate: w,
            w_nu: w,
            w_kappa_main: w,
            h: Some(H_RATE),
            a_pi: Some(A_PI),
            a_s: Some(A_S),
            b_s: Some(B_S),
            alpha_nu: Some(ALPHA_NU),
            a_kap: Some(A_KAP),
            b_kap: Some(B_KAP),
            freq_k0: None,
            freq_s0: None,
            exch_k0: None,
            kappa_sigma0: None,
            rate_sigma0: None,
        }
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_mixdom_training_operators_sample_their_own_posterior() {
        let d = data();
        let names = leaf_names().into_iter().map(|(n, s)| (n as u32, s)).collect::<Vec<_>>();
        let psi = psi_rows();

        // ── The REFERENCE: an INDEPENDENT second sampler on the same target. ──
        //
        // ⛔⛔ **PLAN CORRECTION — prior importance sampling CANNOT reference this cell, measured.**
        // The register routes it as `importance-sampling`, and that is what I built first.  It
        // collapses: ✔ with 40 structured columns the harness refused by name at **ESS 2 of
        // 120 000 draws (0.002 %)**, and trimming to 24 and 16 columns gave **9** either way — the
        // STRUCTURE, not the length, is what sharpens the likelihood in the frequency directions,
        // and prior draws from `Dir(1)` essentially never land there.
        //
        // ⛔ And the unstructured fixture that DID give a usable ESS could not fail: deleting the
        // Dirichlet-RW Hastings from the per-domain frequency arm moved the worst summary from
        // `0.220` to **`0.058`** — a chain with a broken acceptance agreeing with the reference
        // BETTER than the correct one, because a nearly-flat target makes almost any proposal's
        // stationary law look right.  ⇒ the two requirements are in direct opposition for a
        // prior-IS reference, so the reference is a SECOND MH SAMPLER instead (the W5-30 pattern),
        // which is indifferent to how informative the target is.
        let mut rr = MersenneTwister::new(20_270_701);
        let mut resident = wire(true).to_resident().expect("the wire must build a resident");
        let target = |res: &mut MixDomResident, p: &MixDomParamsR| -> f64 {
            let saved = std::mem::replace(&mut res.sampled.params, clone_params(p));
            let lp = mixdom_param_prior(res);
            res.sampled.params = saved;
            if !lp.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp + mixdom_forward_logz_ordered_from_data(&d, p, &psi, &names)
        };
        let mut cur = params_of(&wire(true));
        let mut cur_t = target(&mut resident, &cur);
        let mut ref_samples: Vec<Vec<f64>> = Vec::new();
        let mut ref_acc = 0usize;
        const REF_N: usize = 150_000;
        for it in 0..REF_N {
            let (prop, hr) = blind_propose(&cur, &mut rr);
            let t = target(&mut resident, &prop);
            if rr.random().ln() < (t - cur_t) + hr {
                cur = prop;
                cur_t = t;
                ref_acc += 1;
            }
            if it >= REF_N / 4 && it % 8 == 0 {
                ref_samples.push(summaries(&cur));
            }
        }
        assert!(
            ref_acc * 20 > REF_N,
            "the reference sampler accepted only {ref_acc} of {REF_N} — it is not exploring, so              agreement with it would prove nothing"
        );

        // ── The PRODUCTION arm. ──
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25f64; A];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 20_270_702;
        c.n = 120_000;
        c.thinning = 6;
        c.burn_in = 10_000;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.mixdom_term = Some(wire(true));
        let out = run_mcmc_native(&d, &q, &pi, c);

        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert!(accepted > 2_000, "only {accepted} accepts — the training operators are not moving");
        let idx = |name: &str| -> usize {
            out.scalar_param_names
                .iter()
                .position(|s| s == name)
                .unwrap_or_else(|| panic!("the trace has no `{name}` — the W5-34 channel is missing"))
        };
        let get = |row: &[f64], name: &str| row[idx(name)];
        let rows = &out.sampled_scalar_params;
        assert!(!rows.is_empty(), "the chain traced no scalar rows");

        let sq = |x: f64| x / (1.0 + x);
        // ⚠ The SAME canonical domain ordering `summaries` applies — sorted by `freq[0]`
        //   descending.  Reading the trace in wire order instead is what produced the 14.5-sd
        //   label-switching artifact; see the note on `summaries`.
        let chain: Vec<Vec<f64>> = rows
            .iter()
            .map(|row| {
                let f = |d: usize| get(row, &format!("mixdom.freq{d}_0"));
                let (a, b) = if f(0) >= f(1) { (0usize, 1usize) } else { (1usize, 0usize) };
                let lam = |d: usize| get(row, &format!("mixdom.lambda{d}"));
                let mu = |d: usize| get(row, &format!("mixdom.mu{d}"));
                vec![
                    get(row, "mixdom.kappaMain"),
                    get(row, &format!("mixdom.nu{a}")),
                    f(a),
                    f(b),
                    lam(a) / mu(a),
                    lam(b) / mu(b),
                    sq(get(row, &format!("mixdom.exch{a}_0"))),
                    sq(lam(a)),
                ]
            })
            .collect();

        // ⚠ Two independent samplers on one target: compare each summary's MEAN, scaled by the
        //   reference's own spread so the tolerance means the same thing on every coordinate.
        let mean = |v: &[Vec<f64>], k: usize| v.iter().map(|x| x[k]).sum::<f64>() / v.len() as f64;
        let sdev = |v: &[Vec<f64>], k: usize| {
            let m = mean(v, k);
            (v.iter().map(|x| (x[k] - m) * (x[k] - m)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let mut worst = (0.0f64, "");
        for (k, name) in LABELS.iter().enumerate() {
            let (mc, mr) = (mean(&chain, k), mean(&ref_samples, k));
            let sr = sdev(&ref_samples, k).max(1e-12);
            let d = (mc - mr).abs() / sr;
            println!("mixdom-train {name:>14}: chain {mc:.4} vs blind {mr:.4} (sd {sr:.4}, Δ/sd {d:.3})");
            if d > worst.0 {
                worst = (d, name);
            }
        }
        println!(
            "mixdom-train: worst Δ/sd = {:.3} on {} — chain {} draws / {accepted} accepts, blind {} draws / {ref_acc} accepts",
            worst.0, worst.1, chain.len(), ref_samples.len()
        );
        // ⛔ NON-DEGENERACY: if the reference posterior sat on the prior, agreement would say
        //    nothing — the measured failure of the first fixture.  Domain 0's frequency must be
        //    pulled well off the uniform 1/A.
        let f0 = mean(&ref_samples, 2);
        assert!(
            (f0 - 1.0 / A as f64).abs() > 0.08,
            "the reference posterior frequency is {f0:.4}, within 0.08 of the uniform {:.4} — the \
             fixture carries too little signal for a wrong acceptance to show",
            1.0 / A as f64
        );
        assert!(
            worst.0 < MEAN_TOL,
            "summary {} differs from the independent sampler by {:.3} reference sd — the MixDom \
             training operators are not sampling their own posterior",
            worst.1, worst.0
        );
    }
}

/// ★★ **W5-35 — `_stat_mixdom_joint_db`: WHICH target is the MixDom chain sampling?**
///
/// MixDom owns BOTH likelihood factors through the `withIndelOrdering` seam, so the ordered forward
/// `ℓ = mixdom_forward_logz_ordered(H, ψ)` REPLACES the base substitution and indel terms rather
/// than adding to them.  That subtraction is the whole correctness question, and it is invisible to
/// any gate that only asks whether the chain is reversible: a chain that forgot it would be
/// perfectly detailed-balanced with respect to the DOUBLE-COUNTED law.
///
/// ⇒ the cell scores TWO candidate steady states on the visited `(H, ψ)` support and asks which the
/// empirical frequencies match:
///
/// ```text
///   π_full  ∝ exp(ℓ)                               — the intended target
///   π_buggy ∝ exp(log_sub + log_indel + ℓ)         — what a missing subtraction would sample
/// ```
///
/// ⛔ Three assertions, and the middle one is what stops the cell being vacuous: `tv_full` small,
/// `tv_buggy` NOT small (the two candidates must be distinguishable ON THIS FIXTURE at all), and
/// `tv_full < tv_buggy`.  Without the second, a fixture on which the base factors happen to be
/// nearly constant would pass both ways and prove nothing.
#[cfg(test)]
mod joint_target_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use std::collections::HashMap;

    const A: usize = 4;

    /// 2 taxa × 12 DNA columns with a GAP on each side, so ψ has real freedom and
    /// `resampleOrdering` is not a no-op.
    fn data() -> HistoryData {
        // Leaf 0 carries 12 residues, leaf 1 carries 9 — three deletions give the ordering
        // something to decide.
        let a: Vec<u32> = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let b: Vec<u32> = vec![0, 1, 2, 0, 1, 3, 0, 2, 3];
        let pairs: Vec<[usize; 2]> = vec![
            [0, 0], [1, 1], [2, 2], [4, 3], [5, 4], [7, 5], [8, 6], [10, 7], [11, 8],
        ];
        HistoryData {
            edges: vec![[0, 1]],
            branch_length: vec![(0, 1, 0.45)],
            seq_len: vec![(0, a.len()), (1, b.len())],
            seqs: vec![(0, a), (1, b)],
            pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs }],
        }
    }

    fn leaf_names() -> Vec<(i64, String)> {
        vec![(0, "L0".to_string()), (1, "L1".to_string())]
    }

    /// A 2-domain DNA MixDom model — FIXED (no training weights): this cell is about the TARGET,
    /// not the parameter moves.
    fn wire() -> MixDomTermWire {
        let dom = |lam: f64, mu: f64, f: Vec<f64>| MixDomDomainWire {
            ins_rate: lam,
            del_rate: mu,
            exch: vec![1.0; A * (A - 1) / 2],
            freq: f,
            ext: vec![0.5],
            frag: vec![1.0],
        };
        MixDomTermWire {
            kappa_main: 0.5,
            dom_dist: vec![0.5, 0.5],
            domains: vec![
                dom(0.06, 0.10, vec![0.40, 0.30, 0.20, 0.10]),
                dom(0.09, 0.13, vec![0.10, 0.20, 0.30, 0.40]),
            ],
            leaf_names: leaf_names(),
            w_resample: 1.0,
            w_freq: 0.0,
            w_exch: 0.0,
            w_indel_kappa: 0.0,
            w_indel_rate: 0.0,
            w_nu: 0.0,
            w_kappa_main: 0.0,
            h: None,
            a_pi: None,
            a_s: None,
            b_s: None,
            alpha_nu: None,
            a_kap: None,
            b_kap: None,
            freq_k0: None,
            freq_s0: None,
            exch_k0: None,
            kappa_sigma0: None,
            rate_sigma0: None,
        }
    }

    fn key_of(h: &crate::engine::HistoryRecord, psi: &[(u32, u32, Vec<u8>)]) -> String {
        let mut pw: Vec<String> = h
            .pairwise
            .iter()
            .map(|(lo, hi, pairs)| {
                let ps: Vec<String> = pairs.iter().map(|q| format!("{}-{}", q[0], q[1])).collect();
                format!("{lo}_{hi}:{}", ps.join(";"))
            })
            .collect();
        pw.sort();
        let ps: Vec<String> = psi
            .iter()
            .map(|(lo, hi, p)| {
                format!("{lo}_{hi}:{}", p.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(""))
            })
            .collect();
        format!("{}||PSI={}", pw.join("|"), ps.join("|"))
    }

    fn rec_to_data(r: &crate::engine::HistoryRecord) -> HistoryData {
        HistoryData {
            edges: r.edges.clone(),
            branch_length: r.branch_length.clone(),
            seq_len: r.seq_len.clone(),
            seqs: r.seqs.clone(),
            pairwise: r
                .pairwise
                .iter()
                .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                .collect(),
        }
    }

    /// Total variation between TWO log-densities over the same support, each self-normalised —
    /// the FIXTURE's own discriminating power, independent of any chain.
    fn tv_densities(la: &[f64], lb: &[f64]) -> f64 {
        let norm = |l: &[f64]| -> Vec<f64> {
            let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = l.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            w.into_iter().map(|x| x / z).collect()
        };
        let (a, b) = (norm(la), norm(lb));
        0.5 * a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f64>()
    }

    /// Total variation between an empirical distribution and a log-density, both restricted to the
    /// same visited support and self-normalised there.
    fn tv(counts: &[f64], logp: &[f64]) -> f64 {
        let n: f64 = counts.iter().sum();
        let mx = logp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = logp.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        0.5 * counts.iter().zip(&w).map(|(c, wi)| (c / n - wi / z).abs()).sum::<f64>()
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_mixdom_chain_samples_the_subtracted_target_not_the_double_counted_one() {
        let d = data();
        let names: Vec<(u32, String)> =
            leaf_names().into_iter().map(|(n, s)| (n as u32, s)).collect();
        let params = wire().to_resident().expect("resident").sampled.params;

        let (lambda, mu, r_frag) = (0.05f64, 0.06f64, 0.4f64);
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25f64; A];

        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = lambda;
        c.mu = mu;
        c.r = r_frag;
        c.seed = 20_270_801;
        c.n = 300_000;
        c.thinning = 3;
        c.burn_in = 10_000;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        // alignBranch (scored DECOUPLED + the onHistoryProposed correction) interleaved with
        // `mixdom.resampleOrdering` — the two moves that together explore (H, ψ).
        c.w_align_branch = 1.0;
        c.record_trace = true;
        c.mixdom_term = Some(wire());

        let out = run_mcmc_native(&d, &q, &pi, c);
        assert_eq!(
            out.sampled_histories.len(),
            out.sampled_psi.len(),
            "the ψ channel is not parallel to the history channel"
        );
        assert!(!out.sampled_psi.is_empty(), "no ψ was traced — is a MixDom term resident?");

        let table = crate::engine::ObsTable::default();
        let mut counts: HashMap<String, f64> = HashMap::new();
        let mut lfull: HashMap<String, f64> = HashMap::new();
        let mut lbuggy: HashMap<String, f64> = HashMap::new();
        for (rec, psi) in out.sampled_histories.iter().zip(&out.sampled_psi) {
            let k = key_of(rec, psi);
            *counts.entry(k.clone()).or_insert(0.0) += 1.0;
            if !lfull.contains_key(&k) {
                let hd = rec_to_data(rec);
                let l = mixdom_forward_logz_ordered_from_data(&hd, &params, psi, &names);
                let h = crate::engine::History::from_data(&hd);
                let base = crate::engine::engine_likelihood(
                    &h,
                    &crate::engine::SubFactor::Folded {
                        q: &q,
                        pi: &pi,
                        mix: crate::engine::MixtureCfg::trivial(),
                    },
                    &crate::engine::IndelFactor::Rates { lambda, mu, r: r_frag, temp_indel: 1.0 },
                    &table,
                    None,
                );
                lfull.insert(k.clone(), l);
                lbuggy.insert(k, l + base);
            }
        }

        // Restrict to well-visited states: a bin seen twice contributes noise, not evidence.
        let mut keys: Vec<&String> = counts.keys().filter(|k| counts[*k] >= 30.0).collect();
        keys.sort();
        assert!(
            keys.len() >= 8,
            "only {} well-visited (H, ψ) states — the chain did not explore enough to tell two \
             candidate targets apart",
            keys.len()
        );
        let cv: Vec<f64> = keys.iter().map(|k| counts[*k]).collect();
        let lf: Vec<f64> = keys.iter().map(|k| lfull[*k]).collect();
        let lb: Vec<f64> = keys.iter().map(|k| lbuggy[*k]).collect();
        let (tv_full, tv_buggy) = (tv(&cv, &lf), tv(&cv, &lb));
        println!(
            "mixdom-joint: {} states (of {} visited), tv_full {tv_full:.4} vs tv_buggy {tv_buggy:.4}",
            keys.len(),
            counts.len()
        );

        // ⛔ NON-VACUITY FIRST, and it is a statement about the FIXTURE, not about the chain: the
        //    two candidate DENSITIES must differ from each other over the visited support.  If the
        //    base factors were near constant there, a chain would match both and agreeing with one
        //    would prove nothing.
        //
        // ⚠ This was originally phrased as `tv_buggy > 0.05` — i.e. "the chain is far from the
        //   buggy law" — and that is the WRONG DIAGNOSIS the moment the chain actually IS buggy.
        //   ✔ MEASURED: with the owned-base subtraction removed the run reads `tv_full 0.2689,
        //   tv_buggy 0.0060`, so the old form fired the INDISTINGUISHABLE message about a fixture
        //   that distinguishes the two perfectly well.  A gate that fails for the wrong reason
        //   sends the reader to the wrong place.
        let tv_between = tv_densities(&lf, &lb);
        assert!(
            tv_between > 0.05,
            "the two candidate targets are only {tv_between:.4} apart over the visited support — \
             this FIXTURE cannot tell them apart, so agreeing with one proves nothing"
        );
        // ⛔⛔ **WHY 0.05 AND NOT THE REFERENCE'S 0.010 — stated because the 2026-12-06 audit
        //    flagged this bound as five times LOOSER than the reference's with no derivation.**
        //    ✔ The bound IS derived; it had simply never been written down.  MEASURED on THIS
        //    fixture: a correct chain sits at `tv_full = 0.0191`, so the reference's `0.010` is not
        //    merely tight here, it is BELOW the floor a correct sampler can reach and would fail
        //    every run.  With the owned-base subtraction removed the same run reads `tv_full
        //    0.2689` (see the note above).  ⇒ 0.05 sits between a measured baseline and a measured
        //    break, at ~2.6x the baseline and ~5.4x below the defect.
        //    ⚠ The reference's number is not transferable because its fixture is not this one: it
        //    runs 2-leaf PROTEIN d3f1 with three domains where this cell runs 2-taxon DNA with two,
        //    and how close a correct chain gets to its own target is a property of the fixture.
        assert!(
            tv_full < 0.05,
            "the chain is {tv_full:.4} from the intended subtracted target (and {tv_buggy:.4} from \
             the double-counted one) — if the second number is the SMALL one, the owned-base \
             subtraction is missing"
        );
        assert!(
            tv_full * 2.0 < tv_buggy,
            "tv_full {tv_full:.4} is not clearly below tv_buggy {tv_buggy:.4} — the cell cannot say \
             which target the chain sampled"
        );
    }
}

// ★ The CHECKPOINT pair for this file's residents, generated from ONE field list each so the
// capture and the restore cannot disagree about which groups travel.  See
// `engine::checkpoint` for the rule and `engine::residents` for the census that checks it.
crate::impl_resident_state!(MixDomResident, sampled, adapt);
