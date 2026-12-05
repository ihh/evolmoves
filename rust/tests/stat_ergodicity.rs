//! ★★ **W5-29 — `_stat_ergodicity`: the topology moves can REACH every topology.**
//!
//! # What this is, and what it deliberately is not
//!
//! This is the one cell in the W5 estate with **no density oracle at all**.  Every other cell
//! compares a sampler against an independent reference; this one asserts REACHABILITY against an
//! exactly enumerated state space.  For four leaves there are exactly **three** unrooted
//! topologies — `{AB|CD}`, `{AC|BD}`, `{AD|BC}` — identified by their unique non-trivial
//! bipartition, so "did the chain reach all of them?" is a finite, checkable question.
//!
//! ⚠ The reference suite's own header is explicit about the limit and it is worth repeating rather
//! than quietly dropping: *"This is a coarse mixing check ('topology is reachable'), not a
//! stationarity check."*  A chain can reach every topology while visiting them in badly wrong
//! proportions, and nothing here would notice.  Stationarity for these movers is the FLUX-BALANCE
//! family's job (`engine::topology::moves::flux_balance_tests`); this cell answers the prior
//! question that family cannot — whether the move graph is connected at all.
//!
//! # The fixture is flat ON PURPOSE
//!
//! All four leaves carry the SAME two residues, which keeps the likelihood landscape nearly flat
//! across the three topologies.  ⛔ That is the point: a peaked fixture would let a correct sampler
//! fail this cell simply by preferring one topology, turning a reachability gate into a
//! mixing-rate gate with an arbitrary threshold.
//!
//! # ⚠ A stated difference from the reference
//!
//! The reference keys a topology by its leaf-NAME bipartition (`ts/diagnostics.ts bipartitions`);
//! `calib_topo_bipartitions` keys it by leaf ID.  On a four-leaf fixture with a fixed leaf
//! numbering the two are equally discriminating — but "equally discriminating" is an assertion, not
//! an aside, so the cell PROVES it: the three pinned starts must produce three DISTINCT keys.
//! Without that, a key function that collapsed every topology to one string would make
//! `visited.len() >= 3` impossible and the failure would read as a broken sampler.

// ⚠ `calib_topo_bipartitions` comes in through `engine`'s glob re-export, NOT `engine::readouts`
//   (that module is private).  Reaching for the module path would have meant widening a production
//   surface for a test's convenience.
use evolmoves::engine::{
    calib_topo_bipartitions, run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData,
};

const A: usize = 4;
/// Leaves `a,b,c,d` = 0..3; internals `P = 4`, `Q = 5`, root `R = 6`.
const N_ITERS: usize = 300;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Topo {
    AbCd,
    AcBd,
    AdBc,
}

impl Topo {
    fn edges(self) -> Vec<[u32; 2]> {
        // The partition of the four leaves into the two cherries; the backbone is always the same.
        let (l0, l1, r0, r1) = match self {
            Topo::AbCd => (0, 1, 2, 3),
            Topo::AcBd => (0, 2, 1, 3),
            Topo::AdBc => (0, 3, 1, 2),
        };
        vec![[l0, 4], [l1, 4], [r0, 5], [r1, 5], [4, 6], [5, 6]]
    }

    fn label(self) -> &'static str {
        match self {
            Topo::AbCd => "AB|CD",
            Topo::AcBd => "AC|BD",
            Topo::AdBc => "AD|BC",
        }
    }
}

/// The 4-leaf flat-likelihood DNA fixture, pinned at `t`.
fn data(t: Topo) -> HistoryData {
    let m: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
    let edges = t.edges();
    HistoryData {
        branch_length: edges.iter().map(|e| (e[0], e[1], 1.0)).collect(),
        pairwise: edges
            .iter()
            .map(|e| PairwiseData { lo: e[0], hi: e[1], pairs: m.clone() })
            .collect(),
        edges,
        seq_len: (0..7).map(|k| (k, 2)).collect(),
        // Every leaf carries `AC` — see the header on why the fixture is flat.
        seqs: (0..4).map(|i| (i as u32, vec![0u32, 1u32])).collect(),
    }
}

/// A canonical string for a 4-leaf unrooted topology.
fn topo_key(edges: &[[u32; 2]]) -> String {
    let mut bps: Vec<String> = calib_topo_bipartitions(edges).into_iter().collect();
    bps.sort();
    bps.join(";")
}

/// Weight cocktails, mirroring the reference's three modes.
fn cocktails() -> Vec<(&'static str, f64, f64, f64)> {
    vec![
        // (label, pruneGraft, pruneGraftAlign, alignSubtree)
        ("pruneGraft-only", 1.0, 0.0, 0.0),
        ("pruneGraftAlign-only", 0.0, 1.0, 0.0),
        ("mixed", 1.0, 1.0, 1.0),
    ]
}

fn run_chain(t: Topo, w_pg: f64, w_pga: f64, w_as: f64, seed: u32) -> (usize, usize) {
    let mut q = vec![0.0f64; A * A];
    for i in 0..A {
        for j in 0..A {
            // ⚠ NOT unit-rate-normalised, matching the reference's `setNegativeDiagonal()` on a
            //   flat 0.1 off-diagonal.  The absolute rate is irrelevant to a reachability question
            //   and normalising would silently change the fixture.
            q[i * A + j] = if i == j { -0.3 } else { 0.1 };
        }
    }
    let mut c = NativeRunConfig { ..Default::default() };
    c.lambda = 0.01;
    c.mu = 0.011;
    c.r = 0.5;
    c.seed = seed;
    c.n = N_ITERS;
    c.thinning = 1;
    c.scale_bound = 0.1;
    c.subtree_expansion_prob = 0.5;
    c.max_internal_seq_len_ratio = 2.0;
    c.band_width = f64::INFINITY;
    c.max_seq_length = f64::INFINITY;
    c.max_branch_length = f64::INFINITY;
    c.slide_reach = f64::INFINITY;
    c.bmtr_reach = f64::INFINITY;
    c.beta_power = 1.0;
    c.temperature_sub = 1.0;
    c.temperature_indel = 1.0;
    c.reattach_attach_beta = 0.1;
    c.w_prune_graft = w_pg;
    c.w_prune_graft_align = w_pga;
    c.w_align_subtree = w_as;
    c.record_trace = true;

    let d = data(t);
    let out = run_mcmc_native(&d, &q, &vec![0.25; A], c);

    let mut visited: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    visited.insert(topo_key(&d.edges));
    for h in &out.sampled_histories {
        visited.insert(topo_key(&h.edges));
    }
    let accepted = out.trace.iter().filter(|r| r.accepted).count();
    (visited.len(), accepted)
}

/// ⛔ THE KEY'S OWN DISCRIMINATION, asserted before anything rests on it.  If `topo_key` collapsed
/// the three topologies to one string, every chain below would be stuck at `visited.len() == 1`
/// and the failure would be read as a broken SAMPLER.  Three pinned starts, three distinct keys.
#[test]
fn the_three_pinned_starts_have_three_distinct_topology_keys() {
    let keys: std::collections::BTreeSet<String> =
        [Topo::AbCd, Topo::AcBd, Topo::AdBc].iter().map(|t| topo_key(&t.edges())).collect();
    assert_eq!(
        keys.len(),
        3,
        "the three 4-leaf topologies must key distinctly, got {keys:?}"
    );
    // ...and each key must be NON-EMPTY: an empty bipartition set would also be "distinct" only by
    // accident, and would make every chain's `visited` a set of one empty string.
    for k in &keys {
        assert!(!k.is_empty(), "a topology key is empty — the bipartition readout found nothing");
    }
}

#[test]
fn every_move_cocktail_reaches_all_three_topologies_from_every_start() {
    let mut failures: Vec<String> = Vec::new();
    let mut seed = 1u32;
    for (label, w_pg, w_pga, w_as) in cocktails() {
        for t in [Topo::AbCd, Topo::AcBd, Topo::AdBc] {
            seed = seed.wrapping_mul(31).wrapping_add(7);
            let (visited, accepted) = run_chain(t, w_pg, w_pga, w_as, seed);
            println!(
                "ergodicity: {label} from {} — visited {visited}/3 topologies, {accepted} accepts",
                t.label()
            );
            // ⛔ NON-VACUITY: a chain that accepted nothing would sit at its start forever, and
            //    "visited < 3" would then be reporting a dead chain rather than a disconnected
            //    move graph.  The two failures want different fixes, so they are reported apart.
            if accepted == 0 {
                failures.push(format!("{label} from {}: ZERO accepts", t.label()));
                continue;
            }
            if visited < 3 {
                failures.push(format!(
                    "{label} from {}: reached only {visited} of 3 topologies in {N_ITERS} iterations",
                    t.label()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
