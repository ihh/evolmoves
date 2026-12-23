//! `evolmoves simulate` — W5-1.
//!
//! ★ **A deterministic, in-repo, PROVENANCED generator of TKF92 histories.**
//!
//! # Why this exists
//!
//! Three things need it, which is why the plan sizes it S and calls it high-leverage:
//!   1. **W5-3** needs a GPU / large-alignment fixture, and a committed binary blob is the wrong
//!      shape for one — a generator reproduces it from a seed.
//!   2. `engine-simulator-parity` needs a SURFACE: the simulator is library-only today, so nothing
//!      exercises it from outside the crate.
//!   3. **W3.C's 33 fixtures have no generator at all.** They are committed files whose provenance is
//!      "someone made this once". A seeded generator turns a fixture into a REPRODUCIBLE QUESTION.
//!
//! ⛔ **This is a native-only ADDITION, not a port.** The TypeScript CLI has no `simulate` subcommand —
//! only `calibrate-weights --simulate`, which is a different thing (it simulates fixtures internally and
//! never writes them out). So there is no cross-tier parity to assert here and no TS oracle to match;
//! the contract is SELF-CONSISTENCY, which is what the gates assert. Saying that out loud matters,
//! because every sibling subcommand in this binary IS a port and a reader will assume this one is too.
//!
//! # The determinism contract
//!
//! Same `--seed` + same inputs ⇒ **byte-identical** output, on any machine, forever. That rests on
//! three things the crate already guarantees and which are gated elsewhere:
//!   * `MersenneTwister` is byte-compatible with the npm `mersennetwister` TS uses, so the draw stream
//!     is fixed;
//!   * the per-branch traversal follows `ordered_edges`, whose order is **normative** and frozen by
//!     `io::newick::ordered_edges_contract` (W2-5) — ⚠ it is NOT an incidental iteration order, and
//!     changing it silently re-bases every simulated history;
//!   * `simulate_history_capped` draws through the `detm` libm seam.

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Simulate { model, alphabet: alphabet_spec, newick, seed, max_seq_length, output, quiet } =
        cmd
    else {
        unreachable!()
    };
    use evolmoves::analysis::simulator::simulate_history_capped;
    use evolmoves::engine::history_to_stockholm;
    use evolmoves::io::load_model_dense_json;
    use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
    use evolmoves::numerics::rng::MersenneTwister;
    use evolmoves::tree::parse_branch;

    // Model resolution is the SAME two-branch shape as `calibrate-weights` / the `mcmc` A3 path, so
    // "what model do you get with no `-m`" has one authority rather than a third copy.
    // ⚠ `--alphabet` is IGNORED when `-m` names a file, whose own `alphabet` field wins.
    let (alphabet, q_flat, pi, lambda, mu, r) = match &model {
        Some(m) => {
            if !std::path::Path::new(m).exists() {
                eprintln!("Error: Model file not found: {m}");
                exit(1);
            }
            refuse_profile_mixture_dense_only(m, "-m", "simulate");
            let text = fs::read_to_string(m)
                .unwrap_or_else(|e| { eprintln!("Error: read model {m}: {e}"); exit(1) });
            load_model_dense_json(&text).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })
        }
        None => {
            let (a, q, pi, (l, mu_, r_)) = build_modelless_params(&alphabet_spec, None)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            if !quiet {
                eprintln!(
                    "No -m given: using the built-in model auto-picked for --alphabet {alphabet_spec} \
                     ({} states).",
                    a.len()
                );
            }
            (a, q, pi, l, mu_, r_)
        }
    };

    let newick_text = if std::path::Path::new(&newick).exists() {
        fs::read_to_string(&newick)
            .unwrap_or_else(|e| { eprintln!("Error: read newick {newick}: {e}"); exit(1) })
    } else {
        // A literal Newick string is accepted too — a generator is most useful inline, and the
        // alternative is forcing every caller through a temp file.
        newick.clone()
    };
    // Strip `[&key=value]` metadata the same way `init`/`posterior-predictive` do, so a tree
    // copied out of a dated/annotated run parses here too.
    let clean = strip_newick_metadata(newick_text.trim())
        .unwrap_or_else(|e| { eprintln!("Error: --newick: {e}"); exit(1) });
    let parsed = parse_newick(&clean);
    if parsed.ordered_edges.is_empty() {
        eprintln!(
            "Error: --newick parsed to a single node with no branches, so there is nothing to \
             simulate along.  Supply a tree with at least two taxa, e.g. '(A:0.1,B:0.2);'."
        );
        exit(1);
    }

    // ⛔ ROOT = the max node id, and that is a THEOREM of the numbering, not a convention: an internal
    //    node is numbered at its CLOSING paren, i.e. after all of its children, so a parent always
    //    outranks them and the root outranks everything (W2-5's `ordered_edges_contract`).  The
    //    equivalent statement is that `ordered_edges`'s i-th entry has child i, so the children are
    //    exactly `0..ordered_edges.len()` and the root is `ordered_edges.len()`.
    // ⚠ Asserted rather than assumed: the two derivations must agree, and if the numbering contract
    //    ever changed, a silently wrong root would produce a plausible history rooted in the wrong
    //    place — the worst available failure for a GENERATOR, since its output becomes a fixture.
    let root = (parsed.node_names.len() - 1) as evolmoves::tree::Node;
    if parsed.ordered_edges.len() + 1 != parsed.node_names.len() {
        eprintln!(
            "Error: internal inconsistency — {} nodes but {} ordered edges (expected nodes-1).  The \
             Newick numbering contract (`io::newick::ordered_edges_contract`) has changed; refusing \
             rather than simulating from an unverified root.",
            parsed.node_names.len(),
            parsed.ordered_edges.len()
        );
        exit(1);
    }

    let ordered_edges: Vec<[evolmoves::tree::Node; 2]> = parsed
        .ordered_edges
        .iter()
        .map(|&bk| { let (a, b) = parse_branch(bk); [a, b] })
        .collect();

    let mut rng = MersenneTwister::new(seed);
    // ⛔⛔ **`--max-seq-length` IS A REJECTION SAMPLER OVER THE WHOLE HISTORY, NOT A TRUNCATION — and the
    //    difference is large enough to mislead.** `simulate_history_capped` redraws the ENTIRE history
    //    until every node (leaf AND internal) is within the cap. So a cap BELOW the model's equilibrium
    //    length does not give you sequences "up to" the cap; it gives you whatever extreme short-tail
    //    draw happens to satisfy it. ✔ MEASURED on the modelless protein defaults: uncapped the leaves
    //    are ~23 residues, and `--max-seq-length 12` yields length **2** — not ~12.
    //    ⇒ to get sequences OF a target length, set the model's indel rates; the cap is a safety valve
    //    against a runaway draw, not a length control.
    //
    // ⛔ The library PANICS when the attempt budget is exhausted. A panic from a CLI path is exit 101
    //    plus a Rust backtrace note, which this binary's own discipline treats as a defect: a refusal
    //    must be a named message on stderr, because an exit code cannot say WHICH guard fired.
    //    ✔ MEASURED reachable — a high-indel model (λ=0.9, μ=0.95) on long branches with
    //    `--max-seq-length 1` exits 101 with `panicked at src/analysis/simulator.rs`.
    //    `catch_unwind` (not a re-implemented loop) keeps the rejection logic single-sourced in the
    //    library; this only changes how its failure is PRESENTED.
    // ⚠ The DEFAULT panic hook prints "panicked at …" BEFORE `catch_unwind` returns, so catching the
    //    unwind alone still leaves a crash-shaped line on stderr — and a reader (or a gate) greps for
    //    exactly that word.  Silence the hook for the duration, then restore it, so the refusal below is
    //    the ONLY thing printed.  ⛔ Restored unconditionally: swallowing panics globally would hide a
    //    real crash in any later code path.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let sim = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simulate_history_capped(
            &mut rng, &ordered_edges, &parsed.branch_lengths, root, lambda, mu, r, &q_flat, &pi,
            max_seq_length, 1000,
        )
    }));
    std::panic::set_hook(prev_hook);
    let data = match sim {
        Ok(d) => d,
        Err(_) => {
            eprintln!(
                "Error: simulate: rejection sampling for --max-seq-length {} gave up after 1000 \
whole-history redraws."
            , max_seq_length.map(|c| c.to_string()).unwrap_or_else(|| "<none>".into()));
            eprintln!(
                "  The cap is a REJECTION SAMPLER, not a truncation: every node must fall under it, so a \
cap below"
            );
            eprintln!(
                "  the model's equilibrium sequence length is satisfied only by an extreme draw and the \
acceptance"
            );
            eprintln!("  fraction collapses.");
            eprintln!(
                "  Raise --max-seq-length, shorten the tree's branches, or lower the model's indel rates \
(insrate/delrate)."
            );
            exit(1);
        }
    };

    // ★ Provenance travels WITH the fixture, in `#=GF` lines, because a generated fixture whose seed is
    //   only in someone's shell history is exactly as unprovenanced as the committed blobs this
    //   subcommand exists to replace.
    let gf: Vec<(String, String)> = vec![
        ("sim.seed".into(), seed.to_string()),
        ("sim.lambda".into(), format!("{lambda:?}")),
        ("sim.mu".into(), format!("{mu:?}")),
        ("sim.r".into(), format!("{r:?}")),
        ("sim.alphabet_size".into(), alphabet.len().to_string()),
        ("sim.newick".into(), newick_text.trim().to_string()),
    ];
    let sto = history_to_stockholm(&data, &alphabet, &parsed.node_names, '-', '*', &gf);
    match output {
        Some(path) => fs::write(&path, &sto)
            .unwrap_or_else(|e| { eprintln!("Error: write {path}: {e}"); exit(1) }),
        None => print!("{sto}"),
    }
}
