//! `evolmoves consensus-alignment`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::ConsensusAlignment { input, model, output, objective, method, gap_factor, match_prob_threshold, quiet } = cmd else { unreachable!() };
    use evolmoves::analysis::consensus_alignment::{decode_mea, fsa_consensus_from_trace, render_baliphy_map, Column};
    use evolmoves::engine::build_msa_columns;
    use evolmoves::io::{parse_stockholm_min, parse_tree_and_msa};
    use evolmoves::tree::Node;
    use rustc_hash::FxHashMap;
    // Existence checks — input FIRST, then model (TS order + messages).
    if !std::path::Path::new(&input).exists() {
        eprintln!("Error: Input trace not found: {input}");
        exit(1);
    }
    if !std::path::Path::new(&model).exists() {
        eprintln!("Error: Model file not found: {model}");
        exit(1);
    }
    let model_text = fs::read_to_string(&model)
        .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
    // ★ ALPHABET-ONLY consumer (the generator is discarded), so route through `model_file_alphabet`: a
    // C-mixture PROFILE-MIXTURE file keeps `subrate`/`rootprob` per class and the dense loader rejected it
    // for a top-level `subrate` that is per-class rather than missing — narrowing a configuration the TS
    // CLI runs (`loadModel` → `blockyRateMatrixFromJSON`).  Single-class files are unchanged.
    let alphabet = model_file_alphabet(&model, &model_text)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    let trace_text = fs::read_to_string(&input)
        .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
    let records = split_stockholm_records(&trace_text);
    if records.is_empty() {
        eprintln!("Error: no Stockholm records found in input");
        exit(1);
    }
    if !quiet {
        eprintln!("Loaded {} posterior samples", records.len());
    }
    // Per-record: parse the full tree+MSA history, then BuildMSA → columns.
    struct Sample {
        edges: Vec<[Node; 2]>,
        node_names: Vec<String>,
        seqs: Vec<(Node, Vec<u32>)>,
        columns: Vec<Column>,
    }
    let samples: Vec<Sample> = records.iter().map(|rec| {
        let (newick, rows) = parse_stockholm_min(rec).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
        let parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
        let columns: Vec<Column> = build_msa_columns(&parsed.history)
            .into_iter().map(|c| c.into_iter().collect()).collect();
        Sample { edges: parsed.history.edges, node_names: parsed.node_names, seqs: parsed.history.seqs, columns }
    }).collect();

    // Leaf (degree ≤ 1) detection + canonical per-NAME leaf id (index into the sorted leaf-name
    // list) — residues match across samples by leaf NAME, not node index (TS CLI relabel).
    let leaf_nodes_of = |edges: &[[Node; 2]]| -> Vec<Node> {
        let mut deg: FxHashMap<Node, u32> = FxHashMap::default();
        for e in edges {
            *deg.entry(e[0]).or_insert(0) += 1;
            *deg.entry(e[1]).or_insert(0) += 1;
        }
        let mut nodes: Vec<Node> = deg.iter().filter(|(_, &d)| d <= 1).map(|(&n, _)| n).collect();
        nodes.sort_unstable();
        nodes
    };
    let first = &samples[0];
    let name_of = |node_names: &[String], n: Node| -> String {
        node_names.get(n as usize).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("Node{n}"))
    };
    let mut leaf_names: Vec<String> = leaf_nodes_of(&first.edges)
        .iter().map(|&n| name_of(&first.node_names, n)).collect();
    leaf_names.sort();
    let mut canon_id: FxHashMap<String, usize> = FxHashMap::default();
    for (i, nm) in leaf_names.iter().enumerate() {
        canon_id.insert(nm.clone(), i);
    }
    // Residue sequence per canonical leaf id (from the first sample; identical across samples).
    let mut seq_of_canon: Vec<Option<Vec<u32>>> = vec![None; leaf_names.len()];
    {
        let seqmap: FxHashMap<Node, &Vec<u32>> = first.seqs.iter().map(|(n, s)| (*n, s)).collect();
        for &n in &leaf_nodes_of(&first.edges) {
            let nm = name_of(&first.node_names, n);
            if let Some(&cid) = canon_id.get(&nm) {
                if let Some(s) = seqmap.get(&n) {
                    seq_of_canon[cid] = Some((*s).clone());
                }
            }
        }
    }
    // Relabel each sample's columns to canonical leaf ids; drop empty columns.
    let relabel = |s: &Sample| -> Vec<Column> {
        let mut node2canon: FxHashMap<Node, usize> = FxHashMap::default();
        for &n in &leaf_nodes_of(&s.edges) {
            let nm = name_of(&s.node_names, n);
            if let Some(&cid) = canon_id.get(&nm) {
                node2canon.insert(n, cid);
            }
        }
        s.columns.iter().filter_map(|c| {
            let lc: Column = c.iter().filter_map(|&(n, p)| node2canon.get(&n).map(|&cid| (cid as Node, p))).collect();
            if lc.is_empty() { None } else { Some(lc) }
        }).collect()
    };
    let msas: Vec<Vec<Column>> = samples.iter().map(relabel).collect();

    let use_fsa = method == "fsa";
    let consensus = if use_fsa {
        let seq_lengths: Vec<usize> = (0..leaf_names.len())
            .map(|cid| seq_of_canon[cid].as_ref().map(|s| s.len()).unwrap_or(0)).collect();
        let r = fsa_consensus_from_trace(&msas, &seq_lengths, gap_factor.unwrap_or(1.0), match_prob_threshold.unwrap_or(0.01));
        if !quiet {
            eprintln!("Consensus (FSA-on-trace): {} columns over {} leaves", r.consensus.len(), leaf_names.len());
        }
        r
    } else {
        let obj: &'static str = if objective == "sps" { "sps" } else { "tcs" };
        let r = decode_mea(&msas, obj);
        if !quiet {
            eprintln!("Consensus: {} columns over {} leaves, MEA score = {:.4}", r.consensus.len(), leaf_names.len(), r.mea_score);
        }
        r
    };

    // Render consensus MSA as FASTA rows (one per leaf, by canonical id).
    let rows: Vec<(String, String)> = (0..leaf_names.len()).map(|cid| {
        let seq_idx = &seq_of_canon[cid];
        let mut seq = String::new();
        for col in &consensus.consensus {
            let p = col.iter().find(|&&(n, _)| n as usize == cid).map(|&(_, p)| p);
            match (p, seq_idx) {
                (Some(p), Some(si)) if p < si.len() => seq.push_str(&alphabet[si[p] as usize]),
                _ => seq.push('-'),
            }
        }
        (leaf_names[cid].clone(), seq)
    }).collect();
    let (fasta, tsv) = render_baliphy_map(&rows, &consensus.column_reliabilities);
    if let Some(prefix) = output {
        fs::write(format!("{prefix}.fasta"), &fasta)
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.fasta: {e}"); exit(1) });
        fs::write(format!("{prefix}.reliabilities.tsv"), &tsv)
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.reliabilities.tsv: {e}"); exit(1) });
        if !quiet {
            eprintln!("Wrote {prefix}.fasta and {prefix}.reliabilities.tsv");
        }
    } else {
        print!("{fasta}");
        if !quiet {
            eprint!("\n--- per-column reliabilities ---\n{tsv}");
        }
    }
}
