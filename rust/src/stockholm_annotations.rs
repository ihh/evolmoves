//! Stockholm `#=GF`/`#=GC`/`#=GS`/`#=GR` annotation decoding — native I/O layer (rust-port §I5 / #71).
//!
//! A FAITHFUL port of `ts/io/stockholm-annotations.ts decodeStockholmAnnotations`: line-by-line, each
//! line is tried as `#=GS seqname feature value` (value = trimmed remainder, may contain spaces), then
//! `#=GR seqname feature aligned`, then `#=GC feature aligned`, then `#=GF feature value` (the reserved
//! `NH` tree carrier is skipped).  Repeat `#=GF`/`#=GS` features space-JOIN; repeat `#=GC`/`#=GR` strings
//! CONCATENATE.  The two per-grain maps are keyed by content, so the parity gate compares them
//! order-insensitively (values match regardless because both sides fold lines in the same order).
//!
//! The TS regexes (`^#=GS\s+(\S+)\s+(\S+)\s+(.*)$`, `^#=GR\s+(\S+)\s+(\S+)\s+(\S+)\s*$`,
//! `^#=GC\s+(\S+)\s+(\S+)\s*$`, `^#=GF\s+(\S+)\s+(.*)$`) are hand-rolled (no `regex` dependency).

use rustc_hash::FxHashMap;

const RESERVED_GF_TREE_FEATURE: &str = "NH";

/// Decoded annotations.  `gf`/`gc`: feature → value.  `gs`/`gr`: seqname → feature → value.
#[derive(Default)]
pub struct StockholmAnnotations {
    pub gf: FxHashMap<String, String>,
    pub gc: FxHashMap<String, String>,
    pub gs: FxHashMap<String, FxHashMap<String, String>>,
    pub gr: FxHashMap<String, FxHashMap<String, String>>,
}

/// `line` after `tag`, iff `line` starts with `tag` FOLLOWED by whitespace (the `tag\s+`).
fn after_tag<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let r = line.strip_prefix(tag)?;
    if r.starts_with(|c: char| c.is_whitespace()) {
        Some(r)
    } else {
        None
    }
}

/// Skip leading whitespace, take the non-whitespace run as a token; return (token, rest-after-token).
/// token is "" iff the (ws-skipped) input is empty.
fn take_token(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    let end = s.find(|c: char| c.is_whitespace()).unwrap_or(s.len());
    (&s[..end], &s[end..])
}

pub fn decode_stockholm_annotations(text: &str) -> StockholmAnnotations {
    let mut ann = StockholmAnnotations::default();

    for raw_line in text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)) {
        // #=GS seqname feature value   (value = trimmed remainder; ≥1 ws required before it)
        if let Some(r) = after_tag(raw_line, "#=GS") {
            let (seqname, r1) = take_token(r);
            let (feature, r2) = take_token(r1);
            // regex needs `\s+(.*)$` after feature ⇒ r2 must be non-empty (begins with ws).
            if !seqname.is_empty() && !feature.is_empty() && !r2.is_empty() {
                let value = r2.trim();
                let by_feature = ann.gs.entry(seqname.to_string()).or_default();
                match by_feature.get(feature) {
                    Some(prior) => {
                        let joined = format!("{} {}", prior, value);
                        by_feature.insert(feature.to_string(), joined);
                    }
                    None => {
                        by_feature.insert(feature.to_string(), value.to_string());
                    }
                }
                continue;
            }
        }
        // #=GR seqname feature aligned   (exactly 3 tokens; `\s*$` ⇒ no 4th)
        if let Some(r) = after_tag(raw_line, "#=GR") {
            let (seqname, r1) = take_token(r);
            let (feature, r2) = take_token(r1);
            let (aligned, r3) = take_token(r2);
            if !seqname.is_empty() && !feature.is_empty() && !aligned.is_empty() && r3.trim().is_empty() {
                let by_feature = ann.gr.entry(seqname.to_string()).or_default();
                let entry = by_feature.entry(feature.to_string()).or_default();
                entry.push_str(aligned);
                continue;
            }
        }
        // #=GC feature aligned   (exactly 2 tokens)
        if let Some(r) = after_tag(raw_line, "#=GC") {
            let (feature, r1) = take_token(r);
            let (aligned, r2) = take_token(r1);
            if !feature.is_empty() && !aligned.is_empty() && r2.trim().is_empty() {
                let entry = ann.gc.entry(feature.to_string()).or_default();
                entry.push_str(aligned);
                continue;
            }
        }
        // #=GF feature value   (skip the reserved NH tree carrier)
        if let Some(r) = after_tag(raw_line, "#=GF") {
            let (feature, r1) = take_token(r);
            if !feature.is_empty() && !r1.is_empty() {
                if feature == RESERVED_GF_TREE_FEATURE {
                    continue;
                }
                let value = r1.trim();
                match ann.gf.get(feature) {
                    Some(prior) => {
                        let joined = format!("{} {}", prior, value);
                        ann.gf.insert(feature.to_string(), joined);
                    }
                    None => {
                        ann.gf.insert(feature.to_string(), value.to_string());
                    }
                }
                continue;
            }
        }
    }

    ann
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_grains() {
        let txt = "#=GF DE a description\n#=GS seqA DATE 2020.5\n#=GS seqA DEME london\n#=GC RF xxyy\n#=GR seqA SS ..,,\n#=GF NH (a,b);\n";
        let a = decode_stockholm_annotations(txt);
        assert_eq!(a.gf.get("DE").map(|s| s.as_str()), Some("a description"));
        assert!(a.gf.get("NH").is_none()); // reserved tree carrier skipped
        assert_eq!(a.gs.get("seqA").and_then(|m| m.get("DATE")).map(|s| s.as_str()), Some("2020.5"));
        assert_eq!(a.gs.get("seqA").and_then(|m| m.get("DEME")).map(|s| s.as_str()), Some("london"));
        assert_eq!(a.gc.get("RF").map(|s| s.as_str()), Some("xxyy"));
        assert_eq!(a.gr.get("seqA").and_then(|m| m.get("SS")).map(|s| s.as_str()), Some("..,,"));
    }

    #[test]
    fn repeat_features_join_and_concat() {
        // #=GF/#=GS repeats space-join; #=GC/#=GR repeats concatenate.
        let txt = "#=GF CC line one\n#=GF CC line two\n#=GC RF xx\n#=GC RF yy\n";
        let a = decode_stockholm_annotations(txt);
        assert_eq!(a.gf.get("CC").map(|s| s.as_str()), Some("line one line two"));
        assert_eq!(a.gc.get("RF").map(|s| s.as_str()), Some("xxyy"));
    }
}
