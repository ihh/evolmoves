//! Port of `ts/io/beast-xml.ts` — a minimal, dependency-free BEAST XML reader (the custom
//! recursive-descent tokeniser `parseXml` + `parseBeastXML`).  Faithful to the TS parser:
//! comments/PIs stripped first, the standard five entities decoded, `node.text` accumulated with
//! the TS rule (a pre-child text run is kept only if non-whitespace-trimmed; the final pre-close
//! run is kept unconditionally).  All maps are INSERTION-ORDERED (`Vec<(k,v)>`) to match TS `Map`
//! iteration byte-for-byte in the downstream sidecar serialization (import-A).
//!
//! import-B reuses this parser (the `models` + the raw `root` for `spec=` walking).

/// An ordered attribute list with TS `Map` semantics: `set` updates in place (keeping the first
/// position) or appends; `get` returns the (single) value for a key.
#[derive(Clone, Debug, Default)]
pub struct Attrs(pub Vec<(String, String)>);
impl Attrs {
    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }
    fn set(&mut self, k: String, v: String) {
        if let Some(e) = self.0.iter_mut().find(|(n, _)| *n == k) {
            e.1 = v;
        } else {
            self.0.push((k, v));
        }
    }
}

#[derive(Clone, Debug)]
pub struct XmlNode {
    pub tag: String,
    pub attrs: Attrs,
    pub text: String,
    pub children: Vec<XmlNode>,
}

#[derive(Clone, Debug)]
pub struct BeastTaxon {
    pub id: String,
    pub date: Option<f64>,
    /// per-taxon `<attr>`/trait annotations, INSERTION-ordered (keyed by name).
    pub attrs: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct BeastAlignment {
    pub id: String,
    pub data_type: String,
    /// taxon → aligned sequence, INSERTION-ordered (document order of `<sequence>`).
    pub rows: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct BeastModelFragment {
    pub kind: String,
    pub id: String,
    pub params: Vec<(String, Vec<f64>)>,
}

#[derive(Clone, Debug)]
pub struct ParsedBeastXml {
    pub taxa: Vec<BeastTaxon>,
    pub alignments: Vec<BeastAlignment>,
    pub newick_trees: Vec<String>,
    pub models: Vec<BeastModelFragment>,
    pub root: Option<XmlNode>,
    /// Tip-date values the importer could NOT read (the TS reference THROWS here; the native cannot,
    /// so `commands/import.rs` turns the first of these into a `die()` -- same CLI contract).
    pub date_errors: Vec<String>,
    /// Advisory notes about the tip-date timeline (e.g. backward ages were negated).
    pub date_notes: Vec<String>,
}

fn strip_comments(s: &str) -> String {
    // Remove `<!-- ... -->` then `<? ... ?>` (non-nesting, shortest-match — matches the TS regexes
    // `/<!--[\s\S]*?-->/g` and `/<\?[\s\S]*?\?>/g`).
    fn strip_pair(s: &str, open: &str, close: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut rest = s;
        while let Some(i) = rest.find(open) {
            out.push_str(&rest[..i]);
            let after = &rest[i + open.len()..];
            if let Some(j) = after.find(close) {
                rest = &after[j + close.len()..];
            } else {
                // no close — the TS regex would not match; keep the rest verbatim.
                out.push_str(&rest[i..]);
                return out;
            }
        }
        out.push_str(rest);
        out
    }
    let s = strip_pair(s, "<!--", "-->");
    strip_pair(&s, "<?", "?>")
}

fn decode_entities(t: &str) -> String {
    t.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == ':' || c == '-'
}

/// Port of the TS recursive-descent `parseXml`.  Operates on a `Vec<char>` (TS indexes by UTF-16
/// code unit; BEAST XML is ASCII in practice, so char indexing matches).
fn parse_xml(s: &str) -> Option<XmlNode> {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    let n = chars.len();

    fn skip_ws(chars: &[char], i: &mut usize) {
        while *i < chars.len() && chars[*i].is_whitespace() {
            *i += 1;
        }
    }
    fn read_name(chars: &[char], i: &mut usize) -> String {
        let mut buf = String::new();
        while *i < chars.len() && is_name_char(chars[*i]) {
            buf.push(chars[*i]);
            *i += 1;
        }
        buf
    }
    fn read_attrs(chars: &[char], i: &mut usize) -> (Attrs, bool) {
        let mut attrs = Attrs::default();
        let n = chars.len();
        loop {
            if *i >= n {
                return (attrs, false);
            }
            skip_ws(chars, i);
            if *i < n && chars[*i] == '/' && *i + 1 < n && chars[*i + 1] == '>' {
                *i += 2;
                return (attrs, true);
            }
            if *i < n && chars[*i] == '>' {
                *i += 1;
                return (attrs, false);
            }
            let name = read_name(chars, i);
            if name.is_empty() {
                *i += 1;
                continue;
            }
            skip_ws(chars, i);
            if *i >= n || chars[*i] != '=' {
                attrs.set(name, String::new());
                continue;
            }
            *i += 1;
            skip_ws(chars, i);
            let q = if *i < n { chars[*i] } else { '\0' };
            if q != '"' && q != '\'' {
                attrs.set(name, String::new());
                continue;
            }
            *i += 1;
            let mut val = String::new();
            while *i < n && chars[*i] != q {
                val.push(chars[*i]);
                *i += 1;
            }
            *i += 1;
            attrs.set(name, decode_entities(&val));
        }
    }
    fn read_node(chars: &[char], i: &mut usize) -> XmlNode {
        // caller guarantees chars[*i] == '<'
        *i += 1;
        let tag = read_name(chars, i);
        let (attrs, self_closing) = read_attrs(chars, i);
        let mut node = XmlNode { tag, attrs, text: String::new(), children: Vec::new() };
        if self_closing {
            return node;
        }
        let n = chars.len();
        let mut text_buf = String::new();
        while *i < n {
            if chars[*i] == '<' {
                if *i + 1 < n && chars[*i + 1] == '/' {
                    *i += 2;
                    read_name(chars, i);
                    while *i < n && chars[*i] != '>' {
                        *i += 1;
                    }
                    *i += 1;
                    node.text.push_str(&text_buf);
                    return node;
                }
                if !text_buf.trim().is_empty() {
                    node.text.push_str(&text_buf);
                }
                text_buf.clear();
                let child = read_node(chars, i);
                node.children.push(child);
            } else {
                text_buf.push(chars[*i]);
                *i += 1;
            }
        }
        node.text.push_str(&text_buf);
        node
    }

    skip_ws(&chars, &mut i);
    while i < n && chars[i] != '<' {
        i += 1;
    }
    if i >= n {
        return None;
    }
    Some(read_node(&chars, &mut i))
}

/// Recursively collect every node whose tag satisfies `pred`.
pub fn find_all<'a>(node: &'a XmlNode, pred: &dyn Fn(&str) -> bool, acc: &mut Vec<&'a XmlNode>) {
    if pred(&node.tag) {
        acc.push(node);
    }
    for c in &node.children {
        find_all(c, pred, acc);
    }
}

/// JS `parseFloat`: leading numeric prefix, else NaN.  (Matches the N5 `js_parse_float` convention.)
fn js_parse_float(s: &str) -> f64 {
    let t = s.trim_start();
    let bytes = t.as_bytes();
    let mut end = 0usize;
    let mut seen_dot = false;
    let mut seen_e = false;
    let mut seen_digit = false;
    while end < bytes.len() {
        let c = bytes[end] as char;
        if c.is_ascii_digit() {
            seen_digit = true;
            end += 1;
        } else if c == '+' || c == '-' {
            // sign allowed at start or right after an e/E
            if end == 0 || matches!(bytes[end - 1] as char, 'e' | 'E') {
                end += 1;
            } else {
                break;
            }
        } else if c == '.' && !seen_dot && !seen_e {
            seen_dot = true;
            end += 1;
        } else if (c == 'e' || c == 'E') && seen_digit && !seen_e {
            seen_e = true;
            end += 1;
        } else {
            break;
        }
    }
    if end == 0 {
        return f64::NAN;
    }
    t[..end].parse::<f64>().unwrap_or(f64::NAN)
}

/// Port of `parseModelFragment` — collect every nested `<parameter value=...>`, keyed by
/// `{path}/{id}` (parent-path-qualified, lower-cased kind).
fn parse_model_fragment(node: &XmlNode, kind: &str) -> BeastModelFragment {
    let mut params: Vec<(String, Vec<f64>)> = Vec::new();
    fn walk(n: &XmlNode, path: &str, params: &mut Vec<(String, Vec<f64>)>) {
        for c in &n.children {
            let here = if path.is_empty() { c.tag.clone() } else { format!("{path}/{}", c.tag) };
            if c.tag == "parameter" {
                let id = c.attrs.get("id").or_else(|| c.attrs.get("name")).unwrap_or(&c.tag).to_string();
                if let Some(value) = c.attrs.get("value") {
                    let vals: Vec<f64> = value.split_whitespace().map(js_parse_float).collect();
                    let key = format!("{path}/{id}");
                    // TS Map.set: update-in-place-or-append.
                    if let Some(e) = params.iter_mut().find(|(k, _)| *k == key) {
                        e.1 = vals;
                    } else {
                        params.push((key, vals));
                    }
                }
            }
            walk(c, &here, params);
        }
    }
    walk(node, &node.tag, &mut params);
    let id = node.attrs.get("id").unwrap_or(kind).to_string();
    BeastModelFragment { kind: kind.to_string(), id, params }
}

/// Port of `specLeaf`: the final dotted component of a BEAST2 `spec=` value, lower-cased.
pub fn spec_leaf(spec: Option<&str>) -> String {
    match spec {
        None | Some("") => String::new(),
        Some(s) => s.split('.').next_back().unwrap_or("").to_lowercase(),
    }
}

/// Port of `parseTraitSetValue`: `"A=x,B=y,"` → ordered [(A,x),(B,y)].
pub fn parse_trait_set_value(value: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for raw in value.split(',') {
        if let Some(eq) = raw.find('=') {
            let name = raw[..eq].trim().to_string();
            let v = raw[eq + 1..].trim().to_string();
            if !name.is_empty() {
                if let Some(e) = out.iter_mut().find(|(n, _)| *n == name) {
                    e.1 = v;
                } else {
                    out.push((name, v));
                }
            }
        }
    }
    out
}

fn tree_text_is_newick(t: &str) -> bool {
    // TS `/^\(.*\)\s*;?\s*$/` — starts '(', then the last ')' is followed only by optional ws + ';' + ws.
    let t2 = t;
    if !t2.starts_with('(') {
        return false;
    }
    // find the last ')'
    match t2.rfind(')') {
        None => false,
        Some(p) => {
            let tail = &t2[p + 1..];
            let tt = tail.trim();
            tt.is_empty() || tt == ";"
        }
    }
}

/// Port of `parseBeastXML`.
// ---------------------------------------------------------------------------------------------
// TIP-DATE PARSING (ported from `ts/io/beast-xml.ts` parseBeastDate / unitScale / applyDateFormat).
//
// WHY THIS EXISTS.  The native importer used to read every tip date with `js_parse_float`, a
// deliberate JS-`parseFloat` emulation that takes the leading numeric PREFIX.  On a BEAST calendar
// date that silently truncates: `2011-05-03` -> `2011`, discarding the within-year position that
// drives tip ages, clock calibration and the whole dated-tree prior, while still exiting 0 and
// writing a plausible, runnable `dates.tsv`.  The TypeScript reference documents the opposite
// contract in its own words -- "THROWS (never truncates) on an unparseable value" -- so this was a
// cross-tier divergence in the shipping binary, not a faithful port.  Fixed 2026-12-27 from the
// unmerged `fix/open-issues-2026-09` branch, whose TS half had reached `ts/io/beast-xml.ts` by
// another route while the native kept the pre-fix behaviour.
//
// The native cannot `throw`, and `parse_beast_xml` is infallible by signature (one caller plus the
// wasm layer depend on that).  So an unparseable date is collected into `ParsedBeastXml.date_errors`
// and `commands/import.rs` turns the first one into a `die()` -- same observable CLI contract as the
// TS throw: non-zero exit, no files written, the offending value named.
// ---------------------------------------------------------------------------------------------

/// Lowercase three-letter month prefixes, indexed 0..11 (mirrors the TS `MONTH_NAMES`).
const MONTH_NAMES: [&str; 12] =
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/// Context for one tip-date value (mirrors the TS `BeastDateContext`).
#[derive(Clone, Debug, Default)]
pub struct BeastDateContext {
    /// BEAST2 TraitSet `dateFormat` (Java SimpleDateFormat subset: `y`, `M`, `d` fields).
    pub date_format: Option<String>,
    /// `year(s)` (default) / `month(s)` / `day(s)` -- the unit of a NUMERIC value.
    pub units: Option<String>,
    /// True for `date-backward` traits / `direction="backwards"` dates: the value is an AGE
    /// before present, not a calendar date.
    pub backward: bool,
    /// Where the value came from, for error messages (e.g. `taxon 'A'`).
    pub where_: String,
}

/// `^\d{4}-\d{1,2}(?:-\d{1,2})?$` -- the TS `ISO_DATE_RE`, hand-written (no regex crate here).
fn matches_iso_date(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |from: usize, n: usize| -> bool {
        from + n <= b.len() && b[from..from + n].iter().all(|c| c.is_ascii_digit())
    };
    if !digits(0, 4) || b.len() < 7 || b[4] != b'-' {
        return false;
    }
    // month: 1 or 2 digits
    let m_len = if digits(5, 2) { 2 } else if digits(5, 1) { 1 } else { return false };
    let mut i = 5 + m_len;
    if i == b.len() {
        return true;
    }
    if b[i] != b'-' {
        return false;
    }
    i += 1;
    let d_len = if digits(i, 2) { 2 } else if digits(i, 1) { 1 } else { return false };
    i + d_len == b.len()
}

/// Scale factor converting a NUMERIC date value in `units` to years (mirrors the TS `unitScale`).
fn unit_scale(units: Option<&str>, where_: &str) -> Result<f64, String> {
    let u = units.unwrap_or("years").trim().to_lowercase();
    match u.as_str() {
        "" | "year" | "years" => Ok(1.0),
        "month" | "months" => Ok(1.0 / 12.0),
        "day" | "days" => Ok(1.0 / 365.25),
        _ => Err(format!(
            "BEAST import: unsupported date units '{}' for {} (expected years, months or days).",
            units.unwrap_or(""),
            where_
        )),
    }
}

/// Parse `raw` against a Java SimpleDateFormat-style pattern using only `y`/`M`/`d` fields
/// (e.g. `dd/MM/yyyy`, `yyyy-M-dd`, `d MMM yyyy`) into an ISO `YYYY[-MM[-DD]]` string.
/// Hand-written scanner in place of the TS regex build (no regex crate in this crate).
fn apply_date_format(raw: &str, fmt: &str, where_: &str) -> Result<String, String> {
    #[derive(PartialEq, Clone, Copy)]
    enum F {
        Y,
        M,
        Mmm,
        D,
    }
    // Build the field order and a matcher program in one pass over the pattern.
    enum Tok {
        Digits(usize, usize, F), // (min,max) digits -> field
        Alpha(F),
        Lit(String),
    }
    let fb: Vec<char> = fmt.chars().collect();
    let mut toks: Vec<Tok> = Vec::new();
    let mut i = 0usize;
    while i < fb.len() {
        let c = fb[i];
        let mut j = i;
        while j < fb.len() && fb[j] == c {
            j += 1;
        }
        let run = j - i;
        if c == 'y' {
            if run != 4 && run != 1 {
                return Err(format!(
                    "BEAST import: dateFormat '{fmt}' for {where_} uses a {run}-digit year; only 4-digit years are supported."
                ));
            }
            toks.push(Tok::Digits(4, 4, F::Y));
        } else if c == 'M' {
            if run >= 3 {
                toks.push(Tok::Alpha(F::Mmm));
            } else {
                toks.push(Tok::Digits(1, 2, F::M));
            }
        } else if c == 'd' {
            toks.push(Tok::Digits(1, 2, F::D));
        } else if c.is_ascii_alphabetic() {
            return Err(format!(
                "BEAST import: dateFormat '{fmt}' for {where_} uses the unsupported field '{c}' (only y, M, d are supported)."
            ));
        } else {
            toks.push(Tok::Lit(fb[i..j].iter().collect()));
        }
        i = j;
    }
    // Anchored left-to-right match. A `(\d{1,2})` run is greedy-then-backtrack in the regex the TS
    // builds; the only way a 2-digit read can strand the rest is when the next literal fails, so one
    // step of backtracking per variable field reproduces it.
    let rb: Vec<char> = raw.chars().collect();
    let mut pos = 0usize;
    let mut got: Vec<(F, String)> = Vec::new();
    for (k, t) in toks.iter().enumerate() {
        match t {
            Tok::Lit(l) => {
                let lc: Vec<char> = l.chars().collect();
                if pos + lc.len() > rb.len() || rb[pos..pos + lc.len()] != lc[..] {
                    return Err(format!(
                        "BEAST import: date '{raw}' for {where_} does not match dateFormat '{fmt}'."
                    ));
                }
                pos += lc.len();
            }
            Tok::Alpha(f) => {
                let st = pos;
                while pos < rb.len() && rb[pos].is_ascii_alphabetic() {
                    pos += 1;
                }
                if pos == st {
                    return Err(format!(
                        "BEAST import: date '{raw}' for {where_} does not match dateFormat '{fmt}'."
                    ));
                }
                got.push((*f, rb[st..pos].iter().collect()));
            }
            Tok::Digits(min, max, f) => {
                let st = pos;
                let mut take = 0usize;
                while take < *max && pos < rb.len() && rb[pos].is_ascii_digit() {
                    pos += 1;
                    take += 1;
                }
                if take < *min {
                    return Err(format!(
                        "BEAST import: date '{raw}' for {where_} does not match dateFormat '{fmt}'."
                    ));
                }
                // Backtrack one digit if the NEXT token is a literal that no longer lines up.
                if take > *min {
                    if let Some(Tok::Lit(l)) = toks.get(k + 1) {
                        let lc: Vec<char> = l.chars().collect();
                        let fits = pos + lc.len() <= rb.len() && rb[pos..pos + lc.len()] == lc[..];
                        if !fits {
                            pos -= 1;
                        }
                    }
                }
                got.push((*f, rb[st..pos].iter().collect()));
            }
        }
    }
    if pos != rb.len() {
        return Err(format!(
            "BEAST import: date '{raw}' for {where_} does not match dateFormat '{fmt}'."
        ));
    }
    let (mut y, mut mo, mut d) = (None::<String>, None::<String>, None::<String>);
    for (f, v) in got {
        match f {
            F::Y => y = Some(v),
            F::D => d = Some(v),
            F::M => mo = Some(v),
            F::Mmm => {
                let key: String = v.chars().take(3).collect::<String>().to_lowercase();
                match MONTH_NAMES.iter().position(|m| *m == key) {
                    Some(ix) => mo = Some((ix + 1).to_string()),
                    None => {
                        return Err(format!(
                            "BEAST import: unrecognised month name '{v}' in date '{raw}' for {where_}."
                        ))
                    }
                }
            }
        }
    }
    let y = match y {
        Some(v) => v,
        None => {
            return Err(format!(
                "BEAST import: dateFormat '{fmt}' for {where_} has no year field."
            ))
        }
    };
    if d.is_some() && mo.is_none() {
        return Err(format!(
            "BEAST import: dateFormat '{fmt}' for {where_} has a day but no month."
        ));
    }
    let mut parts = vec![y];
    if let Some(m) = mo {
        parts.push(m);
    }
    if let Some(dd) = d {
        parts.push(dd);
    }
    Ok(parts.join("-"))
}

/// Convert one BEAST tip-date value to a FORWARD decimal year.
///
///  - A numeric value is a decimal year (forward), or an AGE if `backward`; `units` rescales a
///    month/day-valued number to years.  A backward age `a` becomes `-a`.
///  - A calendar string (`2011-05-03`, `2011-05`, or anything matching the TraitSet `dateFormat`)
///    goes through the same calendar->decimal-year conversion as `--dates` sidecars
///    (`parse_sampling_date`), PRESERVING the within-year position.
///
/// Returns `Err` (never truncates) on an unparseable value, unsupported units / dateFormat, or a
/// calendar string on a backward (age) trait.
pub fn parse_beast_date(raw: &str, ctx: &BeastDateContext) -> Result<f64, String> {
    let s = raw.trim();
    let fmt = ctx.date_format.as_deref().map(|f| f.trim()).filter(|f| !f.is_empty());
    let numeric = crate::io::decimal_year::matches_decimal(s);
    let iso_like = matches_iso_date(s);
    // The TraitSet dateFormat is honoured when it matches the value.  A value it does NOT match
    // falls back to a plain number or an unambiguous ISO date (BEAUti often attaches a default
    // dateFormat to purely numeric dates); anything else is an error.
    let mut iso: Option<String> = None;
    if let Some(f) = fmt {
        if f.chars().any(|c| c == 'y' || c == 'M' || c == 'd') && !ctx.backward {
            match apply_date_format(s, f, &ctx.where_) {
                Ok(v) => iso = Some(v),
                Err(e) => {
                    if !numeric && !iso_like {
                        return Err(e);
                    }
                }
            }
        }
    }
    if iso.is_none() && numeric {
        let n = s.parse::<f64>().map_err(|_| {
            format!("BEAST import: cannot parse date '{raw}' for {}.", ctx.where_)
        })? * unit_scale(ctx.units.as_deref(), &ctx.where_)?;
        return Ok(if ctx.backward { -n } else { n });
    }
    if ctx.backward {
        return Err(format!(
            "BEAST import: date '{raw}' for {} is a calendar string on a backward (age-before-present) date trait; expected a number.",
            ctx.where_
        ));
    }
    let iso = iso.unwrap_or_else(|| s.to_string());
    match crate::io::decimal_year::parse_sampling_date(&iso) {
        Ok(v) => Ok(v),
        Err(e) => Err(format!(
            "BEAST import: cannot parse date '{raw}' for {}: {e}.",
            ctx.where_
        )),
    }
}

pub fn parse_beast_xml(s: &str) -> ParsedBeastXml {
    let cleaned = strip_comments(s);
    let root = match parse_xml(&cleaned) {
        Some(r) => r,
        None => {
            return ParsedBeastXml {
                taxa: Vec::new(),
                alignments: Vec::new(),
                newick_trees: Vec::new(),
                models: Vec::new(),
                root: None,
                date_errors: Vec::new(),
                date_notes: Vec::new(),
            }
        }
    };

    let mut taxa: Vec<BeastTaxon> = Vec::new();
    let mut date_errors: Vec<String> = Vec::new();
    let mut date_notes: Vec<String> = Vec::new();
    // Mirrors the TS `sawForward`/`sawBackward`: the two conventions cannot be combined into one
    // tip-date timeline, so a file mixing them is an error rather than a silent choice.
    let (mut saw_forward, mut saw_backward) = (false, false);
    // ensure_taxon: find-or-create (insertion-ordered), returns index.
    fn ensure_taxon(taxa: &mut Vec<BeastTaxon>, id: &str) -> usize {
        if let Some(idx) = taxa.iter().position(|t| t.id == id) {
            idx
        } else {
            taxa.push(BeastTaxon { id: id.to_string(), date: None, attrs: Vec::new() });
            taxa.len() - 1
        }
    }

    // ---- Taxa (<taxa><taxon> with <date>/<attr> children) ----
    let mut taxa_blocks: Vec<&XmlNode> = Vec::new();
    find_all(&root, &|t| t == "taxa", &mut taxa_blocks);
    for b in &taxa_blocks {
        for child in &b.children {
            if child.tag != "taxon" {
                continue;
            }
            let id = child.attrs.get("id").or_else(|| child.attrs.get("idref"));
            let id = match id {
                Some(x) if !x.is_empty() => x.to_string(),
                _ => continue,
            };
            let idx = ensure_taxon(&mut taxa, &id);
            for sub in &child.children {
                if sub.tag == "date" {
                    if let Some(v) = sub.attrs.get("value") {
                        let backward = sub
                            .attrs
                            .get("direction")
                            .map(|d| d.trim().to_lowercase().starts_with("back"))
                            .unwrap_or(false);
                        if backward {
                            saw_backward = true;
                        } else {
                            saw_forward = true;
                        }
                        let ctx = BeastDateContext {
                            date_format: None,
                            units: sub.attrs.get("units").map(|x| x.to_string()),
                            backward,
                            where_: format!("taxon '{id}'"),
                        };
                        match parse_beast_date(v, &ctx) {
                            Ok(n) => taxa[idx].date = Some(n),
                            Err(e) => date_errors.push(e),
                        }
                    }
                } else if sub.tag == "attr" {
                    if let Some(name) = sub.attrs.get("name") {
                        let name = name.to_string();
                        let val = sub.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| sub.text.trim().to_string());
                        if let Some(e) = taxa[idx].attrs.iter_mut().find(|(n, _)| *n == name) {
                            e.1 = val;
                        } else {
                            taxa[idx].attrs.push((name, val));
                        }
                    }
                }
            }
        }
    }

    // ---- Alignments (<alignment>/<data> with <sequence>) ----
    let mut aln_blocks: Vec<&XmlNode> = Vec::new();
    find_all(&root, &|t| t == "alignment" || t == "data", &mut aln_blocks);
    let mut alignments: Vec<BeastAlignment> = Vec::new();
    let mut seen_aln_ids: Vec<String> = Vec::new();
    for b in &aln_blocks {
        let seqs: Vec<&XmlNode> = b.children.iter().filter(|c| c.tag == "sequence").collect();
        if seqs.is_empty() {
            continue;
        }
        let id = b.attrs.get("id").unwrap_or("").to_string();
        if !id.is_empty() && seen_aln_ids.iter().any(|x| x == &id) {
            continue;
        }
        if !id.is_empty() {
            seen_aln_ids.push(id.clone());
        }
        let data_type = b.attrs.get("dataType").unwrap_or("").to_string();
        let mut rows: Vec<(String, String)> = Vec::new();
        for seq in &seqs {
            let mut taxon_ref = seq.attrs.get("taxon").unwrap_or("").to_string();
            for sub in &seq.children {
                if sub.tag == "taxon" {
                    if let Some(r) = sub.attrs.get("idref").or_else(|| sub.attrs.get("id")) {
                        taxon_ref = r.to_string();
                    }
                }
            }
            let raw_payload = seq.attrs.get("value").map(|x| x.to_string()).unwrap_or_else(|| seq.text.clone());
            let payload: String = raw_payload.chars().filter(|c| !c.is_whitespace()).collect();
            if !taxon_ref.is_empty() && !payload.is_empty() {
                // rows.set (update-or-append) + ensure the taxon exists.
                if let Some(e) = rows.iter_mut().find(|(n, _)| *n == taxon_ref) {
                    e.1 = payload;
                } else {
                    rows.push((taxon_ref.clone(), payload));
                }
                ensure_taxon(&mut taxa, &taxon_ref);
            }
        }
        alignments.push(BeastAlignment { id, data_type, rows });
    }

    // ---- BEAST2 trait sets (<trait traitname= value="A=x,B=y">) ----
    let mut trait_nodes: Vec<&XmlNode> = Vec::new();
    find_all(&root, &|t| t == "trait", &mut trait_nodes);
    // Collect (isDate, parsed-pairs) first to avoid borrow conflict with ensure_taxon.
    #[allow(clippy::type_complexity)]
    let trait_updates: Vec<(bool, String, String, bool, Option<String>, Option<String>, Vec<(String, String)>)> = trait_nodes
        .iter()
        .filter_map(|tr| {
            let value = tr.attrs.get("value")?;
            let traitname = tr.attrs.get("traitname").or_else(|| tr.attrs.get("name")).unwrap_or("").to_string();
            let id = tr.attrs.get("id").unwrap_or("").to_string();
            let is_date = traitname.to_lowercase().contains("date") || id.to_lowercase().contains("date");
            // BEAST2 TraitSet: `date` / `date-forward` = calendar dates; `date-backward` = ages
            // before present.  `dateFormat` / `units` say how to read each value.
            let backward = is_date && traitname.to_lowercase().contains("backward");
            let date_format = tr.attrs.get("dateFormat").map(|x| x.to_string());
            let units = tr.attrs.get("units").map(|x| x.to_string());
            Some((is_date, traitname, id, backward, date_format, units, parse_trait_set_value(value)))
        })
        .collect();
    for (is_date, traitname, id_for_where, backward, date_format, units, pairs) in trait_updates {
        if is_date {
            if backward {
                saw_backward = true;
            } else {
                saw_forward = true;
            }
        }
        for (name, v) in pairs {
            let idx = ensure_taxon(&mut taxa, &name);
            if is_date {
                let ctx = BeastDateContext {
                    date_format: date_format.clone(),
                    units: units.clone(),
                    backward,
                    where_: format!(
                        "taxon '{name}' (trait '{}')",
                        if traitname.is_empty() { &id_for_where } else { &traitname }
                    ),
                };
                match parse_beast_date(&v, &ctx) {
                    Ok(n) => taxa[idx].date = Some(n),
                    Err(e) => date_errors.push(e),
                }
            } else {
                let key = if traitname.is_empty() { "trait".to_string() } else { traitname.clone() };
                if let Some(e) = taxa[idx].attrs.iter_mut().find(|(n, _)| *n == key) {
                    e.1 = v;
                } else {
                    taxa[idx].attrs.push((key, v));
                }
            }
        }
    }

    // ---- Trees (<newick> text, or <tree>/<stateNode> newick attr / newick-shaped text) ----
    let mut newick_trees: Vec<String> = Vec::new();
    let mut newick_els: Vec<&XmlNode> = Vec::new();
    find_all(&root, &|t| t == "newick", &mut newick_els);
    for el in &newick_els {
        let t = el.text.trim();
        if !t.is_empty() {
            newick_trees.push(t.to_string());
        }
    }
    let mut tree_els: Vec<&XmlNode> = Vec::new();
    find_all(&root, &|t| t == "tree" || t == "stateNode", &mut tree_els);
    for el in &tree_els {
        if let Some(na) = el.attrs.get("newick") {
            if !na.trim().is_empty() {
                newick_trees.push(na.trim().to_string());
                continue;
            }
        }
        let t = el.text.trim();
        if tree_text_is_newick(t) {
            newick_trees.push(t.to_string());
        }
    }

    // ---- Model fragments (BEAST1 <HKYModel> etc.) ----
    let model_kinds = [
        "HKYModel", "GTRModel", "JCModel", "TN93Model", "WAGModel", "LGModel", "JTTModel", "yangCodonModel",
    ];
    let mut models: Vec<BeastModelFragment> = Vec::new();
    for k in model_kinds {
        let mut els: Vec<&XmlNode> = Vec::new();
        find_all(&root, &|t| t == k, &mut els);
        for el in &els {
            let kind = k.replace("Model", "").to_lowercase();
            models.push(parse_model_fragment(el, &kind));
        }
    }

    if saw_forward && saw_backward {
        date_errors.push(
            "BEAST import: the XML mixes forward dates and backward (age-before-present) dates; cannot combine them into one tip-date timeline."
                .to_string(),
        );
    }
    if saw_backward {
        date_notes.push("Tip dates are BACKWARD ages (before present); written to dates.tsv as negated values (-age) so relative tip ages are preserved (EvolMoves sets the most recent tip to age 0).".to_string());
    }
    ParsedBeastXml { taxa, alignments, newick_trees, models, root: Some(root), date_errors, date_notes }
}

#[cfg(test)]
mod beast_date_tests {
    use super::*;

    fn ctx(where_: &str) -> BeastDateContext {
        BeastDateContext { where_: where_.to_string(), ..Default::default() }
    }

    /// ★★ THE REGRESSION THIS FILE EXISTS TO STOP.  `js_parse_float` took the leading numeric
    /// PREFIX, so a BEAST calendar date `2011-05-03` silently became the integer year `2011` --
    /// discarding the within-year position that drives tip ages, clock calibration and the dated-tree
    /// prior, while still exiting 0 and writing a plausible `dates.tsv`.
    ///
    /// ⛔ EVERY expected value here is the TYPESCRIPT reference's own output, captured by running
    /// `parseBeastDate` from `ts/io/beast-xml.ts` -- NOT re-derived from the Rust implementation,
    /// which would be circular.  The reference documents the contract in its own words: "THROWS
    /// (never truncates)".
    #[test]
    fn an_iso_calendar_date_keeps_its_within_year_position_instead_of_truncating_to_the_year() {
        // The exact value the TS reference returns. The pre-fix native returned 2011.0 here.
        let got = parse_beast_date("2011-05-03", &ctx("taxon 'A'")).expect("should parse");
        assert_eq!(
            got, 2011.3342465753424,
            "a full ISO date must keep its within-year position; got {got}"
        );
        assert_ne!(got, 2011.0, "2011.0 is the TRUNCATION defect this test exists to catch");

        // Year-and-month, and the two forms that legitimately ARE whole/decimal years.
        assert_eq!(parse_beast_date("2011-05", &ctx("taxon 'A'")).unwrap(), 2011.3712328767124);
        assert_eq!(parse_beast_date("2011", &ctx("taxon 'A'")).unwrap(), 2011.0);
        assert_eq!(parse_beast_date("2011.5", &ctx("taxon 'A'")).unwrap(), 2011.5);
    }

    /// `units` rescales a NUMERIC value to years; the native had no units handling at all.
    #[test]
    fn numeric_units_are_rescaled_to_years() {
        let mut c = ctx("taxon 'A'");
        c.units = Some("months".to_string());
        assert_eq!(parse_beast_date("24", &c).unwrap(), 2.0);
        c.units = Some("days".to_string());
        assert_eq!(parse_beast_date("730.5", &c).unwrap(), 2.0);
        c.units = Some("fortnights".to_string());
        let e = parse_beast_date("5", &c).unwrap_err();
        assert_eq!(
            e,
            "BEAST import: unsupported date units 'fortnights' for taxon 'A' (expected years, months or days)."
        );
    }

    /// A `direction="backwards"` / `date-backward` value is an AGE before present, so it negates.
    #[test]
    fn a_backward_age_is_negated_and_refuses_a_calendar_string() {
        let mut c = ctx("taxon 'A'");
        c.backward = true;
        assert_eq!(parse_beast_date("5", &c).unwrap(), -5.0);
        let e = parse_beast_date("2011-05-03", &c).unwrap_err();
        assert_eq!(e, "BEAST import: date '2011-05-03' for taxon 'A' is a calendar string on a backward (age-before-present) date trait; expected a number.");
    }

    /// A TraitSet `dateFormat` is honoured, including three-letter month names.
    #[test]
    fn a_traitset_date_format_is_applied_including_month_names() {
        let mut c = ctx("taxon 'A'");
        c.date_format = Some("dd/MM/yyyy".to_string());
        assert_eq!(parse_beast_date("03/05/2011", &c).unwrap(), 2011.3342465753424);
        c.date_format = Some("d MMM yyyy".to_string());
        assert_eq!(parse_beast_date("3 May 2011", &c).unwrap(), 2011.3342465753424);
        // A dateFormat the value does NOT match falls back to a plain number / ISO date (BEAUti
        // attaches a default dateFormat to purely numeric dates), but anything else is an error.
        c.date_format = Some("dd/MM/yyyy".to_string());
        assert_eq!(parse_beast_date("2011.5", &c).unwrap(), 2011.5);
        assert!(parse_beast_date("not-a-date", &c).is_err());
    }

    /// ⛔ An unreadable value is an ERROR, never a truncation and never a silently-dropped date.
    /// Both messages are the TS reference's, verbatim.
    #[test]
    fn an_unreadable_date_is_an_error_with_the_references_message() {
        assert_eq!(
            parse_beast_date("2011-13-03", &ctx("taxon 'A'")).unwrap_err(),
            "BEAST import: cannot parse date '2011-13-03' for taxon 'A': month 13 out of range 1\u{2013}12."
        );
        assert_eq!(
            parse_beast_date("abc", &ctx("taxon 'A'")).unwrap_err(),
            "BEAST import: cannot parse date 'abc' for taxon 'A': 'abc' is neither a decimal year nor a YYYY[-MM[-DD]] calendar date."
        );
    }

    /// End-to-end through `parse_beast_xml`: a BEAST1 `<date>` reaches the new parser, and a bad
    /// value lands in `date_errors` (which `commands/import.rs` turns into a `die()`) rather than
    /// being truncated into a plausible-looking tip age.
    #[test]
    fn parse_beast_xml_routes_tip_dates_through_the_parser_and_collects_failures() {
        let good = r#"<beast><taxa id="taxa"><taxon id="A"><date value="2011-05-03"/></taxon></taxa></beast>"#;
        let p = parse_beast_xml(good);
        assert!(p.date_errors.is_empty(), "unexpected errors: {:?}", p.date_errors);
        assert_eq!(p.taxa.len(), 1);
        assert_eq!(p.taxa[0].date, Some(2011.3342465753424));

        let bad = r#"<beast><taxa id="taxa"><taxon id="A"><date value="2011-13-03"/></taxon></taxa></beast>"#;
        let p = parse_beast_xml(bad);
        assert_eq!(p.date_errors.len(), 1, "a bad date must be reported, not truncated");
        assert!(p.date_errors[0].contains("2011-13-03"), "{}", p.date_errors[0]);
        assert_eq!(p.taxa[0].date, None, "a failed date must not be stored");
    }

    /// The two date CONVENTIONS cannot be combined into one timeline, so a file carrying both is an
    /// error; a purely backward file is fine but earns an advisory note.
    #[test]
    fn mixing_forward_and_backward_dates_is_refused_and_backward_alone_earns_a_note() {
        let mixed = r#"<beast><taxa id="taxa">
            <taxon id="A"><date value="2011.5"/></taxon>
            <taxon id="B"><date value="5" direction="backwards"/></taxon>
        </taxa></beast>"#;
        let p = parse_beast_xml(mixed);
        assert!(
            p.date_errors.iter().any(|e| e.contains("mixes forward dates and backward")),
            "expected the mixing guard to fire; got {:?}",
            p.date_errors
        );

        let back = r#"<beast><taxa id="taxa"><taxon id="B"><date value="5" direction="backwards"/></taxon></taxa></beast>"#;
        let p = parse_beast_xml(back);
        assert!(p.date_errors.is_empty(), "{:?}", p.date_errors);
        assert_eq!(p.taxa[0].date, Some(-5.0), "a backward age is negated");
        assert_eq!(p.date_notes.len(), 1, "a backward timeline must be announced");
        assert!(p.date_notes[0].contains("BACKWARD ages"), "{}", p.date_notes[0]);
    }
}
