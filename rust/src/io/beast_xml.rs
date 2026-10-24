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
            }
        }
    };

    let mut taxa: Vec<BeastTaxon> = Vec::new();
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
                        taxa[idx].date = Some(js_parse_float(v));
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
    let trait_updates: Vec<(bool, String, Vec<(String, String)>)> = trait_nodes
        .iter()
        .filter_map(|tr| {
            let value = tr.attrs.get("value")?;
            let traitname = tr.attrs.get("traitname").or_else(|| tr.attrs.get("name")).unwrap_or("").to_string();
            let id = tr.attrs.get("id").unwrap_or("").to_string();
            let is_date = traitname.to_lowercase().contains("date") || id.to_lowercase().contains("date");
            Some((is_date, traitname, parse_trait_set_value(value)))
        })
        .collect();
    for (is_date, traitname, pairs) in trait_updates {
        for (name, v) in pairs {
            let idx = ensure_taxon(&mut taxa, &name);
            if is_date {
                let n = js_parse_float(&v);
                if !n.is_nan() {
                    taxa[idx].date = Some(n);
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

    ParsedBeastXml { taxa, alignments, newick_trees, models, root: Some(root) }
}
