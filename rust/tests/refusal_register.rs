//! ★ **I10 — the refusal taxonomy, in Rust: every refusal the native binary can emit, with a
//! disposition.**
//!
//! This is the **D11** artifact, and D11 is owner decision **D-C** (2026-11-22): *"Again, same
//! answer. Yes it's a big task but we need to do it. **No capability losses.**"*  Under that
//! directive the register's job is not to DESCRIBE each refusal but to **prove none is absent**: a
//! refusal added later with no disposition is exactly how a capability loss enters without anybody
//! deciding to accept one.
//!
//! ## ⛔ Why it had to move here
//! The register was `ts/refusal-register.ts` — **TypeScript describing Rust**.  D-C's only
//! instrument therefore **died with the reference**, and the abstraction-parity audit's slice D
//! named that as the gap: *"Rust has zero refusal classification."*  Nothing about the artifact is
//! cross-tier: both the rows and the population they are checked against are facts about
//! `src/bin/evolmoves/`, so the register belongs in the crate it describes, where the census runs
//! in the same build as the code it guards.
//!
//! ## ⛔ The population is DERIVED FROM THE SOURCE, and it is WIDER than the TypeScript's
//! The reference register scanned **one idiom** — `util::die()`, the single fatal-exit function —
//! and its own plan row (W10-5b) recorded the measured consequence: **94 further
//! `eprintln!(…); exit(1)` refusals were outside its population, i.e. it covered 72.6 % of the
//! refusal surface**, and that uncovered set contains **at least one DECLARED CAPABILITY
//! NARROWING** (`init`'s *"codon/multi-char-alphabet init is DEFERRED-BY-NAME"*).  A register
//! blind to a declared narrowing is the one failure D-C cannot tolerate, so [`extract_refusals`]
//! covers BOTH idioms and the rows below classify all of them.
//!
//! ## ⛔ There is no `PermanentNarrowing` variant, BY CONSTRUCTION
//! D-C leaves that column **empty by directive**: an entry there is a request for an explicit owner
//! EXCEPTION, not a disposition an executor may take.  So [`RefusalClass`] simply **has no such
//! variant** — and in Rust that is strictly stronger than the reference's union type: adding one is
//! a visible edit to an enum in a reviewed diff AND every `match` in this file stops compiling
//! until it is handled.
//!
//! ## ⚠ Two declared differences from the reference register, both deliberate
//! 1. **No `lines` field.**  The reference carried one, documented *"reported for navigation only —
//!    the KEY is `file + message`, because line numbers shift"*.  A field that is stale by
//!    construction and load-bearing for nothing is noise; the census reports LIVE line numbers when
//!    a check fails, which is the moment a reader wants them.
//! 2. **The scan is CODE-AWARE and PRODUCTION-ONLY.**  The reference read raw source, so a `die(`
//!    inside a comment or a string literal would have entered its population, and so would one
//!    inside a `#[cfg(test)]` module.  ✔ MEASURED: neither occurs in the bin crate today, so this
//!    is a latent defect in the reference rather than a live divergence — but it stops being latent
//!    the moment THIS file exists, because a register row's `message` field is a string literal
//!    full of refusal text.  ⇒ truncating every file at its first `#[cfg(test)]` is what makes this
//!    module's own rows unscrapeable, and it needs no by-name exception: the first item in this
//!    file is itself `#[cfg(test)]`, so the uniform rule covers it.

#[cfg(test)]
pub(crate) mod extract {
    //! The population: every refusal site the native binary can reach, derived from its own source.
    //!
    //! ⛔ **Two idioms, because the binary has two.**  `util::die(msg)` is the single fatal-exit
    //! function and carries its message as its argument; the subcommands written before it instead
    //! write `eprintln!("Error: …"); exit(1)`, and the message is the text the *enclosing block*
    //! prints on the way out.  A scan for one idiom is a register that covers part of the surface
    //! while reading as if it covered all of it.

    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// One refusal site: where it is, and the message text that identifies it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Refusal {
        /// Path relative to the native-binary directory.
        pub(crate) file: String,
        /// 1-indexed line of the exit token — for navigation, NEVER the key.
        pub(crate) line: usize,
        /// Which idiom reached the exit.
        pub(crate) idiom: Idiom,
        /// The user-visible message, string literals concatenated and whitespace-normalised.
        pub(crate) message: String,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) enum Idiom {
        /// `util::die(msg)` — the message is the call's own argument.
        Die,
        /// `eprintln!(…); exit(1)` — the message is the enclosing block's stderr output.
        EprintlnExit,
    }

    /// The register's key for a site.
    ///
    /// ⚠ Two sites in the SAME file with the SAME message collapse to one key.  That is correct for
    /// a register of CAPABILITIES — two code paths refusing the same thing in the same words are one
    /// decision — and the census reports the collapse so it is visible rather than assumed.
    pub(crate) fn key(r: &Refusal) -> String {
        format!("{} {}", r.file, r.message)
    }

    /// The directory holding the native binary's sources: the whole refusal population lives under it.
    pub(crate) fn native_bin_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/evolmoves")
    }

    /// Every `.rs` file under `dir`, relative to it, in a stable (sorted-at-every-level) order.
    ///
    /// ⛔ A WALK, not a hand-written list: the gap slice D names is that **15 of 18 Rust guard
    /// modules `include_str!` a hand-written file list**, so a new file is invisible to the guard —
    /// the drift class the guards exist to close, reintroduced inside the guards.  A register whose
    /// population could miss a whole file cannot discharge D-C.
    pub(crate) fn rust_files_under(dir: &Path) -> Vec<String> {
        fn walk(root: &Path, rel: &str, out: &mut Vec<String>) {
            let abs = if rel.is_empty() { root.to_path_buf() } else { root.join(rel) };
            let mut entries: Vec<_> = std::fs::read_dir(&abs)
                .unwrap_or_else(|e| panic!("refusal census: read_dir {}: {e}", abs.display()))
                .map(|e| e.expect("refusal census: dir entry"))
                .collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let name = e.file_name().to_string_lossy().into_owned();
                let child = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
                if e.file_type().expect("refusal census: file type").is_dir() {
                    walk(root, &child, out);
                } else if name.ends_with(".rs") {
                    out.push(child);
                }
            }
        }
        let mut out = Vec::new();
        walk(dir, "", &mut out);
        out
    }

    /// A byte-wise classification of the source: which bytes are CODE, and where the string
    /// literals' contents are.
    ///
    /// ⛔ Code-awareness is not fastidiousness here, it is required by the backward block scan.
    /// This crate's sources are heavily doc-commented and those comments are full of braces, quotes
    /// and apostrophes; a brace counter that does not skip them walks out of the block it is in and
    /// attaches a refusal's message to unrelated code.
    pub(crate) struct Lexed {
        /// `true` where the byte is code (not inside a comment or a literal).
        pub(crate) is_code: Vec<bool>,
        /// `(start, end)` byte ranges of string-literal CONTENT, in source order.
        pub(crate) literals: Vec<(usize, usize)>,
        /// Byte offset of the innermost enclosing `{` for each byte, or `usize::MAX` at top level.
        pub(crate) block_open: Vec<usize>,
    }

    /// Lex `src` far enough to know code from not-code, and to track brace nesting.
    ///
    /// Handles line comments, block comments (nested, as Rust allows), plain and raw string
    /// literals, and char literals — the last distinguished from a lifetime by the fact that a
    /// lifetime has no closing quote within the token.
    pub(crate) fn lex(src: &str) -> Lexed {
        let b = src.as_bytes();
        let n = b.len();
        let mut is_code = vec![false; n];
        let mut literals = Vec::new();
        let mut block_open = vec![usize::MAX; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < n {
            // Line comment.
            if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
                while i < n && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            // Block comment, nesting.
            if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                let mut depth = 1usize;
                i += 2;
                while i < n && depth > 0 {
                    if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            // Raw string: r"…", r#"…"#, br#"…"#.
            let raw_start = {
                let mut j = i;
                if j < n && b[j] == b'b' {
                    j += 1;
                }
                if j < n && b[j] == b'r' {
                    j += 1;
                    let mut hashes = 0usize;
                    while j < n && b[j] == b'#' {
                        hashes += 1;
                        j += 1;
                    }
                    if j < n && b[j] == b'"' {
                        Some((j + 1, hashes))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((content_start, hashes)) = raw_start {
                let mut j = content_start;
                loop {
                    if j >= n {
                        break;
                    }
                    if b[j] == b'"' {
                        let mut k = j + 1;
                        let mut seen = 0usize;
                        while k < n && seen < hashes && b[k] == b'#' {
                            seen += 1;
                            k += 1;
                        }
                        if seen == hashes {
                            literals.push((content_start, j));
                            i = k;
                            break;
                        }
                    }
                    j += 1;
                }
                if j >= n {
                    i = n;
                }
                continue;
            }
            // Plain string literal.
            if b[i] == b'"' {
                let content_start = i + 1;
                let mut j = content_start;
                let mut esc = false;
                while j < n {
                    if esc {
                        esc = false;
                    } else if b[j] == b'\\' {
                        esc = true;
                    } else if b[j] == b'"' {
                        break;
                    }
                    j += 1;
                }
                literals.push((content_start, j.min(n)));
                i = (j + 1).min(n);
                continue;
            }
            // Char literal vs lifetime: `'a'` / `'\n'` close within a few bytes; `'a,` does not.
            //
            // ⚠ A DECLARED IMPRECISION, with the evidence that it is inert here.  Two lifetimes inside
            //    the 12-byte window (`Row<'a, 'b>`) make the scan read `'a, '` as a char literal and mark
            //    those bytes non-code.  It can only matter if a brace or an `exit(1)`/`die(` token falls
            //    inside such a span, which needs a quote pair straddling it within 12 bytes.
            // ✔ MEASURED inert on this source, two ways: the `die()` population matches the reference
            //    extractor's EXACTLY apart from the four comment phantoms it was scraping, and the
            //    `exit(1)` count reconciles with a raw `grep -c` (95, minus `die`'s own definition, = 94).
            //    ⇒ if either reconciliation ever stops holding, suspect this branch first.
            if b[i] == b'\'' {
                let mut j = i + 1;
                let mut esc = false;
                let mut closed = None;
                while j < n && j < i + 12 {
                    if esc {
                        esc = false;
                    } else if b[j] == b'\\' {
                        esc = true;
                    } else if b[j] == b'\'' {
                        closed = Some(j);
                        break;
                    } else if b[j] == b'\n' {
                        break;
                    }
                    j += 1;
                }
                if let Some(end) = closed {
                    i = end + 1;
                    continue;
                }
                // A lifetime: the quote itself is code, fall through.
            }
            is_code[i] = true;
            if b[i] == b'{' {
                block_open[i] = *stack.last().unwrap_or(&usize::MAX);
                stack.push(i);
                i += 1;
                continue;
            }
            if b[i] == b'}' {
                stack.pop();
            }
            block_open[i] = *stack.last().unwrap_or(&usize::MAX);
            i += 1;
        }
        Lexed { is_code, literals, block_open }
    }

    /// Everything above the first `#[cfg(test)]`: the code the shipped binary can actually run.
    ///
    /// ⛔ Recorded as a repo-wide rule after a scraper matched its own synthetic fixture and reported
    /// a NEGATIVE CONTROL as a production defect — three times in this estate.  It is also what makes
    /// THIS file's rows unscrapeable, with no by-name exception.
    pub(crate) fn production_src(src: &str) -> &str {
        let b = src.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = src[from..].find("#[cfg(test)]") {
            let at = from + rel;
            // ⛔⛔ A `#[cfg(test)] mod foo;` DECLARATION is not a test module's body — it points at
            //    ANOTHER FILE, and everything below it here is still production.  ✔ MEASURED the hard
            //    way: adding `#[cfg(test)] mod refusals;` near the top of `main.rs` cut the file above
            //    its own three global-flag refusals, which then vanished from the population — and the
            //    census passed, because the register had been built from the same truncated read.
            //    Caught only by reconciling the extractor's count against a raw `grep -c 'exit(1)'`.
            //    ⇒ SECOND instance in this estate of the production-only rule hiding exactly what the
            //    increment that introduced it was adding (I7a hid its own five impls the same way).
            let rest = src[at + "#[cfg(test)]".len()..].trim_start();
            let is_decl = rest
                .strip_prefix("pub(crate) ")
                .or_else(|| rest.strip_prefix("pub "))
                .unwrap_or(rest)
                .strip_prefix("mod ")
                .map(|r| {
                    let name_end = r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len());
                    r[name_end..].trim_start().starts_with(';')
                })
                .unwrap_or(false);
            if !is_decl {
                return &src[..at];
            }
            from = at + 1;
            let _ = b;
        }
        src
    }

    /// The index just past the `)` closing a call whose argument list starts at `from`.
    fn end_of_call(src: &str, lex: &Lexed, from: usize) -> usize {
        let b = src.as_bytes();
        let mut depth = 1usize;
        let mut i = from;
        while i < b.len() && depth > 0 {
            if lex.is_code[i] {
                if b[i] == b'(' {
                    depth += 1;
                } else if b[i] == b')' {
                    depth -= 1;
                }
            }
            i += 1;
        }
        i
    }

    /// The string literals inside `[start, end)`, concatenated and whitespace-normalised.
    ///
    /// ★ Concatenating ALL of them (not just the first) is what turns a multi-line `format!` with
    /// `\` continuations into one readable sentence — the form a register row can be read against.
    /// ⚠ Interpolation holes (`{e}`, `{path}`) survive verbatim: they are part of what distinguishes
    /// one site from another, and a message that is ONLY holes correctly yields `""`, which the
    /// register classifies as error propagation rather than silently dropping.
    fn literals_in(src: &str, lex: &Lexed, start: usize, end: usize) -> String {
        let mut parts: Vec<String> = Vec::new();
        for &(ls, le) in &lex.literals {
            if ls >= start && le <= end {
                parts.push(unescape(&src[ls..le]));
            }
        }
        parts.join(" ").split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Drop the backslash from an escape, keeping the character a user sees; a backslash before a
    /// newline is a Rust string continuation and contributes nothing.
    fn unescape(lit: &str) -> String {
        let mut out = String::with_capacity(lit.len());
        let mut esc = false;
        for c in lit.chars() {
            if esc {
                if c != '\n' {
                    out.push(c);
                }
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else {
                out.push(c);
            }
        }
        out
    }

    /// Byte offsets of every code occurrence of `needle` in `src`.
    fn code_occurrences(src: &str, lex: &Lexed, needle: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut from = 0usize;
        while let Some(rel) = src[from..].find(needle) {
            let at = from + rel;
            if (at..at + needle.len()).all(|k| lex.is_code[k]) {
                out.push(at);
            }
            from = at + 1;
        }
        out
    }


    /// The name of the function whose body encloses `at`, if the scan can see one.
    ///
    /// ⛔ Used for ONE exclusion, and it is the mirror of the `die(` scan's `fn die(` skip:
    /// `util::die` is the fatal-exit IMPLEMENTATION, so its own `exit(1)` is not a refusal — every
    /// `die()` CALL is already a site.  Counting it would re-enter the whole `die` population under
    /// the other idiom, as one phantom row with the wrapper's prefix for a message.
    fn enclosing_fn_name(src: &str, lex: &Lexed, at: usize) -> Option<String> {
        let b = src.as_bytes();
        let mut best: Option<String> = None;
        for f in code_occurrences(src, lex, "fn ") {
            if f >= at {
                break;
            }
            let mut j = f + 3;
            while j < b.len() && (b[j] as char).is_whitespace() {
                j += 1;
            }
            let start = j;
            while j < b.len() && ((b[j] as char).is_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j > start {
                best = Some(src[start..j].to_string());
            }
        }
        best
    }

    /// 1-indexed line of a byte offset.
    fn line_of(src: &str, at: usize) -> usize {
        src[..at].matches('\n').count() + 1
    }

    /// Every refusal site in one file's production source.
    pub(crate) fn refusals_in(file: &str, src_full: &str) -> Vec<Refusal> {
        let src = production_src(src_full);
        let lex = lex(src);
        let mut out = Vec::new();

        // ── Idiom 1: `die(...)`, the message being the call's own argument.
        for at in code_occurrences(src, &lex, "die(") {
            // Exclude `die`'s own definition, and any identifier merely ending in `die`
            // (`maybe_die(`), by looking at the character before the call.
            //
            // ⛔⛔ IT MUST BE THE LAST **CODE** CHARACTER, NOT THE LAST CHARACTER OF THE RAW SOURCE.
            //    A COMMENT directly above a `die(` ordinarily ends in a word character, so
            //    `src[..at].trim_end()` lands on the comment's last LETTER, the guard reads it as an
            //    identifier, and the refusal is SILENTLY SKIPPED — no row demanded, no count moved,
            //    nothing red.  That is the one failure mode an "every refusal has a row" census must
            //    not have, since D-C rests on it.
            //
            //    ✔ MEASURED when it bit (2026-12-24): a `// the reference's own wording, verbatim`
            //    line above a real `--leaf-annotations` refusal hid that refusal entirely, and the
            //    tell was arithmetic — three new `die()` sites, the census reported two.  ✔ A scan
            //    of all 268 production `die(` sites found EXACTLY ONE affected (the one that exposed
            //    it), so the defect was LATENT rather than live; it is fixed here anyway, because a
            //    comment above a refusal is the most natural thing in this source to write.
            //
            //    ⚠ `fn die(`'s own definition is still excluded by the SAME test: the last code
            //    character before it is the `n` of `fn`.
            let last_code = src[..at]
                .char_indices()
                .rev()
                .find(|&(i, c)| lex.is_code[i] && !c.is_whitespace())
                .map(|(_, c)| c);
            if last_code.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                continue;
            }
            let body_start = at + "die(".len();
            let end = end_of_call(src, &lex, body_start);
            out.push(Refusal {
                file: file.to_string(),
                line: line_of(src, at),
                idiom: Idiom::Die,
                message: literals_in(src, &lex, body_start, end - 1),
            });
        }

        // ── Idiom 2: `exit(1)`, the message being the enclosing block's stderr output.
        //
        // ⛔ The message is NOT "the nearest preceding `eprintln!`".  ✔ MEASURED, that rule is wrong
        //    in both directions on this source: `capabilities.rs` prints the error and THEN a
        //    "Known commands:" continuation, so the nearest one is the continuation; `import.rs`
        //    prints a header and then two `for` LOOPS of detail, so the nearest preceding STATEMENT
        //    is not an `eprintln!` at all; and `init.rs`'s `if !quiet { eprintln!("Parsing input
        //    FASTA..."); }` sits a few lines above an unrelated exit.  The enclosing BLOCK is the
        //    unit that is actually right: it is the set of messages this exit path prints.
        for at in code_occurrences(src, &lex, "exit(1)") {
            if enclosing_fn_name(src, &lex, at).as_deref() == Some("die") {
                continue;
            }
            let open = lex.block_open[at];
            if open == usize::MAX {
                out.push(Refusal {
                    file: file.to_string(),
                    line: line_of(src, at),
                    idiom: Idiom::EprintlnExit,
                    message: String::new(),
                });
                continue;
            }
            // The matching close brace of the innermost enclosing block.
            //
            // ⛔ A DEPTH WALK, not a `block_open` lookup: the lexer pops before recording, so at the
            //    brace that CLOSES `open` the recorded value is already `open`'s PARENT.  Keying on
            //    it therefore lands on the first NESTED close instead — or, in the common
            //    `{ eprintln!(…); exit(1); }` shape that has no nested block, runs to end of file and
            //    swallows the whole function's output into one message.  ✔ That is what the first
            //    version did, and the dump is how it was caught.
            let close = {
                let b = src.as_bytes();
                let mut depth = 0usize;
                let mut k = open;
                loop {
                    if k >= b.len() {
                        break b.len();
                    }
                    if lex.is_code[k] {
                        if b[k] == b'{' {
                            depth += 1;
                        } else if b[k] == b'}' {
                            depth -= 1;
                            if depth == 0 {
                                break k;
                            }
                        }
                    }
                    k += 1;
                }
            };
            let mut parts: Vec<String> = Vec::new();
            for e in code_occurrences(src, &lex, "eprintln!(") {
                if e < open || e >= close {
                    continue;
                }
                let body_start = e + "eprintln!(".len();
                let end = end_of_call(src, &lex, body_start);
                parts.push(literals_in(src, &lex, body_start, end - 1));
            }
            out.push(Refusal {
                file: file.to_string(),
                line: line_of(src, at),
                idiom: Idiom::EprintlnExit,
                message: parts
                    .join(" ")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            });
        }

        out.sort_by_key(|r| r.line);
        out
    }

    /// Every refusal the native binary can emit, in a stable order.
    pub(crate) fn extract_refusals() -> Vec<Refusal> {
        let dir = native_bin_dir();
        let mut out = Vec::new();
        for rel in rust_files_under(&dir) {
            let src = std::fs::read_to_string(dir.join(&rel))
                .unwrap_or_else(|e| panic!("refusal census: read {rel}: {e}"));
            out.extend(refusals_in(&rel, &src));
        }
        out
    }

    /// The distinct keys, with the number of sites that collapsed onto each.
    pub(crate) fn keyed(sites: &[Refusal]) -> BTreeMap<String, usize> {
        let mut m = BTreeMap::new();
        for r in sites {
            *m.entry(key(r)).or_insert(0usize) += 1;
        }
        m
    }
}

#[cfg(test)]
pub(crate) mod register {
    //! The dispositions.  ⚠ HAND-MAINTAINED from here: the 226 rows the reference register already
    //! carried were transcribed MECHANICALLY from its authored prose — nothing was retyped, so
    //! nothing could be truncated or paraphrased (the W12-0 lesson, where a per-field character cap
    //! severed 662 of 1008 register fields mid-sentence) — and the 72 rows its narrower population
    //! could not see were classified here.
    //!
    //! ⛔ A generator that re-derived the rows FROM THE EXTRACTOR would overwrite the dispositions,
    //! which are the content.  Do not write one.

    /// The disposition classes.
    ///
    /// ⛔ **There is no `PermanentNarrowing` variant, and that is the mechanism** (D-C).  Adding one
    /// is a visible edit to an enum in a reviewed diff AND breaks every `match` below until it is
    /// handled — strictly stronger than the reference's union type, which had only the first half.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) enum RefusalClass {
        Port,
        /// ★★ **ADDED 2026-12-28 UNDER AN EXPLICIT OWNER EXCEPTION TO D-C.**  The reference RUNS it and
        /// the native refuses ON PURPOSE, because matching the reference would mean reproducing an answer
        /// this estate has MEASURED to be WRONG (a log-conditional above zero; a wrong stationary law; a
        /// flag the reference declares and silently drops) or INFORMATION-FREE (a readout that is the
        /// prior at every site on BOTH tiers).
        ///
        /// ⛔ Distinct from [`RefusalClass::Port`], whose disposition is *"we owe this port"*.  Counting
        /// these four as Port rows asserted that the programme OWES them, which is the opposite of the
        /// truth, and it overstated the funded queue by four while inviting them to be re-opened as work.
        ///
        /// ⛔⛔ **THE EXCEPTION IS CONDITIONAL, AND THE CENSUS ENFORCES THE CONDITION.**  D-C bars a
        /// PERMANENT narrowing, and this class is not one: every member is lifted the day the REFERENCE is
        /// fixed, at which point its gate goes red by design.  That is only true if each row SAYS what
        /// would lift it — so `every_reference_defect_row_names_what_would_lift_it` requires each one to
        /// cite a GitHub issue or state the reference behaviour that must change.  Without that assertion
        /// this class WOULD be the permanent narrowing the directive forbids.
        ReferenceDefect,
        MirroredRefusal,
        CompositionGuard,
        DroppedBecause,
        Precondition,
        ArgumentValidation,
        ErrorPropagation,
        NativeOnlyTooling,
        InternalInvariant,
    }
    use RefusalClass as C;

    impl RefusalClass {
        /// Every class, so a census enumerates rather than remembers.  ⛔ The `match` in
        /// [`RefusalClass::name`] is what makes this list unforgettable: a new variant fails to
        /// compile until it is handled there.
        pub(crate) const ALL: [RefusalClass; 10] = [
            C::Port,
            C::ReferenceDefect,
            C::MirroredRefusal,
            C::CompositionGuard,
            C::DroppedBecause,
            C::Precondition,
            C::ArgumentValidation,
            C::ErrorPropagation,
            C::NativeOnlyTooling,
            C::InternalInvariant,
        ];

        pub(crate) fn name(self) -> &'static str {
            match self {
                C::Port => "port",
                C::ReferenceDefect => "reference-defect",
                C::MirroredRefusal => "mirrored-refusal",
                C::CompositionGuard => "composition-guard",
                C::DroppedBecause => "dropped-because",
                C::Precondition => "precondition",
                C::ArgumentValidation => "argument-validation",
                C::ErrorPropagation => "error-propagation",
                C::NativeOnlyTooling => "native-only-tooling",
                C::InternalInvariant => "internal-invariant",
            }
        }

        /// Whether a row must say what its disposition is, or the CLASS already says it.
        ///
        /// ★ Five classes are disposed of by their class alone.  A per-row paraphrase of *"this
        /// wraps an underlying IO error"* seventy-five times is exactly the placeholder text that
        /// makes a register worse than absent.
        pub(crate) fn owes_prose(self) -> bool {
            // ⛔ `ReferenceDefect` owes prose MORE than most: it is a refusal the programme promises
            //    not to lift until the REFERENCE changes, so a row without the measurement behind it is an
            //    unfalsifiable claim.
            matches!(self, C::Port | C::ReferenceDefect | C::MirroredRefusal | C::CompositionGuard | C::DroppedBecause)
        }

        /// What the class means as a disposition — written once, here, rather than per row.
        pub(crate) fn disposition(self) -> &'static str {
            match self {
                C::Port =>
                    "The reference RUNS it and the native refuses, so it is a capability gap.  D-C funds every \
                     one of these; the row names the W6.B item it maps to (or records that W6.B has no row for \
                     it) and a size.",
                C::ReferenceDefect =>
                    "The reference RUNS it and the native refuses ON PURPOSE: matching would mean \
                     reproducing an answer MEASURED to be WRONG (a log-conditional above zero, a wrong \
                     stationary law, a declared flag the reference silently drops) or INFORMATION-FREE (a \
                     readout that is the prior at every site on BOTH tiers).  NOT a funded port item — the \
                     native is the BETTER tier here.  Added under an OWNER EXCEPTION to D-C, and \
                     CONDITIONAL: every row names what would lift it, so the class cannot become the \
                     permanent narrowing the directive bars.",
                C::MirroredRefusal =>
                    "The reference refuses the same thing, so there is NO capability loss.  Several of these were \
                     ported FROM the reference because the native was the PERMISSIVE tier, which is the more \
                     dangerous direction.",
                C::CompositionGuard =>
                    "Two plugins claiming one likelihood factor.  Ill-posed rather than unported, and DERIVED on \
                     both tiers from the same plugin declarations, so the tiers cannot drift on which \
                     compositions are legal.",
                C::DroppedBecause =>
                    "The premise is demonstrably gone, or it is the one standing owner exception (cap>2 \
                     dynfield).  Under D-C this column is otherwise EMPTY: a new entry needs an owner exception, \
                     not a row edit.",
                C::Precondition =>
                    "A flag needs its companion data or model to mean anything, or an input must exist and be \
                     well-formed enough for the question to have an answer.  The reference requires the same, so \
                     refusing narrows nothing.",
                C::ArgumentValidation =>
                    "A malformed or out-of-range VALUE.  The reference validates the same argument, and the \
                     message text in the row is the evidence.",
                C::ErrorPropagation =>
                    "Wraps an underlying IO or parse error verbatim and refuses nothing.  Counted here anyway, \
                     because the population is derived from the source and silently dropping a bucket is how an \
                     enumeration stops being one.",
                C::NativeOnlyTooling =>
                    "A refusal inside a subcommand the reference HAS NO COUNTERPART FOR, so it cannot narrow a \
                     capability the reference offers.  Membership is CHECKED against NATIVE_ONLY_SUBCOMMANDS \
                     rather than asserted per row, which is a strengthening over the reference register.",
                C::InternalInvariant =>
                    "A cannot-happen guard on a path no user input reaches.  Not a narrowing: it is the \
                     alternative to a silent wrong answer.",
            }
        }
    }

    /// A PORT row's size, on W6.B's scale.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum PortSize {
        Xs,
        S,
        M,
        L,
        Xl,
        /// ⛔ A DECLARED escape, not an omission, and it costs a line: the row must also appear in
        /// [`UNSIZED_PORT_ROWS`] with the reason a number cannot be given.  Writing a plausible size
        /// where estimating would be INVENTING is the defect the escape exists to prevent.
        Unsized,
    }

    impl PortSize {
        /// The whole scale, so the vocabulary is enumerable rather than inferred from today's rows.
        ///
        /// ⚠ `Xs` is unused at present, and that is a property of the ROWS, not a dead variant: the
        /// scale is W6.B's and a register that could not express an XS port would be the narrower
        /// artifact.  Listing it here is also what keeps `dead_code` honest — the alternative is an
        /// `#[allow]` that would hide a genuinely dead variant later.
        pub(crate) const ALL: [PortSize; 6] =
            [PortSize::Xs, PortSize::S, PortSize::M, PortSize::L, PortSize::Xl, PortSize::Unsized];
    }

    /// One refusal, keyed by `file + message`.
    ///
    /// ⚠ No `lines` field.  The reference carried one, documented *"reported for navigation only —
    /// the KEY is `file + message`, because line numbers shift"*.  A field stale by construction and
    /// load-bearing for nothing is noise; the census prints LIVE line numbers when a check fails,
    /// which is the moment a reader wants them.
    pub(crate) struct Row {
        pub(crate) file: &'static str,
        pub(crate) message: &'static str,
        pub(crate) cls: RefusalClass,
        pub(crate) w6b: Option<&'static str>,
        pub(crate) size: Option<PortSize>,
        pub(crate) why: Option<&'static str>,
    }

    /// The `w6b` sentinel for a refusal that is not a capability gap, so W6.B has nothing to say.
    ///
    /// ★ Exempt from the census's length bar: it is the most informative value the field can hold,
    /// and padding it into a sentence to satisfy a threshold is how a check turns prose into noise.
    /// The census asserts it is actually USED, so the exemption cannot be a silent hole, and that it
    /// never appears on a `Port` row — a capability gap by definition HAS a W6.B disposition.
    pub(crate) const W6B_NOT_APPLICABLE: &str = "not a W6.B item";

    /// Subcommands the native binary has and the REFERENCE DOES NOT.
    ///
    /// ✔ DERIVED BY MEASUREMENT 2026-12-19 by diffing the two `--help` command lists: `build-info`,
    /// `capabilities`, `golden`, `registry` and `simulate` are native-only, plus the two
    /// `hide = true` harnesses (`build-manifest`, `parse-options`) that no `--help` lists at all.
    /// ⛔ A DECLARED list rather than a derivation at test time, because deriving it needs the
    /// reference and this register's whole purpose is to outlive it — the W2-5 shape, where the
    /// durable half is the list and the measurement is what put the values in it.
    pub(crate) const NATIVE_ONLY_SUBCOMMANDS: [&str; 7] = [
        "build_info",
        "build_manifest",
        "capabilities",
        "golden",
        "parse_options",
        "registry",
        "simulate",
    ];

    /// Top-level GLOBAL flags the native binary has and the reference does not.
    ///
    /// ✔ DERIVED BY MEASUREMENT 2026-12-19: the reference's top-level `--help` lists **only**
    /// `-V, --version` and `-h, --help` — it has no global options at all, so every one of these is
    /// native-only.  (`--gpu` DOES exist on the reference, but as an `mcmc` FLAG, not a global; a
    /// refusal about the native's top-level spelling therefore narrows nothing it offers.)
    ///
    /// ⛔ Why this exists separately from [`NATIVE_ONLY_SUBCOMMANDS`]: `main.rs` is not a
    /// `commands/*.rs` file, so a `native-only-tooling` row there has no subcommand to be checked
    /// against — and classing it `argument-validation` would be a quiet lie, since that class's
    /// disposition says *"the reference validates the same argument"* and the reference has no such
    /// argument to validate.  ⇒ the class is widened to "a subcommand OR a top-level global the
    /// reference does not have", and the census checks a `main.rs` row names one of these.
    pub(crate) const NATIVE_ONLY_GLOBAL_FLAGS: [&str; 4] = ["--fast", "--reproducible", "--ledger", "--gpu"];

    /// PORT rows deliberately left [`PortSize::Unsized`], each with the reason and the NEXT ACTION.
    pub(crate) const UNSIZED_PORT_ROWS: [(&str, &str); 0] = [];

    /// The three DROPPED-BECAUSE rows, pinned so a fourth cannot be slipped in.
    ///
    /// ⛔ Under D-C this set is CLOSED without an owner exception.  Two premises are demonstrably
    /// gone; the third is the one standing owner-approved omission (cap>2 dynfield).
    pub(crate) const DECLARED_DROPS: [&str; 6] = [
        // ★★ OWNER EXCEPTION 2026-12-28 — the multi-chain ASDSF stop (`--auto`/`--chains`/`--asdsf`)
        //    is a DECLARED DROP. Three rows, ONE capability, and the largest single L among the
        //    genuine remaining capability rows. ★ Justified by this register's OWN measurement, kept
        //    in each row's `why`: the driver is cheap (it maps onto the replica driver already here),
        //    but BIT-IDENTITY OF THE STOP is not — `averageStdDevSplitFrequencies` sums over THREE
        //    NESTED INSERTION-ORDERED JS Sets, the canonical-enumeration hazard IN THE REFERENCE, on
        //    the quantity that decides when the chain stops. ⚠ The native keeps `--target-ess` and
        //    `--auto-burn-in`, and each refusal still names what is missing and what to use instead,
        //    so this is an omission BY DIRECTIVE rather than a silent narrowing.
        "commands/mcmc.rs --asdsf sets the threshold for the --auto multi-chain ASDSF stop, which the native binary does not have — deferred-by-name. ⚠ Note the reference does not honour it outside that stop either: with --target-ess or --replica it IGNORES --asdsf (measured byte-identical), so this refusal is the louder direction rather than a missing feature on those paths. Use --target-ess for the single-chain ESS stop.",
        "commands/mcmc.rs --auto alone selects the MULTI-CHAIN ASDSF topology-convergence stop (>=2 independent chains), which the native binary does not have — deferred-by-name. ★ --auto IS accepted when it is redundant with something the native does have: with --target-ess it is inert (measured byte-identical to --target-ess alone) and with --replica it is exactly --auto-burn-in (measured byte-identical at a biting cut). So add --target-ess <N> for the single-chain ESS stop, or --replica, or drop --auto.",
        "commands/mcmc.rs --chains sets the number of independent chains for the --auto ASDSF stop, which the native binary does not have — deferred-by-name. ⚠ Note the reference does not honour it outside that stop either: with --target-ess or --replica it IGNORES --chains (measured byte-identical), so this refusal is the louder direction rather than a missing feature on those paths. Use --target-ess for the single-chain ESS stop.",

        "commands/mcmc.rs --trace-dashboard (write the standalone HTML trace dashboard) is not ported — \
        deferred-by-name. Use --trace and render the dashboard with the TypeScript CLI.",
        "commands/mcmc.rs --allow-ts-fallback permits the TypeScript kernel fallback when the WASM kernel \
        fails to load; the native binary HAS no TypeScript tier, so the flag has no meaning here — refused \
        rather than silently ignored. Drop it.",
        "commands/mcmc.rs the cap>2 TKF-DP dynamic latent field (--sample-dynfield and its --dynfield-* / \
        --weight-dynfield-* companions) is deliberately NOT part of the native port — it is an intentional \
        omission, not a missing feature. Use the TypeScript CLI for dynfield; --sample-tkfdp (the cap-2 \
        Potts column clustering) IS ported.",
    ];

    /// The counts, HAND-WRITTEN, and re-derived exactly by the census.
    ///
    /// ⛔ Deliberately NOT computed from [`ROWS`] at load: a derived constant always agrees with
    /// itself, so a row reclassified out of a bucket would move the number with no diff and no
    /// failure.  A literal is what makes the move visible in review.
        // 2026-12-29, the fixed-profile-mixture lift: 370 -> 373 sites, 318 -> 321 rows.  The three are
        // the loader error the new branch can raise plus the TWO dies of the composition guard the lift
        // made reachable.  Port 12 -> 13 and MirroredRefusal 42 -> 43 with them.
        // ⛔⛔ PORTING A CAPABILITY MOVED `C::Port` UP, and that is not a bookkeeping artefact: the plain
        // `-m <mixture>` chain shipped byte-identical, and lifting its blanket refusal exposed SIX
        // compositions with a second substitution owner that the blanket had masked — all six MEASURED to
        // panic at exit 101 against a reference that exits 0.  The same direction, for the same reason, as
        // the 2026-12-28 Precondition finding: the work was always there and was not being counted.
        // 2026-12-29b, `init -m <profile-mixture>` ported: 373 -> 377 sites, 321 -> 324 rows.  FOUR sites
        // for THREE rows — the mixture branch's indel-field error path reuses `init.rs`'s existing
        // `Error: {e}` message, so that row gained a second site without a new key.  ★ Worth noting
        // because "sites - rows" is the only place a duplicated message shows up at all.
        // ★★ 2026-12-29c, `--tkfdp-realign` PORTED (I-31): 377 -> 376 sites, 324 -> 323 rows, and
        // `C::Port` 14 -> 13 — the queue going DOWN for the first time in several increments.
        pub(crate) const STATED_SITES: usize = 377;
        pub(crate) const STATED_ROWS: usize = 324;
    pub(crate) const STATED_BY_CLASS: [(RefusalClass, usize); 10] = [
        (C::Port, 14),
        (C::ReferenceDefect, 5),
        (C::MirroredRefusal, 43),
        (C::CompositionGuard, 9),
        (C::DroppedBecause, 6),
        (C::Precondition, 59),
        (C::ArgumentValidation, 65),
        (C::ErrorPropagation, 86),
        (C::NativeOnlyTooling, 33),
        (C::InternalInvariant, 4),
    ];

    pub(crate) const ROWS: &[Row] = &[
        Row {
            file: "commands/build_info.rs",
            message: "build-info: serialize: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/build_manifest.rs",
            message: "read {config}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/build_manifest.rs",
            message: "parse {config}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/build_manifest.rs",
            message: "",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden: current_exe: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden: mkdir {}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden: no cell {id:?} in the index. Declared: {} ,",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint: --ts-layer expects <layer>=<file>, got {s:?}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint: read --ts-layer {layer} from {path}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint: reference bytes for layer {layer:?} were supplied twice",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden regen: {v}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden regen: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint-kernel: read --oracle {oracle}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint-kernel: parse {oracle}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/golden.rs",
            message: "golden mint-kernel: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "BEAST XML not found: {xml}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        // ── The five unmerged-fix ports of 2026-12-28 (`fix/open-issues-2026-09`) ───────────────
        // Each of these refusals REPLACES a silent wrong answer the native used to give with exit 0.
        Row {
            file: "commands/import.rs",
            message: "{} tip date(s) could not be read; no files written.",
            cls: C::MirroredRefusal,
            w6b: Some(W6B_NOT_APPLICABLE),
            size: None,
            why: Some("The REFERENCE refuses this too, in its own words: `parseBeastDate` is \
                documented as \"THROWS (never truncates) on an unparseable value\" \
                (ts/io/beast-xml.ts:309) and throws at :334. The native cannot throw from an \
                infallible parser, so the failures are collected into `ParsedBeastXml.date_errors` \
                and turned into this die() - same observable contract: non-zero exit, NO files \
                written, every offending value named. Reporting ALL of them rather than only the \
                first is a deliberate improvement on a throw."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "append {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: only {n_with} of {} posterior samples carry sampled model parameters; the trace is inconsistent.",
            cls: C::MirroredRefusal,
            w6b: Some(W6B_NOT_APPLICABLE),
            size: None,
            why: Some("The reference refuses a partially-annotated trace identically \
                (ts/cli/evolmoves.ts, issue #46). Half-honouring it would produce a predictive \
                distribution that is neither the posterior's nor -m's, with nothing downstream able \
                to tell which."),
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: posterior sample {} was drawn with sampled model parameters, but their values were not recorded in the trace; re-run mcmc with --samples as a single-chain run.",
            cls: C::MirroredRefusal,
            w6b: Some(W6B_NOT_APPLICABLE),
            size: None,
            why: Some("The reference's own message and condition, verbatim (`param.unrecorded`)."),
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: the posterior trace was produced with a model the forward simulator cannot reproduce ({u}); posterior-predictive supports the base TKF92 model with sampled indel rates and GTR only.",
            cls: C::MirroredRefusal,
            w6b: Some(W6B_NOT_APPLICABLE),
            size: None,
            why: Some("The reference refuses a `param.unsimulable` trace too. ⚠ The native's \
                message names a NARROWER supported set than the reference's (which also lists \
                site-class mixture, +G and +I); that narrowing is carried by the sibling row on \
                `Error: posterior sample {}: {e}`, which is where it is actually enforced."),
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: posterior sample {}: {e}",
            cls: C::Port,
            w6b: Some("W6.B - posterior-predictive x a SAMPLED substitution MIXTURE (`mix.*` / `rates.*` slots)"),
            size: Some(PortSize::M),
            why: Some("A CAPABILITY THE REFERENCE HAS. `tkf92ParamsFromState` folds `mix.*` into a \
                BLOCKY (C*A)^2 C-mixture matrix and `rates.*` into a +G/+I RATE MIXTURE of \
                rate-scaled copies; `simulate_history_capped` takes ONE dense `q_row_major`, so \
                neither can be honoured - and assembling the blocky matrix densely is forbidden \
                outright ([[blocky-matrix-stay-sparse]]). ★ MEASURED 2026-12-28: the native's own \
                `--samples` writer DOES emit `rates.gammaAlpha`, `rates.gammaK` and \
                `rates.invariantFraction` (`--gamma 4 --weight-gamma-alpha 1` / `--invariable \
                --weight-invariable-pinv 1`), and `SIMULABLE_FACTOR_PLUGINS` declares `c-mixture` \
                SIMULABLE, so such a trace is reachable and is NOT marked `param.unsimulable`. ⛔ This \
                refusal is still a strict IMPROVEMENT on what it replaced: before 2026-12-28 the \
                native silently simulated every replicate from the fixed -m model, i.e. a wrong \
                predictive distribution with exit 0 (issue #46). Closing it needs the forward \
                simulator to accept a non-dense generator - its own increment, with its own \
                cross-tier gate. This row's format string ALSO carries the mirrored GTR-mate and \
                parse errors, which the reference refuses identically."),
        },
        // ── `--families` (F-1, the UNCOUPLED cut) ──────────────────────────────────────────────
        // ⚠ FOUR of these five are the REFERENCE's own wording (`ts/cli/evolmoves.ts
        //   runFamiliesMode`), so they are MIRRORED, not narrowings: the reference refuses the same
        //   four compositions in its own first cut.
        Row {
            file: "commands/mcmc.rs",
            message: "--manifest serialize: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--manifest write {mpath}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families is single-chain only (not --replica).",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B — mirrored from `runFamiliesMode`; lifting it needs `--families` x `--replica` on BOTH tiers"),
            size: None,
            why: Some("MIRRORED verbatim: `runFamiliesMode` refuses this composition in the reference's \
                own first cut, so the native is not narrower."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families does not support --time-tree (time-tree × multi-family coupling is a later increment).",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B — mirrored; the reference calls dated x multi-family coupling a later increment of its own"),
            size: None,
            why: Some("MIRRORED verbatim from `runFamiliesMode`; the reference calls dated × multi-family \
                coupling a later increment of its OWN, so neither tier supports it."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families does not support --auto / --target-ess hands-free convergence yet.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B — mirrored; hands-free stop across N coupled families is unported on BOTH tiers"),
            size: None,
            why: Some("MIRRORED verbatim from `runFamiliesMode` — a non-deterministic run length across \
                N coupled families is unported on BOTH tiers."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families with --sample-cmixture is the COUPLED path: the families share those parameters and a shared-parameter move is accepted over the SUM of the per-family likelihood changes. Not yet ported for the C-mixture owner: its shared state is a per-class profile set, not a single generator, so the pooled conditional is a different object from the GTR one. --sample-indel and --gtr ARE ported. Drop the flag, or use the TypeScript CLI — deferred-by-name.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item — MIRRORED, re-classed from `port` 2026-12-21"),
            size: None,
            why: Some("⛔ RE-CLASSED `port` → `mirrored-refusal` 2026-12-21 on a measurement. ✔ The REFERENCE \
                refuses the same pairing by name: \"--families does not yet support --sample-cmixture (a \
                substitution sub-model whose data-informed moves are not yet pooled across families); run each \
                family separately for now.\" ⇒ there is no capability to lose and nothing is owed under D-C. \
                ⚠ The native message describes the COUPLED pooling the reference has not built either, which is \
                why it read as a port gap; the underlying work is real on BOTH tiers and is upstream of this \
                port."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families with --gtr AND a rate mixture (--gamma / --invariable) is refused: the reference's \
                POOLED collection operator (ts/substmodels/gtr-pooled.ts) runs the SINGLE-CLASS Holmes-Rubin \
                E-step over the mixture-FOLDED blocky generator and then reads it at base-alphabet indices, so \
                its pooled conditional is built from rate class 0 alone - while its single-family sibling \
                routes a mixture through the pooled-across-rate-classes E-step (issue #73). Matching that \
                would propagate an incoherent E-step into the native tier; it is a MIXING defect (detailed \
                balance is exact either way, by the reverse-E-step firewall), so the two tiers would sample \
                the same law by different proposals and could not be byte-compared. --families with \
                --gamma/--invariable and NO --gtr IS ported and byte-identical. Drop --gtr, or drop the \
                mixture.",
            cls: C::Port,
            w6b: Some("W6.B - `--families` x `--gtr` x a rate mixture (BLOCKED on reference issue #73)"),
            size: Some(PortSize::S),
            why: Some("A CAPABILITY THE REFERENCE HAS, so it is a Port row under D-C and not a \
                mirrored refusal - but the path to closing it runs through the REFERENCE, not through \
                this binary. MEASURED 2026-12-22: the coupled rate mixture is byte-identical on 48 \
                cuts WITHOUT --gtr; adding --gtr diverges on the shared-parameter tally alone, with \
                every family's bytes still matching. Localised by diffing both tiers' per-move accept \
                assembly: moves 1-6 bit-identical, first divergence at a POOLED move with `ll` and \
                `dPrior` agreeing exactly and only the proposal differing. Root cause read off the \
                reference: gtr-pooled.ts hands the mixture-FOLDED blocky generator to \
                pooledHolmesRubinStats, which runs the single-class holmesRubinEStepAuto, then indexes \
                it at base-alphabet positions - so the pooled conditional comes from rate class 0. The \
                single-family sibling routes a mixture through the pooled-across-rate-classes E-step \
                that \\secref{gtrmixgibbs} added; that fix never reached the collection operator. \
                SIZED S on the native side - once issue #73 lands, the native already passes the \
                shared mixture to both arms and the composition should follow."),
        },
        Row {
            file: "families.rs",
            message: "--families: every global/collection operator has weight 0 — nothing to sample \
            the shared parameters. The collection pools these slots but has no move that touches them; \
            give one of the shared owners a positive weight, or drop --families and run each family \
            separately.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B — none owed: the reference refuses the same command line, so there \
                is no capability to port"),
            size: None,
            why: Some("The reference refuses this command line too, and in almost these words: \
                `--families --gamma 4 --weight-gamma-alpha 0` still POOLS the slot (its own \
                \"Shared (global) parameters\" line names rates.gammaAlpha) and then throws \
                \"runMultiFamilyMCMC: every global/collection operator has weight 0 - nothing to \
                sample the shared parameters.\"  MEASURED 2026-12-22, and it is what settled the \
                sharing predicate: the reference decides scope by SLOT, not by mover weight, so a \
                zero-weight mixture is still shared rather than becoming a per-family constant.  \
                Natively this was a PANIC with a backtrace until the coupled rate-mixture port; it is \
                reachable from the command line by zeroing every shared owner's weight, which is an \
                ordinary argument mistake and deserves a named refusal."),
        },
        Row {
            file: "families.rs",
            message: "--families: '{path}' has no `#=GF NH` tree. A family file must carry its own tree — the reference loads a family with `parseStockholm`, not the tree-less warm-start path the primary `-i` input gets. Run `evolmoves init` on it first.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B — mirrored: the reference per-family loader is `parseStockholm`, which requires the tree"),
            size: None,
            why: Some("NOT a narrowing: ✔ MEASURED, the reference's per-family loader is `parseStockholm`, \
                which requires the tree — only the PRIMARY `-i` input gets the tree-less BioNJ warm start. \
                A tree-less family file is an error on both tiers."),
        },
        Row {
            file: "families.rs",
            message: "--families: read {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "families.rs",
            message: "--families: write {p}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "families.rs",
            message: "",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "read {xml}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "failed to parse the BEAST XML: no root element",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "cwd: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "mkdir {}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "write input.sto: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "write dates.tsv: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "write trait.tsv: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "failed to build the run manifest: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "write manifest.json: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/launch.rs",
            message: "",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: --bmtr-defer-pendant is refused. The REFERENCE declares it in \
                the option spec for this subcommand (manifestRole \"binding\") and then SILENTLY DROPS \
                it — ✔ MEASURED, its log p(D) is bit-identical with and without the flag, while the \
                native engine does honour it. Matching the reference would mean propagating a silent \
                drop; wiring it would diverge. Omit the flag: without it the two tiers agree \
                bit-for-bit.",
            cls: C::ReferenceDefect,
            w6b: Some("not a W6.B item - a REFERENCE defect, GitHub issue #72"),
            size: None,
            why: Some("RE-REASONED 2026-12-21, after the stale one was found and the fix was MEASURED \
                back out. The old text said \"NativeRunConfig has no bmtr_defer_pendant\"; that became \
                FALSE on 2026-12-20 when the M3b deferred-pendant variant shipped and added the field. I \
                wired it, and the measurement said to put it back: the REFERENCE gives \
                -72.92024808735172 with AND without the flag, while the wired native gives \
                -64.72578190898832. The reference SILENTLY DROPS it in this subcommand - the option spec \
                declares bmtrDeferPendant for both mcmc and marginal-likelihood and run-analysis.ts:1668 \
                plumbs it, but that is the mcmc path and the marginal-likelihood action never reads the \
                key. Its manifestRole is \"binding\", so a posted manifest records it as part of the run \
                IDENTITY while it changes nothing: the issue-#159 class with the identity claim making \
                it worse. Filed as GitHub issue #72. Wiring it makes the native diverge; matching the \
                reference propagates a silent drop; so it is REFUSED by name. Without the flag the two \
                tiers are BIT-IDENTICAL, which is what makes this a refusal on one flag rather than a \
                divergence in the subcommand. LIFTS when #72 is fixed."),
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: --reattach-attach must be likelihood|uniform, got {other}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("a value outside the option’s own vocabulary — the spec's own `choices` are \
                [likelihood, uniform] on BOTH tiers.  ⛔ The reason recorded here used to read \"the reference \
                validates the same argument\"; ✔ MEASURED FALSE 2026-12-23: the reference validates enums centrally in \
                `options-spec.ts` `coerceOption` and FAILS SOFT (`choices.includes(sv) ? sv : s.default`), so \
                it accepts ANY other value at exit 0 and silently runs `likelihood` (`banana` and `nn` both \
                give a trace bit-identical to it).  This subcommand's action carries a redundant \
                hand-written copy of the same rule.  The native is the stricter and better tier here; this is a DELIBERATE \
                native-stricter divergence, not a mirrored validation.  It also now covers `nn`, which had its \
                own \"not ported\" Port row until that was measured to be a misclassification."),
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: {flag} is not accepted ({why}). The reference refuses it too — it \
                throws 'requires a uclnClockTerm in priorTerms', because the dated movers need a UCLN clock and \
                this subcommand has no dated tree.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B RE-CLASSED 2026-12-22 from `port` — its message asserted \"The reference accepts it; this \
                is a PORT GAP, not a refusal on the merits\", and ✔ that is MEASURABLY FALSE for the one flag pair \
                it still covers.  The other three members have since been ported (`--reattach-attach uniform`) or \
                split out with their own measured reasons (`--bmtr-defer-pendant`, issue #72)."),
            size: None,
            why: Some("✔ MEASURED 2026-12-22 (fixture protein-clean4.stk, --rungs 4 --num-iter-per-rung 150): the \
                reference THROWS, uncaught, 'runMCMC: timeValidSlide/timeValidSlideMtm move requires a \
                uclnClockTerm in priorTerms' — which is correct, since the dated movers draw reattachment clock \
                rates from the UCLN created-rate marginal and `marginal-likelihood` has no dated tree.  ⇒ the \
                native is the BETTER tier here (one named line against a Node stack trace), not a capability gap."),
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: --bl-prior-rate must be > 0 (a proper β=0 chain)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: --mcmc-k must be >= 1",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "marginal-likelihood: --iters-per-rung must be > 0",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "read {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/marginal_likelihood.rs",
            message: "gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--indel-model '{indel_model}' is not a known indel model. Choices: tkf92, mixfrag, sample-mixfrag, \
                off, electric-monk.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--subst-model '{}' is not a known model. Structure families: cat, cat-gtr, cmixture, fubar, gtr, \
                kaks, m0, mutsel, raser (+ aliases catgtr, c-mixture, covarion, fmutsel, gy-omega, site-omega). \
                Fixed built-in matrices: jc69, k80, hky85, f81, lg, wag, jtt, dayhoff, gy94 (+ aliases jc, k2p, \
                hky, lg08, gy). ('mtrev' and 'hivb' are known to the reference but their matrices are not carried \
                natively — they refuse by name from the matrix loader.)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("an unknown selector name. The class disposes of it: a value outside the option's own vocabulary, \
                refused with the vocabulary listed."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--family-workers must be >= 1.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--family-workers sizes the multi-family worker pool and has no meaning without --families.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--shared-tree shares ONE tree across a multi-family COLLECTION, so it has no effect \
                without --families: there is nothing to share a tree with. Add --families <file>..., or \
                drop --shared-tree. (The reference accepts the flag alone and ignores it; the native \
                refuses rather than running a chain whose flag did nothing.)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: Some("★ THE PORT ROW THIS REPLACES IS CLOSED: `--shared-tree` (mode B — ONE tree with per-family \
                rate multipliers r_f, r_0 ≡ 1) SHIPPED 2026-12-20, byte-identical to the reference on 6 \
                configurations. What survives is a PRECONDITION: `--shared-tree` is a VARIANT of `--families`, so \
                with no collection there is nothing to share a tree with. ⚠ NOT a capability loss, and the \
                distinction matters under D-C: ✔ MEASURED, the reference accepts the flag alone and silently \
                IGNORES it (exit 0, an ordinary single-family run), so what is refused is a command line that \
                would do NOTHING — the issue-#159 silent-drop posture, the same shape as \
                `--bmtr-defer-pendant` without `--weight-batch-reattach`."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--auto alone selects the MULTI-CHAIN ASDSF topology-convergence stop (>=2 independent \
             chains), which the native binary does not have — deferred-by-name. ★ --auto IS accepted \
             when it is redundant with something the native does have: with --target-ess it is inert \
             (measured byte-identical to --target-ess alone) and with --replica it is exactly \
             --auto-burn-in (measured byte-identical at a biting cut). So add --target-ess <N> for the \
             single-chain ESS stop, or --replica, or drop --auto.",
            cls: C::DroppedBecause,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf`. ★ NARROWED 2026-12-25 from `if auto` to the \
                BARE-`--auto` case; the ASDSF stop itself is still the gap, so the row and its L sizing stand."),
            size: None,
            why: Some("★★ OWNER DECISION 2026-12-28 — DECLARED DROP, like dynfield: multi-chain ASDSF is OMITTED from the port. These three flags are ONE capability (the >=2-chain ASDSF topology-convergence stop) and were THREE of the ~13 genuine remaining capability rows, the largest single L among them. ★ The project's own measurement is what justifies it, and it is recorded below rather than re-argued: what makes this L is not the driver (a thin block-wise orchestrator that maps onto the replica driver this binary already has) but BIT-IDENTITY OF THE STOP — `averageStdDevSplitFrequencies` sums `sqrt(variance)` over THREE NESTED INSERTION-ORDERED JS Sets, i.e. the canonical-enumeration hazard IN THE REFERENCE, on the very quantity that decides when the chain stops. A canonically-sorted native sum would fire at the SAME block except on a measure-zero boundary, so a faithful port would mean reproducing three build-history-dependent iteration orders to make a stopping criterion byte-identical. ⚠ NOT A SILENT NARROWING: the native keeps `--target-ess` (single-chain ESS stop) and `--auto-burn-in`, and the refusal still names what is missing and what to use instead. ⇒ the capability is omitted BY DIRECTIVE, which is a decision, not a gap. The L sizing and the full measurement trail are KEPT below so the decision can be revisited on evidence rather than from memory. ★★ THE THREE FLAGS ARE ONE FEATURE AND THREE DIFFERENT DISPOSITIONS, settled by measuring the reference rather than by reading the refusal. `ts/cli/evolmoves.ts` computes `useAsdsf = autoMode && !replica && targetESS === undefined`, so the unported multi-chain ASDSF stop is reached ONLY by a bare `--auto`; on every other path these flags are redundant or ignored. ✔ MEASURED on the reference, trace AND `-o`: `--auto --target-ess N` == `--target-ess N` alone; `--replica --auto` == `--replica --auto-burn-in`; `--chains 7 --asdsf 0.001` byte-identical on BOTH of those paths. ⛔ The `--replica` row needed a BITING cut to measure at all — at `-n 120` the Geweke cut is 0 and all three agree, which would have read as `--auto` being inert there; at `-n 40 -s 42` the cut is 19 of 41 rows and they separate. Gate: `native-cli-auto-hands-free.test.ts`. ★★ SIZING FINDING, 2026-12-26, by READING `ts/multichain-mcmc.ts` (245 lines) rather than by \
                guessing: the DRIVER is a thin BLOCK-WISE orchestrator over `runMCMC` and maps onto the \
                replica driver this binary already has — per-chain per-block seed \
                `seed + k*1_000_003 + totalIter*31`, `burnIn: 0` and every single-chain stop DISABLED per \
                block, a sliding 0.25 burn-in fraction re-applied at each check, a `minPost` floor of 20, \
                and a pooled `primary` result. ⛔ WHAT MAKES IT L IS NOT THE DRIVER, IT IS BIT-IDENTITY OF \
                THE STOP: `averageStdDevSplitFrequencies` sums `sqrt(variance)` over a JS `Set` of split \
                keys in FIRST-SEEN order, and that order is itself built from two more insertion-ordered \
                Sets (each chain's `freq.keys()`, and `historySplits`/`bipartitions`' BFS+postorder \
                traversal). ⇒ three nested build-history-dependent orders feed one float sum — the \
                canonical-enumeration class, in the REFERENCE, on the quantity that decides when the chain \
                stops. A canonically-sorted native sum would differ by ~1 ULP and fire at the same block \
                except on a measure-zero boundary, but it would not be byte-identical, so the port owes \
                either a faithful reproduction of those three orders or an owner decision to diverge. \
                ⚠ The SPLIT PARTITION itself is order-free, so an independent Rust bipartition encoding is \
                fine; it is only the SUM that carries the hazard. ⚠ WHAT SURVIVES HERE is a real capability: \
                `numChains = max(2, chains || 2)` forces even `--chains 1` to 2, so the multi-chain path is \
                unavoidable for a bare `--auto` and cannot be faked single-chain."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--chains sets the number of independent chains for the --auto ASDSF stop, which the native \
             binary does not have — deferred-by-name. ⚠ Note the reference does not honour it outside \
             that stop either: with --target-ess or --replica it IGNORES --chains (measured \
             byte-identical), so this refusal is the louder direction rather than a missing feature on \
             those paths. Use --target-ess for the single-chain ESS stop.",
            cls: C::DroppedBecause,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf`. ⚠ Message corrected 2026-12-25: outside the \
                ASDSF path the REFERENCE ignores this flag too, so the refusal is a posture, not only a gap."),
            size: None,
            why: Some("★★ OWNER DECISION 2026-12-28 — DECLARED DROP, like dynfield: multi-chain ASDSF is OMITTED from the port. These three flags are ONE capability (the >=2-chain ASDSF topology-convergence stop) and were THREE of the ~13 genuine remaining capability rows, the largest single L among them. ★ The project's own measurement is what justifies it, and it is recorded below rather than re-argued: what makes this L is not the driver (a thin block-wise orchestrator that maps onto the replica driver this binary already has) but BIT-IDENTITY OF THE STOP — `averageStdDevSplitFrequencies` sums `sqrt(variance)` over THREE NESTED INSERTION-ORDERED JS Sets, i.e. the canonical-enumeration hazard IN THE REFERENCE, on the very quantity that decides when the chain stops. A canonically-sorted native sum would fire at the SAME block except on a measure-zero boundary, so a faithful port would mean reproducing three build-history-dependent iteration orders to make a stopping criterion byte-identical. ⚠ NOT A SILENT NARROWING: the native keeps `--target-ess` (single-chain ESS stop) and `--auto-burn-in`, and the refusal still names what is missing and what to use instead. ⇒ the capability is omitted BY DIRECTIVE, which is a decision, not a gap. The L sizing and the full measurement trail are KEPT below so the decision can be revisited on evidence rather than from memory. ★★ THE THREE FLAGS ARE ONE FEATURE AND THREE DIFFERENT DISPOSITIONS, settled by measuring the reference rather than by reading the refusal. `ts/cli/evolmoves.ts` computes `useAsdsf = autoMode && !replica && targetESS === undefined`, so the unported multi-chain ASDSF stop is reached ONLY by a bare `--auto`; on every other path these flags are redundant or ignored. ✔ MEASURED on the reference, trace AND `-o`: `--auto --target-ess N` == `--target-ess N` alone; `--replica --auto` == `--replica --auto-burn-in`; `--chains 7 --asdsf 0.001` byte-identical on BOTH of those paths. ⛔ The `--replica` row needed a BITING cut to measure at all — at `-n 120` the Geweke cut is 0 and all three agree, which would have read as `--auto` being inert there; at `-n 40 -s 42` the cut is 19 of 41 rows and they separate. Gate: `native-cli-auto-hands-free.test.ts`. ★★ SIZING FINDING, 2026-12-26, by READING `ts/multichain-mcmc.ts` (245 lines) rather than by \
                guessing: the DRIVER is a thin BLOCK-WISE orchestrator over `runMCMC` and maps onto the \
                replica driver this binary already has — per-chain per-block seed \
                `seed + k*1_000_003 + totalIter*31`, `burnIn: 0` and every single-chain stop DISABLED per \
                block, a sliding 0.25 burn-in fraction re-applied at each check, a `minPost` floor of 20, \
                and a pooled `primary` result. ⛔ WHAT MAKES IT L IS NOT THE DRIVER, IT IS BIT-IDENTITY OF \
                THE STOP: `averageStdDevSplitFrequencies` sums `sqrt(variance)` over a JS `Set` of split \
                keys in FIRST-SEEN order, and that order is itself built from two more insertion-ordered \
                Sets (each chain's `freq.keys()`, and `historySplits`/`bipartitions`' BFS+postorder \
                traversal). ⇒ three nested build-history-dependent orders feed one float sum — the \
                canonical-enumeration class, in the REFERENCE, on the quantity that decides when the chain \
                stops. A canonically-sorted native sum would differ by ~1 ULP and fire at the same block \
                except on a measure-zero boundary, but it would not be byte-identical, so the port owes \
                either a faithful reproduction of those three orders or an owner decision to diverge. \
                ⚠ The SPLIT PARTITION itself is order-free, so an independent Rust bipartition encoding is \
                fine; it is only the SUM that carries the hazard. ⚠ UNLIKE `--auto` this stays refused UNCONDITIONALLY, and \
                that is a posture call: a user who writes `--chains 7` asked for seven chains and would get \
                one on EITHER tier, so refusing is the louder direction and matching the reference would mean \
                running a chain whose flag did nothing (issue #159). Same shape as `--shared-tree` alone."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--asdsf sets the threshold for the --auto multi-chain ASDSF stop, which the native binary \
             does not have — deferred-by-name. ⚠ Note the reference does not honour it outside that \
             stop either: with --target-ess or --replica it IGNORES --asdsf (measured byte-identical), \
             so this refusal is the louder direction rather than a missing feature on those paths. Use \
             --target-ess for the single-chain ESS stop.",
            cls: C::DroppedBecause,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf`. ⚠ Message corrected 2026-12-25: outside the \
                ASDSF path the REFERENCE ignores this flag too, so the refusal is a posture, not only a gap."),
            size: None,
            why: Some("★★ OWNER DECISION 2026-12-28 — DECLARED DROP, like dynfield: multi-chain ASDSF is OMITTED from the port. These three flags are ONE capability (the >=2-chain ASDSF topology-convergence stop) and were THREE of the ~13 genuine remaining capability rows, the largest single L among them. ★ The project's own measurement is what justifies it, and it is recorded below rather than re-argued: what makes this L is not the driver (a thin block-wise orchestrator that maps onto the replica driver this binary already has) but BIT-IDENTITY OF THE STOP — `averageStdDevSplitFrequencies` sums `sqrt(variance)` over THREE NESTED INSERTION-ORDERED JS Sets, i.e. the canonical-enumeration hazard IN THE REFERENCE, on the very quantity that decides when the chain stops. A canonically-sorted native sum would fire at the SAME block except on a measure-zero boundary, so a faithful port would mean reproducing three build-history-dependent iteration orders to make a stopping criterion byte-identical. ⚠ NOT A SILENT NARROWING: the native keeps `--target-ess` (single-chain ESS stop) and `--auto-burn-in`, and the refusal still names what is missing and what to use instead. ⇒ the capability is omitted BY DIRECTIVE, which is a decision, not a gap. The L sizing and the full measurement trail are KEPT below so the decision can be revisited on evidence rather than from memory. ★★ THE THREE FLAGS ARE ONE FEATURE AND THREE DIFFERENT DISPOSITIONS, settled by measuring the reference rather than by reading the refusal. `ts/cli/evolmoves.ts` computes `useAsdsf = autoMode && !replica && targetESS === undefined`, so the unported multi-chain ASDSF stop is reached ONLY by a bare `--auto`; on every other path these flags are redundant or ignored. ✔ MEASURED on the reference, trace AND `-o`: `--auto --target-ess N` == `--target-ess N` alone; `--replica --auto` == `--replica --auto-burn-in`; `--chains 7 --asdsf 0.001` byte-identical on BOTH of those paths. ⛔ The `--replica` row needed a BITING cut to measure at all — at `-n 120` the Geweke cut is 0 and all three agree, which would have read as `--auto` being inert there; at `-n 40 -s 42` the cut is 19 of 41 rows and they separate. Gate: `native-cli-auto-hands-free.test.ts`. ★★ SIZING FINDING, 2026-12-26, by READING `ts/multichain-mcmc.ts` (245 lines) rather than by \
                guessing: the DRIVER is a thin BLOCK-WISE orchestrator over `runMCMC` and maps onto the \
                replica driver this binary already has — per-chain per-block seed \
                `seed + k*1_000_003 + totalIter*31`, `burnIn: 0` and every single-chain stop DISABLED per \
                block, a sliding 0.25 burn-in fraction re-applied at each check, a `minPost` floor of 20, \
                and a pooled `primary` result. ⛔ WHAT MAKES IT L IS NOT THE DRIVER, IT IS BIT-IDENTITY OF \
                THE STOP: `averageStdDevSplitFrequencies` sums `sqrt(variance)` over a JS `Set` of split \
                keys in FIRST-SEEN order, and that order is itself built from two more insertion-ordered \
                Sets (each chain's `freq.keys()`, and `historySplits`/`bipartitions`' BFS+postorder \
                traversal). ⇒ three nested build-history-dependent orders feed one float sum — the \
                canonical-enumeration class, in the REFERENCE, on the quantity that decides when the chain \
                stops. A canonically-sorted native sum would differ by ~1 ULP and fire at the same block \
                except on a measure-zero boundary, but it would not be byte-identical, so the port owes \
                either a faithful reproduction of those three orders or an owner decision to diverge. \
                ⚠ The SPLIT PARTITION itself is order-free, so an independent Rust bipartition encoding is \
                fine; it is only the SUM that carries the hazard. ⚠ UNLIKE `--auto` this stays refused UNCONDITIONALLY, for the \
                same posture reason as `--chains`: outside the ASDSF path the threshold is read by nothing on \
                either tier."),
        },
        Row {
            file: "commands/mcmc.rs",
            // ⚠ ONE space after "labelled.", not two: the census key is the RAW
            // `"{file} {message}"`, and the EXTRACTOR collapses whitespace while a Row literal does
            // not — so a row that reads identically to the `die()` can still miss.  (My first check
            // normalised BOTH sides and reported them equal, which is the instrument hiding exactly
            // the difference it was run to find.)
            message: "--nn-log-trajectories: move code {mt} has no name in `runner::builtin_move_name`, so the \
                 row could not be labelled. The recorder's declared census \
                 (`engine::topology::attach::attach_rows_move_types`) and that table have drifted.",
            cls: C::InternalInvariant,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--nn-log-trajectories is single-chain only — not compatible with --replica or \
             --families. Use --target-ess for a single-chain hands-free stop.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trace-dashboard (write the standalone HTML trace dashboard) is not ported — deferred-by-name. Use \
                --trace and render the dashboard with the TypeScript CLI.",
            cls: C::DroppedBecause,
            w6b: Some("W6.B table row — `--trace-dashboard`, marked \"NOT a loss\""),
            size: None,
            why: Some("the standalone HTML trace dashboard. §0's \"Stays/omitted\" table records it as a deliberate \
                post-run-tooling omission. ⚠ It IS a refused flag, so it must appear in a register of refusals — but \
                its disposition is \"deliberately omitted\", not PORT. Listing it as a port item would overstate the \
                programme by one XL-adjacent readout."),
        },
        Row {
            file: "sharedtree.rs",
            message: "--shared-tree: family {f}'s tree differs from family 0's — mode-b requires ONE shared \
                tree (identical topology AND node↔leaf labelling; give every family the same #=GF NH \
                Newick with the same leaf order). The shared branch lengths b_e are keyed by node \
                pair, so a differing labelling would apply them to the WRONG branches — a plausible output \
                file under the wrong model.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B table row — `--shared-tree` / mode-B (shipped 2026-12-20; this is its ingest \
                precondition)"),
            size: None,
            why: Some("MIRRORED: ✔ the reference refuses the same input by name (`buildSharedTreeCollection: \
                family N's tree differs ... identical topology AND node↔leaf labelling`). ⛔⛔ AND THE EDGE SET \
                ALONE IS NOT ENOUGH, which is MEASURED: node ids follow Newick TOKEN ORDER, so `((A,B),(C,D),E)` \
                and `((A,C),(B,D),E)` have the IDENTICAL id-keyed edge set and differ only in which TAXON sits \
                at each id — an id-only check PASSED that pair and ran the collection, applying each shared b_e \
                entry to a different taxon pair per family at exit 0."),
        },
        Row {
            file: "sharedtree.rs",
            message: "--shared-tree: write {p}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--allow-ts-fallback permits the TypeScript kernel fallback when the WASM kernel fails to load; the \
                native binary HAS no TypeScript tier, so the flag has no meaning here — refused rather than silently \
                ignored. Drop it.",
            cls: C::DroppedBecause,
            w6b: Some("⛔ DROPPED-BECAUSE — the premise is demonstrably gone"),
            size: None,
            why: Some("`--allow-ts-fallback` permits the TypeScript kernel fallback when the WASM kernel fails to load. ✔ \
                MEASURED: the TS CLI RUNS it. But the native binary HAS no TypeScript tier, and after retirement \
                NEITHER TIER DOES — so the flag names a tier that will not exist. ★ This is the exact shape §3 W6.B \
                permits (\"a premise the retirement itself removes\"): the capability is not lost, it is dissolved. \
                ⇒ accept the refusal permanently, and delete the flag from the reference's own surface when TS goes."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--rung-concurrency runs replica rungs in PARALLEL worker threads; the native --replica driver is the \
                SERIAL rung path (--rung-concurrency 1) only — deferred-by-name.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--rung-concurrency > 1` (the PARALLEL replica rung path)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--adapt-ladder adapts the REPLICA temperature ladder and has no meaning without --replica.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--s-coup / --ladder-coup configure the replica COUPLING tempering axis (T_coup), which the \
                native --replica driver does not temper — deferred-by-name. They are MEASURED inert on the \
                reference without --sample-tkfdp, so the axis, not the flags, is the missing piece: it needs the \
                TKF-DP sub/coupling likelihood decomposition exposed per rung.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--s-coup` / `--ladder-coup`"),
            size: Some(PortSize::M),
            why: Some("⛔ ✔ MEASURED 2026-12-21: `--s-coup` is INERT on the REFERENCE without `--sample-tkfdp` — a \
                plain `--replica --rungs 3` protein run at `-n 200` is BYTE-IDENTICAL with and without it. The \
                coupling axis only exists when a TKF-DP cluster coupling term is resident, so porting these two \
                flags ALONE would be a declaration nothing reads (the `slot_names()` shape), and any gate written \
                for them without `--sample-tkfdp` would be vacuous by construction. ★ That independently CONFIRMS \
                the Phase-6 sizing note (I14's premise is FALSE: the decomposition is the THIRD constraint) \
                from the opposite direction. ⚠ THE CLAIM THAT FOLLOWED WAS FALSE WHEN WRITTEN and is corrected here: \
                it said `--sample-tkfdp` × `--replica` 'ships (2026-12-21)'. It did NOT — that composition stayed \
                REFUSED until 2026-12-26, when it was lifted on a measured cut. ★ It ships NOW, so the first two \
                constraints really are gone, and the row was re-measured on 2026-12-26 with the composition live. \
                ⛔⛔ RESULT: `--s-coup` is STILL INERT on the reference, and the reason is MEASURED and is NOT \
                'the axis is absent'. At `--sample-tkfdp --replica --rungs 3 --swap-interval 10 -n 40` the \
                reference PRINTS 'coupling axis ON (T_coup 2^(0.7·c))' — the flag is read and the axis enabled — \
                and yet the cold rung's TRACE and `-o` are BYTE-IDENTICAL with and without it, at `--s-coup 0.7` \
                AND again at `--s-coup 1.0 --tkfdp-sigma-h 4` (a strong Potts prior). ★ The acceptance table says \
                why, and it is the `--branch-omega` vacuity class one owner over: the chain is SATURATED — \
                `cluster.reassignColumns` 4/4, `cluster.pottsSlide` 4/4 and swaps 0↔1 at 100 % — and at 100 % \
                acceptance NO tempering axis can flip a decision, so the cut cannot express the feature whatever \
                the axis does. ⇒ the flags are NOT measured useless; they are measured UNOBSERVABLE at every cut \
                tried, and a gate written at any of them would be green against a completely unported axis. \
                ⬜ WHAT A SIZING STILL NEEDS: a cut where the TKF-DP movers and the 0↔1 swap are BELOW 100 %, \
                which at ~233 s per 40 iterations on `lg-c10` means a harder fixture rather than a longer chain. \
                The implementation half is unchanged and small: `tkfdp_sub_logl` already accumulates `f_sub` and \
                `f_coup` SEPARATELY and returns their sum, so exposing the pair is a line; the work is threading a \
                THIRD temperature axis through the rung config and the swap term. ★★★ RE-MEASURED 2026-12-29 ON `dna-c2.json` AND THE UNOBSERVABILITY IS A FIXTURE PROPERTY, NOT THE FEATURE'S. On that fixture (2-class DNA, 8-state blocky, 80 iterations, `--weight-tkfdp-reassign 4 --weight-tkfdp-potts 4`) the chain is NOT saturated — `cluster.pottsSlide` is 21/23, not 4/4 — and `--s-coup` MOVES BOTH the per-iteration trace and `-o`. ✔ AND IT IS NOT AN RNG PHASE SHIFT, which is the confound that would otherwise explain it: `--s-coup 0.7` and `--s-coup 2.0` differ FROM EACH OTHER (46 / 47 / 48 distinct logL for none / 0.7 / 2.0), whereas one extra draw would give every value the SAME output. ⇒ the earlier reading — *'measured UNOBSERVABLE at every cut'* — was true of the cuts TRIED and is FALSE here, so A CROSS-TIER GATE FOR THIS AXIS CAN NOW BE WRITTEN. That does not change the disposition (it was already a funded `Port` row at M) but it removes the obstacle that made the port ungateable, which is the part that mattered. ✅ A side observation that WAS chased, and is REFUTED: the acceptance table is IDENTICAL at `--tkfdp-sigma-h` 1, 8 and 30 (pottsSlide 21/23, reassignColumns 23/23), which reads like the `--branch-omega` vacuity class — but the per-iteration TRACES differ between all three (51/53/53 distinct logL), so the flag is NOT inert. ⇒ an acceptance table is a COARSE readout: identical counts do not imply identical behaviour, because the same NUMBER of accepts can land at different points. Any vacuity claim built on an acceptance table owes a trajectory comparison first."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--leaf-annotations entry '{entry}' must be feature=file",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --leaf-annotations {feature}={file}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{ctx} line {}: expected exactly 2 tab-separated columns, got {}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "the cap>2 TKF-DP dynamic latent field (--sample-dynfield and its --dynfield-* / --weight-dynfield-* \
                companions) is deliberately NOT part of the native port — it is an intentional omission, not a \
                missing feature. Use the TypeScript CLI for dynfield; --sample-tkfdp (the cap-2 Potts column \
                clustering) IS ported.",
            cls: C::DroppedBecause,
            w6b: Some("⛔ the ONE standing owner exception"),
            size: None,
            why: Some("the cap>2 TKF-DP dynamic latent field (`--sample-dynfield` + its 26-flag \
                `--dynfield-*`/`--weight-dynfield-*` family). ★ A PRE-EXISTING owner directive (§0 \"Stays\"), not a \
                loss incurred by this programme — which is why D-C's otherwise-empty DROPPED-BECAUSE column admits \
                exactly this one family. It is also the drop a keyword filter MISSED, which is why this register's \
                population is derived from the source rather than filtered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--ledger-tier '{tier}' is not a known tier (expected wasm-f64 or gpu-f32).",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("a value outside the option's own two-member vocabulary, refused with the vocabulary listed. The \
                class disposes of it."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "cannot read --weights file {wpath}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--weights file {wpath} is not valid JSON: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--summed-out-msa OWNS the indel likelihood factor, so it is mutually exclusive with --mixfrag / \
                --sample-mixfrag / --mixdom / --sample-mixdom / --electric-monk (and the --indel-model selectors \
                that set them)",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--summed-out-msa` owns the indel factor ⇒ exclusive with the other indel owners. A FACTOR-OWNERSHIP \
                exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both \
                tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, \
                cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--align-aux must be 'tkf92' or 'uniform', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--summed-out-model must be 'fixed-pairhmm' or 'tkf92-identity', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--beta-power must be in [0, 1], got {beta_power}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "Error: --weight-fbd-sa (the add/remove-sampled-ancestor move) is not yet supported from the CLI: in \
                a dated time-tree run the move does not yet handle the clock rates or the alignment of the node it \
                removes/reinserts exactly, so it cannot sample the posterior correctly. Leave --weight-fbd-sa at 0 \
                (--fbd-removal-prob below 1 is still accepted; sampled ancestors are then not proposed).",
            cls: C::MirroredRefusal,
            w6b: Some("⛔ NOT a W6.B item — and this CORRECTS the plan's list"),
            size: None,
            why: Some("✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS \
                CLI REFUSES `--weight-fbd-sa 1` with the IDENTICAL message, word for word (the native copied it \
                verbatim). ⇒ MIRRORED, not a capability gap. ⛔ W6.B's prose list names `fbd-sampled-ancestor-move` \
                as an absent PORT item; that is WRONG and this row is the correction. The underlying move is \
                unsupported on BOTH tiers (issue #54: no clock-rate RJ proposal density, and its alignment carry is \
                not an involution), so there is nothing to port — lifting it needs a `\\secref{fbdsa}` amendment, \
                which is a SPEC item, not a port."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--tabulate-time-grid expects \"cMin:ratio:K\" (e.g. 1e-4:1.414:30)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("the F5.10 grid spec's ARITY, and the message is the reference's verbatim \
                (`ts/run-analysis.ts:1226`) — both tiers refuse a spec that is not three \
                colon-separated fields, at exit 1.  ★ This refusal is also what mis-sized the \
                `--tabulate-time-grid` PORT row on its first measurement (2026-11-26), which passed \
                a bare `8` and read the resulting FORMAT complaint as evidence of a missing \
                capability; the row recorded its own error, and the flag was ported 2026-12-23."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--reattach-attach must be likelihood|uniform, got {other}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("a value outside the option’s own vocabulary — the spec's `choices` are [likelihood, uniform] \
                on BOTH tiers, and the flag's own help adds \"NNI/NNIA (symmetric) ... keep their own policies\".  \
                ⚠ This is a DELIBERATE native-stricter divergence, NOT a mirrored validation: ✔ MEASURED \
                2026-12-23, the reference validates enums CENTRALLY in `options-spec.ts` `coerceOption` \
                (`choices.includes(sv) ? sv : s.default`) and FAILS SOFT — it substitutes the default \
                instead of erroring — so `--reattach-attach banana` runs at exit 0 with a trace \
                BIT-IDENTICAL to `likelihood` (seed 7, n=60, thinning 1: sha 7043af879f7aef38 for \
                {banana, nn, likelihood}; `uniform` 446895fab1443955), on the DIRECT and `launch` \
                routes alike.  ★ That measurement is also what \
                RETIRED the `nn` Port row this arm now covers: since the reference cannot reach the nn \
                policy through this flag either, refusing it loses no capability under D-C."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--ess-metric must be alignment|topology|mixed|logL, got {ess_metric}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "validateTreePriorOwnership failed: multiple terms own the tree prior (exponentialBranchLengthPrior, \
                <genealogy prior>) — at most one term may supply the prior over trees and branch lengths: either ONE \
                genealogy prior (coalescent / Yule / birth-death / FBD / MASCO / ...), or the iid-exponential \
                branch-length prior (--bl-prior-rate), never both. In a dated (Mode 2) run branch lengths are \
                DERIVED from node times x clock rates, so --bl-prior-rate would double-count them.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-17 — the NATIVE half of `7f8e2397`'s tree-prior ownership fix, which was TS-ONLY. ✔ MEASURED \
                before this guard: `--time-tree --bl-prior-rate 10` exited 0 natively and WROTE a plausible output \
                file, scoring an iid exponential prior on branch lengths that a dated run DERIVES (`B = ρ·duration`) \
                — a triple-count against the genealogy prior (over durations) and the clock prior (over rates) — \
                where the reference exits 1 naming both owners. ⚠ Only a POSITIVE rate conflicts: `bl_prior_rate <= \
                0` is the documented OFF sentinel, and ✔ both controls still run (`--time-tree` alone, and Mode-1 \
                `--bl-prior-rate` alone). ★ Found by the backstop: seven §29 cells had been RED since 2026-12-15 \
                because they composed exactly this, and their green had come from the behaviour the ownership fix \
                removed."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "tree-less input requires a `#=GF NH` tree for a dated (--time-tree) analysis",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--indel-kappa-max must be in (0, 1], got {indel_kappa_max}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "gammaIidRateMixture: K must be an integer ≥ 1, got {gamma}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-mutsel-sites requires a positive integer number of profiles K, got '0'.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-gy-omega requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-mutsel requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mutsel-fitness must be 'aa' or 'codon', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mutsel-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '{s}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--final-target is not supported with --summed-out-msa (TS refuses this combo).",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--final-target × --summed-out-msa`: the message itself records that TS refuses the same \
                combination. MIRRORED ⇒ no capability loss. ⚠ Its sibling at :831 is NOT mirrored for every operand \
                — see that row."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--final-target is not supported with a substitution-owner/sampler plugin (both would claim the \
                substitution factor{}). Drop the plugin. ; TS validateLikelihoodOverrideOwnership throws ; TS runs \
                this one, but the native composition is a MEASURED native-vs-TS divergence (the profile-mixture \
                proposal seam), so it is deferred-by-name rather than emitting an unreproducible trajectory",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED with `--final-target lg.json --sample-cat`: the \
                reference THROWS from validateLikelihoodOverrideOwnership (exit 1) where the native refuses by name. \
                Both tiers decline the composition, so it is a MIRROR — the native is simply the tier that says \
                which flag is wrong. The native message's own ts_throws conditional already encoded this; the row \
                had not been updated."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--final-target with a rate mixture (--gamma / --invariable) is refused when \
                --weight-slice-branch > 0: the reference's sliceBranch is blind to likelihood-factor overrides \
                (sliceBranchMoveProposal scores makePeeledLogSub on the BASE params.sub), so under a mixture its \
                slice density is the mixture-folded base while its own target is the single-class swap model - a \
                wrong stationary law by ts/factor-registry.ts's own reasoning, which disables sliceBranch for \
                every override FACTOR PLUGIN but does not reach a PluggableFinalTarget. MEASURED: byte-identical \
                cross-tier with no mixture and with --invariable, 40.6 nat apart at iteration 1 with --gamma 4. \
                Drop --weight-slice-branch (its default is 0), or drop the rate mixture. Filed as GitHub issue #77.",
            cls: C::ReferenceDefect,
            w6b: Some("W6.B — the SURVIVING SLIVER of the old `--final-target x --gamma/--invariable` row, which \
                was LIFTED 2026-12-27. That row refused the whole rate mixture; what is refused now is one \
                EXPLICIT OPT-IN move whose default weight is 0. \u{2b50} It is a Port row on the `--beta-power x \
                --summed-out-msa` precedent: the reference RUNS the composition, so this is a NEW NARROWING \
                rather than a mirror \u{2014} but matching it would mean sampling a law the reference's own registry \
                documents as wrong. Sized S because the fix is upstream and one line: `ts/factor-registry.ts:74` \
                already unions `disablesMoves: ['sliceBranch']` into every `override-single-class` factor \
                plugin; a `PluggableFinalTarget` simply is not a plugin, so the rule never reaches it. When the \
                reference disables sliceBranch under `finalTarget`, this refusal is lifted and the cell becomes \
                an ordinary parity cell."),
            size: None,
            why: Some("\u{2714} THE MIXTURE COMPOSITION IS PORTED \u{2014} 12 of 12 cross-tier cuts BYTE-IDENTICAL on the \
                per-iteration TRACE *and* `-o` (`--gamma 4` / `--invariable` / both, 4 seeds, 120-200 \
                iterations, plus mover-forced and `--gtr` cuts), strongly non-vacuous: alphaSlide up to 32/39 \
                and pInvSlide 29/36 accepted, ACCEPTING AND REJECTING, 28-76 distinct logL per cut. \
                \u{26d4} THE OLD ROW NAMED THE WRONG BLOCKER, and that is the reusable half. It said the two peel \
                roles 'share one observation table whose width is peel_blocks*A', and prescribed the B3 \
                obs-table derivation. \u{2714} MEASURED FALSE: `obs_table` and `scorer_table` have been SEPARATE \
                FIELDS since B3 and merely held equal values, so `resync_obs_tables` can derive the TARGET's at \
                C=1 and the PROPOSAL's at C=K \u{2014} and on a canonical-residue fixture neither is rebuilt at all \
                (`rederive_blocks` returns `None` for the legacy family, whose replication branch serves any C). \
                \u{26d4}\u{26d4} WHAT ACTUALLY BLOCKED IT was SIX HAND-SPELLINGS of the TARGET's substitution \
                identity across FOUR distinct expressions, each reading the CHAIN's mixture while its own \
                sibling read the target space: `MoveCtx::sub_factor()` (which built `SubFactor` from \
                `self.q`/`self.pi`/`self.sub.mix` while `target_likelihood` read `spaces.target().table()`), \
                `apply_score_accept` (a loose `(q, pi, sub, table)` used at exactly one line), `run.rs`'s \
                `final_log_sub_untempered` readout, and all THREE indel slides. Inert for every shipped \
                config because the spellings agreed; a SILENT WRONG ANSWER the moment `--final-target` made \
                them differ. \
                \u{2605} The DIAGNOSIS is worth more than the fix: the first repair MOVED the first divergence (rows \
                9->17, 3->15) instead of closing it \u{2014} this estate's recorded signature for 'the change reaches \
                one consumer of the quantity and not another; enumerate the consumers'. \
                \u{26a0} The decisive measurement was a 2x2: a FROZEN history with only the mixture mover running \
                (alphaSlide 23/25, pInvSlide 22/25 accepted) reports a CONSTANT logL on BOTH tiers, proving the \
                swap target genuinely ignores the mixture; and a realign with the mixture FROZEN is \
                byte-identical. Only the combination diverged. \
                \u{26a0} A per-move isolation named sliceBranch \u{2014} but note its realign cells were VACUOUS \
                (`alignBranch` reached 1 distinct logL in 60 iterations even at weight 8: a full-envelope Gibbs \
                realign accepts and lands back on the same alignment on this fixture), so their SAME proved \
                nothing and the default-weight sweep remains the load-bearing gate."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--final-target alphabet '{}' must match -m alphabet '{}'.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        // ★★★ SPLIT OUT of the `--rate4site × OWNER` row on 2026-12-29: no longer UNMEASURED, and the
        //   measurement inverted the expectation — see `why`.
        Row {
            file: "commands/mcmc.rs",
            message: "--rate4site with --sample-tkfdp is refused by name: ✔ MEASURED 2026-12-29 on a fixture where BOTH tiers complete in ~2 s (a 2-class DNA mixture, 40 iterations — the budget problem that kept this UNMEASURED is solved, not the gap). The REFERENCE reports INFORMATIVE per-site rates (4 distinct values, 0.521..0.549) while this binary reports the Γ-grid mean 1.000000 at EVERY site, i.e. the PRIOR. ⚠ Two of the three sidecars (-lo/-hi) are BYTE-IDENTICAL, so only the MEAN is wrong and an exit-code check would pass. Deferred-by-name. ⛔ Unlike its four siblings in the shared refusal below, this one is NOT a shared reference property: the reference is the informative tier, so this IS funded work under D-C. Use --rate4site without --sample-tkfdp.",
            cls: C::Port,
            w6b: Some("★★ A NEW W6.B ENTRY, and it is a row the register PREDICTED the shape of but got the SIGN of wrong. The `--rate4site × OWNER` row recorded `--sample-tkfdp` as kept on MISSING EVIDENCE — *'it needs a FIXTURE on which both tiers complete within budget … build one, and if the sidecars agree it simply becomes a parity cell'*. ✔ The fixture was built (`dna-c2.json`, for the `--tkfdp-realign` gate) and both tiers now finish in ~2 s, so the budget half is solved — but the sidecars DISAGREE and the native is the uninformative tier. ⇒ a parity cell was the expected outcome and a funded Port row is the measured one. Size S-to-M: the `-lo`/`-hi` sidecars already agree byte-for-byte, so the machinery is present and only the MEAN is wrong."),
            size: Some(PortSize::S),
            why: Some("✔ MEASURED 2026-12-29 on `dna-c2.json` (a 2-class DNA mixture, 8-state blocky — built for the `--tkfdp-realign` cross-tier gate), 40 iterations, BOTH TIERS UNDER 2.1 s:\n        reference  rate_mean = 0.521141 / 0.525113 / 0.543059 / 0.548597   INFORMATIVE (4 distinct)\n        native     rate_mean = 1.000000 at EVERY site                      the Γ-grid mean = the PRIOR\n★★ THIS INVERTS WHAT THE SHARED ROW EXPECTED. Its four other members report a FLAT 1.0 on BOTH tiers, which is why they are a `ReferenceDefect` — a shared property of the reference's design. `--sample-tkfdp` was grouped with them on the assumption that it behaved the same and merely could not be measured. It does not: the reference is informative here, so refusing NARROWS a capability the reference has. ⚠⚠ AND TWO OF THE THREE SIDECARS ARE BYTE-IDENTICAL (`-lo`, `-hi`), so ONLY THE MEAN IS WRONG — an exit-code, file-existence or two-of-three check would have called this composition fine. The discriminating instrument is the MEAN's distinct-value count, not the files' presence. ★ WHAT UNBLOCKED IT WAS A FIXTURE, NOT A TECHNIQUE: the same comparison on `lg-c10` exceeds 900 s on both tiers (~15–60 s per iteration), which is why this sat unmeasured for days. An 8-state blocky instead of a 200-state one cost twenty lines of generated JSON. ⬜ The register's other 'unaffordable' TKF-DP cuts — the `--replica × --sample-tkfdp` carry above all — should be re-probed on it. ⚠ The inline comment this split replaces read *'--sample-tkfdp — kept, and it is MIRRORED anyway: both tiers refuse it without a profile-mixture model'*, which is true of the PRECONDITION and says nothing about the composition WITH a model — the question the row was actually about."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--rate4site with --sample-site-omega / --sample-mutsel-sites / --branch-site-omega / \
                     --sample-cmixture is deferred-by-name, and the reason is NOT a cross-tier \
                     divergence: ✔ RE-MEASURED 2026-12-24 on a DISCRIMINATING codon fixture (50 sites, \
                     17 distinct rates under --sample-gy-omega), all three sidecars are BYTE-IDENTICAL \
                     to the reference under every one of these owners — and under all four the readout \
                     is FLAT at EXACTLY 1.0, the Γ-grid mean, i.e. the PRIOR. Both tiers report the same \
                     uninformative number, so this is a SHARED property of the reference design, not a \
                     port gap; a plausible-looking per-site report carrying NO information is strictly \
                     worse than a refusal, which is why it stays one. ⚠ --sample-tkfdp is kept for a \
                     DIFFERENT and weaker reason: it is UNMEASURED — given a profile-mixture model BOTH \
                     tiers exceed a 900 s budget on every fixture tried, so no comparison exists. \
                     ★ --branch-omega was LIFTED in the same pass: it is the one owner here that stays \
                     INFORMATIVE (9 distinct rates, 0.377..2.183) and is byte-identical on all three \
                     sidecars. ★ It IS supported with --sample-cat / --sample-raser[-persite] / --partition / \
                     --mixdom / --sample-mixdom, and a plain or rate-mixture model (--gamma / \
                     --invariable / --gtr / --sample-gy-omega / --sample-mutsel).",
            cls: C::ReferenceDefect,
            w6b: Some("W6.B RE-MEASURED 2026-12-24 and RE-SIZED: the owner list is no longer the question. \
                ⛔ THREE of the five stated causes did not survive contact, and all three were ONE defect — \
                the `--rate4site` readout built its obs table from `gaps_as_missing` ALONE where the engine \
                uses `gaps_as_missing || extended_obs`, so any input carrying a degenerate residue scored \
                every column at −∞ for every rate category and the posterior normalisation produced NaN. \
                That is fixed (see `engine_rate4site_report`), and with it fixed `--branch-omega` is LIFTED. \
                ⇒ what remains owed is NOT a port: for the four surviving owners the two tiers are \
                BYTE-IDENTICAL and both report a FLAT 1.0, so the work is a DECISION about whether an \
                uninformative per-site report should be emitted at all — an owner-level posture call, not \
                an implementation. `--sample-tkfdp` is the one genuinely open item and it is open only \
                because it is UNMEASURED."),
            size: None,
            why: Some("✔ RE-MEASURED 2026-12-24 against a DISCRIMINATING fixture, which is what the earlier \
                pass lacked: a 4-taxon codon alignment with four CONSERVED and four VARIABLE codons yields \
                50 sites and 17 distinct rates (0.426..2.077) under `--sample-gy-omega`. ⛔ The previous \
                measurement used a fixture of four near-IDENTICAL sequences, where the readout is FLAT for \
                every owner — so a 3-of-3 sidecar match there compared two constant files and proved \
                nothing. ✔ On the discriminating fixture: `--branch-omega` stays INFORMATIVE (9 distinct, \
                0.377..2.183) and is byte-identical on all three sidecars ⇒ LIFTED. \
                `--sample-site-omega`, `--sample-mutsel-sites` and `--branch-site-omega` report EXACTLY \
                1.000000 at every site — the Γ-grid mean, i.e. the prior — and the REFERENCE reports the \
                same, byte for byte. ⇒ a SHARED property, not a divergence, and the `--sample-cmixture` \
                disposition applies verbatim: a plausible-looking report carrying no information is worse \
                than a refusal. ⚠ `--sample-tkfdp` is UNMEASURED, not mirrored — the row used to say \
                `both tiers refuse it without a profile-mixture model`, and ✔ given one (lg-c10) BOTH tiers \
                simply EXCEED a 900 s budget (ts=143 SIGTERM, rs=124 timeout), so no comparison exists. \
                ⚠ And the three stated causes that were really the obs-table bug: `--sample-mutsel-sites` \
                `emits NaN` (it was the missing disjunct), and branch-(site)-ω `all three sidecars differ` \
                (✔ 2 of 3 were byte-identical even BEFORE the fix — only the mean moved, because the band \
                degrades gracefully to the full grid range). \
                ★★ WHAT WOULD LIFT IT — stated because `C::ReferenceDefect` REQUIRES it: the D-C exception \
                for that class was granted as CONDITIONAL, not permanent, and a row that does not name its \
                exit is the permanent narrowing the directive bars. ⚠ The two halves lift on DIFFERENT \
                events. (1) The three per-column owners: the day the REFERENCE's rate4site becomes \
                INFORMATIVE under them — i.e. stops reporting the Γ-grid mean at every site — this refusal \
                is lifted, and the cross-tier sidecar cells go red by design. ⇒ the exit is a REFERENCE \
                change, not a port, which is exactly why this is not a funded Port row. (2) \
                `--sample-tkfdp` lifts on a cheaper event and is NOT a reference defect at all: it needs a \
                FIXTURE on which both tiers complete within budget (both exceed 900 s on every fixture \
                tried), so it belongs to the fixture corpus — build one, and if the sidecars agree it \
                simply becomes a parity cell."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bmtr-defer-pendant has no effect without --weight-batch-reattach > 0: it is a variant of \
                the batched multiple-try reattachment move, not a move of its own.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: Some("★ THE PORT ROW THIS REPLACES IS CLOSED: `--bmtr-defer-pendant` USED to be a `Port` refusal (the \
                M3b Rao-Blackwellised variant was unported); it ships 2026-12-20 and what survives is a \
                PRECONDITION. ⛔ It is a VARIANT of batchReattach, so with the move at weight 0 the flag would be \
                parsed and silently ignored — the issue-#159 silent-drop class."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bmtr-defer-pendant requires the REALIGNING forward and so cannot be combined with \
                --bmtr-no-realign (the reference refuses the same pair: \"batch.deferPendant requires \
                realign:true\"). The deferred weight is the marginal over the pendant ALIGNMENT; with the \
                alignment carried through there is nothing to marginalise.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B table row — `--bmtr-defer-pendant` (CLOSED 2026-12-20)"),
            size: None,
            why: Some("MIRRORED: ✔ the reference throws on exactly this pair (`mcmc-runner.ts`: \"reattachMTM: \
                batch.deferPendant requires realign:true\"), so refusing it is faithfulness, not a narrowing. \
                ★ The reason is substantive rather than bookkeeping: the deferred weight IS the marginal over \
                the pendant alignment, and `--bmtr-no-realign` carries that alignment through unchanged, so \
                there is no distribution left to sum over."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--weight-cat-topology needs --sample-cat: tkfdpTopology is the DP site-class topology \
                co-sampler, and its forward is scored DECOUPLED so the owner's born-only column repair can \
                re-add the owner's factor. With no CAT owner there is nothing to repair and the move would \
                degenerate into a symmetric nniAlign under another move's name. (The TKF-DP variant of the \
                SAME move is a separate deferral — see --weight-tkfdp-topology.)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: Some("★ THE PORT ROW THIS REPLACES IS CLOSED: `--weight-cat-topology` USED to be a `Port` refusal \
                (the move was unported); `\\secref{cat-topology}` tkfdpTopology now ships for the CAT owner, so what \
                survives is a PRECONDITION — the move is CAT-gated on BOTH tiers, and with no owner there is no \
                repair to fire. ⛔ The engine REFUSES rather than degenerating: TS's own note is that without a \
                repair term the move \"degenerates to a plain symmetric NNIAlign\", and a run whose acceptance \
                table reports `tkfdpTopology` while a different move produced the trajectory is the worse \
                failure. ⚠ The TKF-DP variant of the SAME move stays a Port row of its own: it additionally \
                needs `repair_bookkeeping`/`annealed_repair`, ✔ MEASURED absent.                 ★★ AUDITED 2026-12-29 (port-debt I-43), AND THE CLASS'S STATED JUSTIFICATION IS FALSE FOR THIS                 ROW — in the HARMLESS direction. `Precondition` means *'the reference requires the same, so                 refusing narrows nothing'*. ✔ MEASURED: the reference does NOT require it — it RUNS at exit 0                 — but SILENTLY IGNORES the flag, with the per-iteration trace BYTE-IDENTICAL with and without                 `--weight-cat-topology 1`. ⇒ the row's CONCLUSION holds (refusing narrows nothing real) while                 its stated REASON does not, and the native is the stricter and better tier. ★ It corroborates                 this row's own argument from the other side: the reference AGREES the move is meaningless                 without its owner, and expresses that by discarding the flag silently instead of saying so."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--iterations must be a positive finite integer.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-16 — ✔ MEASURED: `-n 0` ran natively at exit 0 and WROTE AN OUTPUT FILE from a chain that \
                never executed; the reference refuses with this exact sentence. ⚠ It was first probed as \
                already-refused: the probe argv ALREADY carried `-n`, and clap's duplicate-argument error is exit 2, \
                which reads like a refusal until you read the message."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--thinning must be positive",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-16 — ✔ MEASURED: `--thinning 0` ran natively at exit 0 where the reference refuses by name. \
                Same duplicate-argument probe artifact as `--iterations` above, found the same way."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{term}: {param} must be >= 1, got {v} (set via {flag})",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-16 — the owner-gated COUNT guard, six rows, each mirroring its reference term's own wording. \
                ⛔ TWO of them started as a PANIC: `--sample-raser --raser-classes 0` and `--sample-raser-persite \
                --raser-classes 0` exited 101 on an ordinary command line. The other FOUR were silent: ✔ MEASURED, \
                `--bdsky-intervals 0` / `--bdsir-intervals 0` / `--bdmm-intervals 0` / `--masco-ne-intervals 0` each \
                ran natively at exit 0 (3-4 distinct logL over 20 iterations, empty stderr) where the reference \
                refuses by name — zero intervals is not a coarse skyline, it is NO skyline, and the per-interval \
                rate vectors are empty. ⛔ NOT a blanket \"every count must be >= 1\" rule: ✔ `--site-omega-classes \
                0`, `--raser-persite-grid 0`, `--cat-aux-classes 0`, `--slice-steps 0`, `--pendant-tries 0`, \
                `--bmtr-candidates 0` and `--gtr-block-size 0` ALL run at exit 0 on BOTH tiers, which is why this is \
                a table with an owner predicate per row and an anti-over-refusal control in the gate. ⚠ The two \
                raser rows were standalone `if`s with the same wording and are folded in byte-neutrally, because the \
                census reads the TABLE and a guard beside it is invisible to the check that found the gap."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "moveWeightAdaptInterval must be >= 1; got {adapt_weights_interval} (set via \
                --adapt-weights-interval)",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-16 — ✔ MEASURED: `--adapt-weights --adapt-weights-interval 0` exited **101** (a PANIC on an \
                ordinary command line — the engine divides by the interval) where the reference refuses by name. The \
                reference's wording is kept VERBATIM, including its semicolon and its lack of a `term:` prefix, \
                which is why it has its own `if` rather than a row in the count table whose format string would have \
                to lie about it."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--raser-persite-nu-grid must be comma-separated finite ν ≥ 0, got '{s}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-site-omega requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--site-omega-grid must be comma-separated finite ω ≥ 0, got '{s}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-mutsel-sites requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mutsel-sites-nuc-freqs must be 4 non-negative comma-separated values (A,C,G,T), got '{s}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-omega requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-omega needs at least one foreground taxon name",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-omega-mode must be 'stem' or 'clade', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-omega: foreground taxon '{t}' not found in the tree",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-site-omega requires a codon model (-m <codon.json> with 61 sense codons)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-site-omega needs at least one foreground taxon name",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-site-omega-mode must be 'stem' or 'clade', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--branch-site-omega: foreground taxon '{t}' not found in the tree",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--partition-model must be 'linked-rate' or 'unlinked-gtr', got '{other}'",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--partition-model unlinked-gtr needs a base model whose exchangeabilities are all POSITIVE: the -m \
                model's derived exchangeability {i} of {} is {} (a SPARSE rate matrix — e.g. a codon ECM, which \
                connects only single-nucleotide-change codon pairs). Every category's ρ_k would be seeded at the \
                boundary of its Dirichlet prior, so the chain rejects every proposal and samples nothing while still \
                writing a plausible-looking output (TS dies with \"BranchSliding returned NaN logAccept\" instead). \
                Use --partition-model linked-rate, or a dense base model.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-cmixture requires a profile-mixture model (-m lg-c10.json etc.): {e}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--weight-tkfdp-topology: the TKF-DP half of the tkfdpTopology move is not ported to the \
                native binary (deferred-by-name); --sample-tkfdp is FIXED-topology. ★ Its CAT sibling IS \
                ported (--sample-cat --weight-cat-topology, \\secref{cat-topology}) and the two ARE the same \
                move, but porting one did NOT supply the other: the CAT variant's repair is \
                cat_column_changing_repair, which exists, while this one needs repair_bookkeeping / \
                annealed_repair over the cap-2 partition, which do not.",
            cls: C::Port,
            w6b: Some("W6.B — the TKF-DP half of the tkfdpTopology move. ⛔⛔ RE-SIZED L → M AND A CLAIM CORRECTED \
                2026-12-20: this row used to say the move is \"SHARED with --weight-cat-topology — porting one \
                supplies the other\". ✔ MEASURED FALSE on the day the CAT half shipped. The MOVE is shared and \
                its whole skeleton is now reusable (propose_nni_point, the standalone PGA ratio, the branch-length \
                Jacobian, cat_repair_accept_fold's prior/accept fold); what is NOT shared is the REPAIR, and that \
                is the only part this row still owes."),
            size: Some(PortSize::L),
            why: Some("★ WHAT IS LEFT IS THE REPAIR, NOT THE MOVE. The CAT half shipped 2026-12-20 as \
                `engine/topology/moves.rs::tkfdp_topology_move_cat` (MT = 118), byte-identical to the reference on \
                6 configurations. Its repair hook is `cat_column_changing_repair`; the TKF-DP one is \
                `repair_bookkeeping` / `annealed_repair` over the cap-2 partition (+ the coupling-excess \
                decoupled factor), ✔ MEASURED ABSENT from `rust/src/`. ⚠ So the shape to copy is settled and the \
                remaining work is one repair hook plus its DB gate, which is why the size drops L → M. ⚠ Its two \
                siblings in the same block (`--tkfdp-realign`, `--tkfdp-anneal-rungs`) need the SAME repair and \
                should be taken together with it."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--tkfdp-anneal-rungs (DP-6b annealed column-changing repair) is not ported to the native binary \
                (deferred-by-name)",
            cls: C::Port,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — an annealing schedule over the existing column-changing \
                repair kernel. MEASURED gap."),
            size: Some(PortSize::L),
            why: Some("`--tkfdp-anneal-rungs` (DP-6b annealed column-changing repair) — the TKF-DP co-sampling family. ⚠ \
                The table's `--weight-cat-topology` row says \"+ TKF-DP co-sampling\", so :1255 is ARGUABLY covered \
                there; :1252 and :1258 are not, and the three are one engine capability, so they should be sized as \
                one item rather than three."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-tkfdp requires a profile-mixture model (-m lg-c10.json etc.): {e}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        // ★ THESE FOUR MOVED `commands/mcmc.rs` → `model.rs` ON 2026-12-29, and the `{what}` in the third
        //   is why: the per-class raw-Q extraction gained a SECOND consumer (the plain FIXED
        //   profile-mixture chain beside the cap-2 TKF-DP path), so it became
        //   `model.rs load_cmixture_class_q_raw` rather than a second hand-spelling. The caller is now a
        //   parameter instead of a hardcoded `--sample-tkfdp`.
        Row {
            file: "model.rs",
            message: "read -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "parse -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "-m {model}: {what} needs a profile-mixture model with a 'mixture' array",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "-m {model} per-class dense: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "-m {model} is a profile-mixture model but could not be loaded: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "use either --mixfrag (fixed mixture) or --sample-mixfrag (resampled), not both",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--mixfrag` vs `--sample-mixfrag` — fixed vs resampled, one mixture. A FACTOR-OWNERSHIP exclusion: \
                two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from \
                the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, \
                cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--electric-monk and --mixfrag/--sample-mixfrag both own the indel factor — set at most one",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--electric-monk` vs `--mixfrag`/`--sample-mixfrag` — both own the indel factor. A FACTOR-OWNERSHIP \
                exclusion: two plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both \
                tiers from the same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, \
                cross-checked by `owner_caps_match_plugin_registry` — so neither tier can drift from the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --mixfrag file {spec}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "parse --mixfrag file {spec}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mixfrag file {spec} must contain a numeric \"exts\" array",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mixfrag file {spec} must contain a numeric \"weights\" array",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "invalid MixFrag mixture: {e}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "use either --mixdom (fixed params) or --sample-mixdom (resampled), not both",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--mixdom` vs `--sample-mixdom` — fixed vs resampled params. A FACTOR-OWNERSHIP exclusion: two \
                plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the \
                same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked \
                by `owner_caps_match_plugin_registry` — so neither tier can drift from the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mixdom/--sample-mixdom own BOTH likelihood factors — incompatible with the indel owners \
                (--electric-monk / --mixfrag / --sample-mixfrag)",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--mixdom` owns BOTH factors ⇒ exclusive with the indel owners. A FACTOR-OWNERSHIP exclusion: two \
                plugins claiming one likelihood factor is ill-posed, not unported. ★ DERIVED on both tiers from the \
                same declarations — `checkFactorExclusivity` in TS, `OWNER_CAPS`/the census in Rust, cross-checked \
                by `owner_caps_match_plugin_registry` — so neither tier can drift from the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--mixdom requires the 20-amino-acid PAML residue order '{MIXDOM_D3F1_ALPHABET}' (the bundled d3f1 \
                model's index order); the -m model alphabet is '{alph}' (use -m lg/wag/jtt/dayhoff)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--class-weight-param with --mixdom/--sample-mixdom: the MixDom term-operator weights are fixed \
                inside the bundled d3f1 wire (no CLI flag), so the reference's C_param scaling of its 'param'-class \
                operators cannot be applied at the CLI boundary. Drop --class-weight-param (or use 1); \
                deferred-by-name.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--class-weight-param × --mixdom`: the MixDom term-operator weights are hardcoded inside the bundled \
                d3f1 wire with no CLI flag, so the lever has nothing to scale on EITHER tier. ⚠ W6.B's prose list \
                names `class-weight-param × mixdom` as an absent item; it is really a shared limitation, so the \
                honest disposition is \"expose the MixDom weights first, then the lever follows\" — a MODEL change, \
                not a port."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-ctmc requires at least 2 comma-separated trait states (e.g. \"us,uk,china\")",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-ctmc requires --trait-data <tsv> (a leaf-name<TAB>state map)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --trait-data {tsv_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-data {tsv_path} line {}: expected exactly 2 tab-separated columns (name<TAB>state)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-data {tsv_path}: state {label:?} (taxon {name:?}) is not in --trait-ctmc {states_arg:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-data requires --trait-ctmc <states>",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: Some("★★ AUDITED 2026-12-29 (port-debt I-43) AND THE CLASS'S STATED JUSTIFICATION IS FALSE HERE — in the HARMLESS direction. `Precondition` means *'the reference requires the same, so refusing narrows nothing'*. ✔ MEASURED: the reference does NOT require it — it RUNS to completion at exit 0 — but it SILENTLY IGNORES the flag: the per-iteration trace is BYTE-IDENTICAL with and without it. ⇒ refusing narrows nothing REAL, so the row's conclusion holds while its reason does not, and the NATIVE is the stricter and better tier (the issue-#159 silent-drop class, in the reference). ⚠ Recorded rather than re-classed: it is neither a `MirroredRefusal` (the reference does not refuse) nor a `Port` (there is no capability to gain — the flag does nothing there), and inventing a class for *'the reference accepts and discards'* on two rows would be a worse change than stating the measurement here."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--weight-timevalid-slide/--weight-timevalid-slide-mtm require --time-tree (a dated Mode-2 chain)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--weight-timevalid-slide/--weight-timevalid-slide-mtm require a UCLN clock (they resample per-branch \
                rates) — incompatible with --strict-clock",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--weight-timevalid-slide[-mtm]` require a UCLN clock because they RESAMPLE per-branch rates, which \
                a strict clock does not have. A model precondition, refused identically by the reference. ⚠ \
                CLAUDE.md records the native upfront refusal being ADDED so the user gets a clear message instead of \
                a missing-term failure deeper in the runner."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{term}: {param} must be {}, got {v} (set via {flag})",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("W6.B, 2026-12-03 — the POSITIVE-FINITE RATE guard over 25 tree-prior rate flags, mirrored from the \
                reference. ⛔ MEASURED: the reference carries 46 named `must be positive finite` refusals and the \
                native carried THREE. A zero or negative Exponential rate is not \"off\" but DEGENERATE — the \
                log-density is −∞ at every state, so the chain FREEZES while exiting 0 and writing a plausible file. \
                Four confirmed CLI-reachable on a 40-iteration chain before the guard: --bd-root-prior 0 (7 → 2 \
                distinct logL), --bd-diversification-prior 0 (→ 2), --yule-lambda-prior 0 (11 → 3), \
                --yule-root-prior 0 (→ 3), all exit 0 with EMPTY stderr. ⚠ SEVEN rows are a DECLARED native-only \
                widening: the reference names a root-age prior only for yuleTerm, so for \
                crBD/FBD/BDSKY/BDSIR/EpiInf/BDMM/MASCO it still fails (exit 1) but with \"produced NaN logAccept\" — \
                no run that works there is refused here; the native is simply the tier that says WHICH flag is \
                wrong. ⛔ NOT a blanket rule: --bl-prior-rate 0 is the documented OFF sentinel and is MEASURED \
                unchanged from the no-flag chain, which is why the guard is a table with a drift census \
                (commands::mcmc::rate_guard_census) rather than a loop. ★ REWORDED + WIDENED 2026-12-15/16: the \
                message is now DERIVED from the row's DOMAIN (`dom.wording()` — positive finite / positive / in \
                [0,1] / in [0,1)), and the table grew from 6 to 12 rows each carrying an `owner_on` predicate, \
                because moving a row out of its owner's `if` made the native refuse `--cat-alpha 0` where the \
                reference exits 0 — a NARROWING introduced by the guard itself. Six MORE degenerate-parameter gaps \
                were measured live, two of them FROZEN CHAINS at exit 0. A second site (the Mode-2 wire) shares the \
                wording."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bdsky-change-times: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bdmm requires --bdmm-deme-data <tsv> (a leaf-name<TAB>type map)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --bdmm-deme-data {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bdmm-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>type)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bdmm-deme-data {path}: type {label:?} is not in the type set {types:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-ne-change-times: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco requires --masco-deme-data <tsv> (a leaf-name<TAB>deme map)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --masco-deme-data {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-deme-data {path}: deme {label:?} is not in the deme set {demes:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-ne: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-ne needs {k} (per-deme) or {} (per-interval-per-deme) values, got {}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-migration: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco-migration needs {n_off} values (K(K-1) off-diagonal), got {}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--seir-phydyn requires --seir-phydyn-deme-data <tsv> (a leaf-name<TAB>deme map)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --seir-phydyn-deme-data {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--seir-phydyn-deme-data {path} line {}: expected exactly 2 tab-separated columns (name<TAB>deme)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--seir-phydyn-deme-data {path}: deme {label:?} is not in the deme set {demes:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--seir-phydyn-population: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--seir-phydyn-population needs exactly K={k} values, got {}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--bdmm-change-times: bad number {x:?}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "read --dates {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--dates {path} line {}: expected exactly 2 tab-separated columns (name<TAB>date)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--dates {path} line {}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{term}: logSd must be positive finite, got {sd}",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("ADDED 2026-12-02 because the native was the PERMISSIVE tier — the more dangerous direction. ✔ \
                MEASURED: `--time-tree --clock-sd 0` exited 0 natively and ran a COMPLETELY FROZEN chain (20 \
                iterations, ONE distinct logL) writing a plausible output file, while the reference throws \
                `uclnClockTerm: logSd must be positive finite, got 0` at term construction. MECHANISM: \
                `lognormal_log_density` returns −∞ for sigma ≤ 0, so the clock prior is −∞ at every state and every \
                proposal rejects. The refusal MIRRORS ts/timetree/clocks.ts:118 word for word, so no capability is \
                narrowed; it replaces a silent frozen chain with the reference's own message."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{term}: logMean must be finite, got {m}",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("The sibling of the logSd guard above, mirroring ts/timetree/clocks.ts:121. ⚠ Both messages carry the \
                REFERENCE term name (strictClockTerm under --strict-clock, uclnClockTerm otherwise) because that is \
                the string a user grepping for the TS error will have, and because an exit code cannot say which \
                guard fired."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--time-tree: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--calibrate-correction currently supports only the default constant-size coalescent tree prior; drop \
                the tree-prior flag or --calibrate-correction.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED with `--time-tree --yule --calibrate ... \
                --calibrate-correction`: the reference refuses with the IDENTICAL sentence. A MIRROR, not a gap. The \
                underlying limitation is real on BOTH tiers (the Heled-Drummond marginal is derived only for the \
                constant-size coalescent), so lifting it is a SPEC item, not a port item."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--calibrate '{one}': family '{fam}' needs {needed} finite parameter(s) (and a finite offset)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--calibrate '{one}': unknown family '{fam}' (lognormal|exponential|gamma|uniform|normal)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--date-uncertainty requires --dates (the point date each prior is centred on)",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--date-uncertainty '{raw}': leaf {name:?} has no --dates entry",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--date-uncertainty '{raw}': uniform needs a positive half-width, or two increasing date bounds lo,hi",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--date-uncertainty '{raw}': normal needs a positive sd",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--date-uncertainty '{raw}': unknown family {fam:?} (uniform|normal)",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "the initial tree does not make constrained/calibrated clade '{name}' monophyletic; supply a \
                conforming starting tree.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("the start-of-run monophyly conformity check. PORTED FROM TS (`firstNonConformingClade`) in Tranche \
                0, where its absence let an unsatisfiable `--constraint` produce a plausible-looking output file \
                from a run that sampled NOTHING. MIRRORED."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--time-tree × --mixdom/--sample-mixdom: the TypeScript reference currently throws here \
                (\"withIndelOrdering(mixdom): the 'indel.ordering' slot is unset\" — the Mode-2 partial-resumeExtra \
                pre-seed does not re-seed the wrapper-owned slot), so a native run could not be reproduced. Refused \
                by name until that is fixed; the engine itself supports the composition.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B"),
            size: None,
            why: Some("`--time-tree × --mixdom/--sample-mixdom` (TS throws: the `indel.ordering` slot is unset). The native \
                refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the \
                capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so \
                the refusal cannot outlive its reason."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--time-tree × --summed-out-msa: the TypeScript reference currently throws here \
                (\"withAncestralSeqs(...): the 'ancestral.sequences' slot is unset\" — the Mode-2 \
                partial-resumeExtra pre-seed does not re-seed the wrapper-owned slot), so a native run could not be \
                reproduced. Refused by name until that is fixed; the engine itself supports the composition.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B"),
            size: None,
            why: Some("`--time-tree × --summed-out-msa` (TS throws: the `ancestral.sequences` slot is unset). The native \
                refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the \
                capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so \
                the refusal cannot outlive its reason."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--masco and --trait-ctmc both default to the 'phylogeography.deme' leaf annotation. MASCO owns that \
                (the deme structuring the genealogy); give the trait CTMC a DISTINCT annotation with --trait-kind \
                <key> (e.g. --trait-kind trait.host) so the two read separate per-leaf data.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--masco × --trait-ctmc` both default to the `phylogeography.deme` annotation. Ported FROM TS in its \
                own guard order (Tranche 0) — it closed an INVERSION where the native refused the branch TS runs and \
                ran the branch TS refuses. MIRRORED."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--time-tree × --trait-ctmc: the TypeScript reference currently CRASHES here (an uncaught \
                \"TypeError: Cannot read properties of undefined (reading 'value')\" in ts/phylogeo/trait-ctmc.ts \
                readRate — the Mode-2 partial-resumeExtra pre-seed leaves the trait term's 'trait.rate' slot unset), \
                so a native run could not be reproduced. Refused by name, like --time-tree × --mixdom and × \
                --summed-out-msa. Lifting it needs BOTH the TS seed fix AND moving the engine's trait term-op push \
                ahead of the Mode-2 block (TS registers traitCTMC before the tree prior).",
            cls: C::MirroredRefusal,
            w6b: Some("W6.A-1 (the TS Mode-2 wrapper-slot crash), not W6.B"),
            size: None,
            why: Some("`--time-tree × --trait-ctmc` (TS crashes with an uncaught TypeError in `readRate`). The native \
                refuses rather than emit a trajectory the reference cannot produce. ⇒ NOT a capability loss: the \
                capability does not exist on either tier. ★ Each is pinned by a gate that FAILS when TS is fixed, so \
                the refusal cannot outlive its reason."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--summed-out-msa × --sample-indel is refused by name: {SUMMED_OUT_INDEL_WHY}",
            cls: C::ReferenceDefect,
            w6b: Some("W6.B table row — `--summed-out-msa × OWNER`, the `--sample-indel` member. ★ PULLED OUT of the templated loop 2026-12-28: it is the one member that is NEITHER a mirror NOR funded work, and the template appended *\"IS funded work under D-C\"* to a reference defect."),
            size: None,
            why: Some("★★ A REFERENCE DEFECT, NOT A PORT TASK (GitHub #78, filed 2026-12-28), and the port task it USED to be was done first. ✔ The stated blocker — *\"the engine's indel-slide arm scores via `engine_likelihood`, not `summed_out_ell`, so new_ll − cur_ll would mix two targets\"* — was ACCURATE and is FIXED: the arm now routes through `chain_target`, which hands λ/μ/r to `summed_out_target`. ⛔ With it fixed the composition RUNS natively at exit 0 and STILL diverges on the per-iteration TRACE in 6 of 6 cross-tier cuts, `-o` IDENTICAL in all six. ✔ LOCALISED: the five structural move counts agree EXACTLY (alignBranch 4/5, alignNode 2/7, alignSubtree 7/10, branchSlide 12/12, treeScale 5/6) while TERM-OP accepts do not — native 17/20 against the reference's 12/20, the SAME proposals with a different accept ratio — and the first differing row moves the logL by ONE ULP with the alignment length and tree unchanged. ★★ MECHANISM: a reference cache whose key omits a dependency. `withAncestralSeqs` keys its auxiliary cache on `p.sub` IDENTITY (ts/ancestral-target.ts:139) and `AlignmentAuxiliaryForwardCache` FREEZES `this.params` at construction while keying entries on `(neutral, t, x, y)` with NO params at all (ts/alignment-auxiliary.ts:143,185,194); an indel slide changes `p.indel` and not `p.sub`, so the reference scores P(align|seqs) at the INITIAL rates for the whole run and its TARGET never responds to the rates it samples. ⛔ WHAT WOULD LIFT IT: a fix to GitHub #78 — include the indel params in the cache identity (key `cacheFor` on the whole `params`, or add λ/μ/r to `forwardCacheKey` and stop freezing `this.params`). The day that lands, the `native-cli-summed-out-claimants` cell pinning the reference's divergence goes red and this narrowing is lifted DELIBERATELY rather than forgotten. ⚠ The native's target-aware arm is KEPT — ✔ MEASURED byte-neutral across 12 `--sample-indel` configurations (20-87 distinct logL each) plus the 44-config shared-tree sweep."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--summed-out-msa × {flag} is refused by name: {why}. Deferred-by-name. ⛔ Unlike its mirrored siblings this one IS funded work under D-C: the REFERENCE RUNS it (MEASURED 2026-12-26, exit 0), so this binary is the narrower tier here. {SUB_CLAIMANT_FIX}",
            cls: C::Port,
            w6b: Some("W6.B table row — the summed-out ancestral overlay composed with a claimant. ★★ RE-MEASURED \
                ON BOTH TIERS 2026-12-26 and NARROWED from SIXTEEN entries to FOUR: `--sample-cmixture`, `--gamma`, \
                `--invariable`, `--sample-indel`. The other twelve entries (thirteen flags) are MIRRORS and moved to \
                their own `mirrored-refusal` row. Re-sized L → M."),
            size: Some(PortSize::M),
            why: Some("\u{26d4}\u{26d4} THE ROW WAS ONE TEMPLATED `Port` OVER SIXTEEN ENTRIES AND ONLY FOUR ARE GAPS. \
                \u{2714} MEASURED ON BOTH TIERS 2026-12-26, each with its own CONTROL run first. REFERENCE: twelve \
                entries REFUSE \u{2014} `validateLikelihoodOverrideOwnership` throws 'Likelihood factor \
                substitution-felsenstein has overrides registered by multiple terms (summedOutFixedPairHMM, \
                <owner>)' as an UNCAUGHT Node exception with a 5-frame stack trace \u{2014} while `--sample-cmixture`, \
                `--gamma`, `--invariable` and `--sample-indel` RUN at exit 0. NATIVE, with this loop lifted: \
                `--sample-cat` / `--sample-site-omega` / `--sample-mutsel` / `--sample-mutsel-sites` / \
                `--sample-gy-omega` / `--branch-omega` / `--branch-site-omega` / `--partition` / \
                `--sample-tkfdp` RUN AT EXIT 0; `--sample-raser` and `--sample-raser-persite` PANIC on an \
                obs-table coherence assert; `--sample-cmixture` PANICS at `align/moves.rs:744` (NaN acceptance \
                ratio). \u{26d4}\u{26d4} SO THE MIRROR IS LOAD-BEARING, WHICH IS THE OPPOSITE OF WHAT THE ROW'S \
                CLASS IMPLIED: for NINE of the mirrored members this guard is the ONLY thing stopping the native \
                emitting a trajectory the reference cannot produce, so 'the reference refuses anyway, drop the \
                guard' would be the defect rather than the cleanup. \u{2605} THE FOUR THAT SURVIVE each have a \
                NAMED blocker: `--sample-cmixture` needs the summed-out realign fold for a profile-mixture owner \
                (and is the one claimant that is still a gap, because a C-mixture is `folded-exclusive` \u{2014} it \
                folds into `params.sub` rather than registering an override, so the reference's \
                override-ownership check never fires); `--gamma` / `--invariable` need a MIXTURE ancestral \
                density (the engine's `needs_trivial_mix` row); `--sample-indel` needs a summed-out-aware \
                indel-slide arm (the #86/#90D wrong-factor class). \u{26a0} The W6.A-2 template still holds for \
                all four \u{2014} its two defects were both in the SCORING \u{2014} but it is now FOUR scoring questions, \
                not sixteen. \u{2605}\u{2605}\u{2605} AND THE FOURTH GAP, `--sample-indel`, IS A REFERENCE DEFECT RATHER THAN A PORT TASK (GitHub #78, filed 2026-12-28). \u{2714} Its stated blocker was ACCURATE and was FIXED: the indel-slide arm now routes through `chain_target`, which hands \u{3bb}/\u{3bc}/r to `summed_out_target`. \u{26d4} The composition then RUNS natively and STILL diverges on the per-iteration TRACE in 6 of 6 cross-tier cuts, with `-o` IDENTICAL in every one. LOCALISED rather than guessed: all five structural move counts agree EXACTLY cross-tier (alignBranch 4/5, alignNode 2/7, alignSubtree 7/10, branchSlide 12/12, treeScale 5/6) while TERM-OP accepts do not \u{2014} native 17/20 against the reference's 12/20, i.e. the SAME proposals with a different accept ratio \u{2014} and the first differing trace row moves the logL by ONE ULP with the alignment length and tree UNCHANGED. MECHANISM: `withAncestralSeqs` keys its auxiliary cache on `p.sub` IDENTITY (ts/ancestral-target.ts:139) and `AlignmentAuxiliaryForwardCache` FREEZES `this.params` at construction while keying entries on `(neutral, t, x, y)` with NO params at all (ts/alignment-auxiliary.ts:143,185,194) \u{2014} an indel slide changes `p.indel` and not `p.sub`, so the reference scores P(align|seqs) at the INITIAL rates for the whole run and its TARGET never responds to the rates it is sampling. \u{21d2} matching it means reproducing a stale-cache target, i.e. sampling a law the reference does not intend \u{2014} the `--beta-power \u{d7} --summed-out-msa` precedent. Refused by name; the target-aware arm is KEPT because it is correct and byte-neutral for every reachable config. \u{26a0} So this row's remaining gaps are THREE, not four, and all three are the SAME question: `--gamma` / `--invariable` / `--sample-cmixture` are the single-class-v1 mixture ancestral density."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--summed-out-msa \u{d7} {flag} is refused by name: {why}. \u{2714} MEASURED 2026-12-26: the REFERENCE REFUSES this composition too \u{2014} `validateLikelihoodOverrideOwnership` throws \"Likelihood factor 'substitution-felsenstein' has overrides registered by multiple terms\" \u{2014} so this is a MIRROR, not a capability this binary lacks, and it is the better-worded tier (one named line against an uncaught Node stack trace). \u{26d4} The refusal is LOAD-BEARING, not decorative: with it lifted this binary RUNS most of these compositions at exit 0, i.e. it would emit a trajectory the reference cannot produce. {SUB_CLAIMANT_FIX}",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item \u{2014} SPLIT OUT of the `--summed-out-msa \u{d7} {flag}` Port row on 2026-12-26, when \
                a both-tier re-measurement showed twelve of its sixteen entries are MIRRORS rather than capability \
                gaps. Nothing is owed for these."),
            size: None,
            why: Some("\u{26d4}\u{26d4} THESE TWELVE ENTRIES (thirteen flags) WERE CLASSED `Port` \u{2014} i.e. FUNDED WORK \
                \u{2014} FOR WEEKS, AND THE REFERENCE REFUSES EVERY ONE OF THEM. \u{2714} MEASURED 2026-12-26 with a \
                CONTROL run first for each: `--sample-cat` / `--sample-raser` / `--sample-raser-persite` / \
                `--sample-site-omega` / `--sample-mutsel` / `--sample-mutsel-sites` / `--sample-gy-omega` / \
                `--branch-omega` / `--branch-site-omega` / `--partition` / `--sample-tkfdp` all exit 1 on the \
                reference from `validateLikelihoodOverrideOwnership` (both terms claim the \
                `substitution-felsenstein` override), and `--mixdom` / `--sample-mixdom` refuse there too. \
                \u{2605} THE NATIVE IS THE BETTER TIER, the `--weight-timevalid-slide` shape: the reference's \
                refusal is an UNCAUGHT Node exception \u{2014} the `throw` source line with a caret, five stack \
                frames and a `Node.js v20` footer \u{2014} where this binary prints one named sentence. \
                \u{26d4}\u{26d4} AND THE GUARD IS LOAD-BEARING RATHER THAN REDUNDANT, which is the half a reader \
                would get wrong from the class alone: \u{2714} with the loop lifted, NINE of these members RUN \
                AT EXIT 0 natively (cat / site-omega / mutsel / mutsel-sites / gy-omega / branch-omega / \
                branch-site-omega / partition / tkfdp), so deleting the refusal on the ground that 'the \
                reference refuses anyway' would let this binary emit a trajectory the reference cannot produce. \
                Two more (`--sample-raser`, `--sample-raser-persite`) PANIC on an obs-table coherence assert, so \
                the guard is also the only clean exit for them. \u{26a0} The `--mixdom` entry is UNREACHABLE in \
                practice and kept for completeness: MixDom claims the INDEL factor too, so the `owns_indel` \
                exclusivity check fires first and a user sees that message instead."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--sample-tkfdp × --gamma/--invariable: TKF-DP owns the substitution factor and its cap-2 site \
                classes ARE the mixture, so a folded +Γ/+I rate mixture would double-count (and does not terminate). \
                Deferred-by-name. Drop --gamma/--invariable, or use a rate mixture without --sample-tkfdp.",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--sample-tkfdp × --gamma/--invariable`: TKF-DP owns the substitution factor and its cap-2 site \
                classes ARE the mixture, so a folded +Γ/+I rate mixture is ill-posed rather than unported — hence \
                composition-guard, not port. ⚠ CLAUDE.md records `--sample-tkfdp --gamma 4` as a \"clean \
                TS-identical refusal\", which would make it MIRRORED as well; NOT re-measured today, and the \
                register records the question rather than guessing. ⛔ It is deliberately NOT sized: sizing it would \
                assert it is a funded port, which is the thing in doubt."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--electric-monk turns the indel model OFF — there are no indel rates to sample (drop --sample-indel)",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--electric-monk × --sample-indel`: the indel model is OFF, so there are no rates to sample. The \
                reference refuses the same composition. MIRRORED."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{flag} is NaN: total move weight must be a positive finite number and no move weight may be NaN (a \
                NaN weight poisons the move-selection normalizer, so no move can be drawn). Pass a finite value.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--adapt-objective '{o}' is not recognized (expected 'esjd' or 'mixed')",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--indel-kappa-max {indel_kappa_max}: the model's initial indel ratio κ=λ/μ={kappa_init:.6} is \
                already ≥ the U(0,{indel_kappa_max}) prior bound, so the initial state is out of support. Raise \
                --indel-kappa-max above {kappa_init:.6}, or lower λ relative to μ.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--electric-monk gaps-as-missing wildcards composed with {flag} is deferred-by-name: that owner's substitution peel runs over an m·A COMPOUND alphabet (the RASER rate-class ⊗ residue tensor), and the extended observation table is built over the BASE alphabet, so the Felsenstein leaf fill would index outside it. ✔ MEASURED: lifting this guard on a GAPPED fixture PANICS, and the reference crashes on the same input (`BranchSliding returned NaN logAccept` at iteration 0) while running clean without --electric-monk ⇒ the composition is broken on BOTH tiers and the native is the better one. ⛔ A PROFILE mixture is NOT covered by this reason: B3's `rederive_blocks` derives the table at `peel_blocks()`, so --sample-cmixture is byte-identical and is NOT refused. --electric-monk composes with a single-class model, --gtr, the folded rate mixture (--gamma / --invariable), --sample-cat and --partition.",
            cls: C::MirroredRefusal,
            size: None,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — MEASURED gap at --electric-monk --sample-tkfdp. ⚠ The \
                guard is DECLARED over-broad at the site: --sample-raser / --sample-raser-persite are byte-identical \
                native == TS on GAPLESS input and fail only when the fixed alignment really contains a gap, so part \
                of this row is a NARROWING of the guard rather than a port."),
            why: Some("`gaps-as-missing × m·A`: `--electric-monk` wildcards composed with an owner whose peel runs over a \
                compound alphabet. Part of `owner-fixed-alignment-narrowings`."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "an EXTENDED observed residue in the input (an IUPAC degenerate code, or a `*` placeholder) composed \
                with {flag} is deferred-by-name: that owner's substitution peel runs over the m·A COMPOUND alphabet \
                while the observation table is built over the BASE alphabet, so the Felsenstein leaf fill would \
                index outside it (it previously PANICKED). Use canonical residues with this owner, or drop the \
                owner.",
            cls: C::MirroredRefusal,
            w6b: Some("W6.B RE-CLASSED 2026-12-23 from `port` (UNSIZED) — ✔ MEASURED, the reference does NOT run this \
                composition either, so no capability is lost and no port is owed.  The 2026-12-06 probe that left it \
                unsized used --sample-cat and --sample-tkfdp, and NEITHER can trip the guard: it scans OWNER_CAPS for \
                `composes_with_extended_leaf_obs: false`, which is exactly {--sample-raser, --sample-raser-persite, \
                --summed-out-msa}.  An invalid probe read as the answer."),
            size: None,
            why: Some("✔ MEASURED 2026-12-23 against the reference on an IUPAC-bearing protein fixture (`B` and `X`, 4 \
                taxa, -n 6), with a CANONICAL control of the same shape.  All THREE live-trigger owners CRASH the \
                reference with an uncaught exception and a Node stack trace — --sample-raser \
                \"AlignSubtree returned NaN logHR (kernel bug)\", --sample-raser-persite \"BranchSliding returned NaN \
                logAccept\", --summed-out-msa \"makeTKFLogLikelihood substitution-felsenstein/coupling-excess override \
                returned NaN\" — while the native refuses by name at exit 1.  ✔ The control is what makes that a \
                measurement rather than a broken fixture: on canonical residues all three run at exit 0 and are \
                BYTE-IDENTICAL cross-tier.  ⇒ the composition is broken on BOTH tiers (the reference's own message \
                calls it a kernel bug) and the native is the better tier, which is the \
                `--weight-timevalid-slide` shape.  ⚠ Entangled with W6.A-19 (`uses_extended` read by one of five \
                consumers) — that is the FAITHFULNESS half and it is still open; this row is no longer a capability \
                claim."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-ctmc composed with {flag} is refused: that owner REPLACES both likelihood factors and its carried target cannot carry the additive trait term, so the trait factor would be silently dropped from the carried likelihood and then overwritten by the trait parameter moves. NOTE: no owner is in this class today — the composition is PORTED for --mixdom / --sample-mixdom / --summed-out-msa (port-debt I-21); this guard exists so a FUTURE both-factor owner must declare composes_with_trait deliberately.",
            cls: C::CompositionGuard,
            w6b: Some("★★ NOT A W6.B ITEM ANY MORE — the row was sized L on 2026-12-06 and the work SHIPPED \
                2026-12-27 (port-debt I-21), which is why the class moved Port → CompositionGuard and `port` \
                18 → 17. The sizing's own prescription was right and its magnitudes were twice wrong: it said \
                \"a measured CONSTANT offset of 14.9491 nat (mixdom) and ~100 nat (summed-out)\", re-measured \
                2026-12-26 as ~2.72 / 18-25 nat and DRIFTING, and settled 2026-12-27 as a CONSTANT \
                -2.77996264317232 / -2.77996264317233 — the same number to 1e-14 for two unrelated owner \
                targets, which is what identified it as ONE shared additive factor rather than two per-owner \
                arithmetic errors. ⚠ The row SURVIVES as a guard with an EMPTY membership, not as funded \
                work: it mirrors a live engine assert for a FUTURE both-factor owner whose target genuinely \
                cannot carry the term."),
            size: None,
            why: Some("\u{2605}\u{2605} PORTED 2026-12-27 \u{2014} the composition RUNS and is BYTE-IDENTICAL to the reference; \
                this row is RE-CLASSED `Port` \u{2192} `CompositionGuard` because the work it tracked is DONE and \
                its membership is now EMPTY. \u{2714} MEASURED: 10 of 10 cross-tier cuts byte-identical on the \
                per-iteration TRACE *and* `-o` \u{2014} `--mixdom` / `--sample-mixdom` / `--summed-out-msa` over \
                {120, 200} iterations and 4 seeds, plus a realign-heavy cut and a trait-move-forced cut \
                for each owner \u{2014} where the SAME configurations sat a constant 2.78 nat apart before. \
                \u{2605} Strongly NON-VACUOUS, read off the reference's own acceptance table: all THREE trait \
                arms fire in EVERY cut (exch 2-24, freq 5-42, rate 5-28 accepted) and REJECT as well as \
                accept (7/8, 28/34, 38/40), so the accept ratio is genuinely evaluated rather than a \
                100%-accept no-op; the realign folds run at 12-19 alignSubtree / 17-34 alignBranch / \
                16-39 alignNode accepts. \u{26d4} WHAT THE FIX IS, since the row's own sizing called step 2 \
                the hard part and it was: (1) `summed_out_target` + `mixdom_target` fold \
                `trait_log_likelihood` AFTER the tempering, matching `ts/mcmc.ts:1161`'s \
                `logSub + logIndel + logTrait`; (2) NEW `chain_target` dispatches the carried target on \
                the resident owner \u{2014} `recompute_cur_ll` could NOT serve, being `engine_likelihood` itself; \
                (3) the two realign folds thread `trait_ref` into the KERNEL half ONLY. \u{2605}\u{2605} THAT SPLIT \
                IS THE SUBTLE PART AND IT IS READ OFF THE REFERENCE, NOT INFERRED: \
                `stripFactorOverrides` (`ts/mcmc-runner.ts:2269`) deletes ONLY the keys a term names in \
                `realignDecoupledFactors`, and MixDom names the sub + indel channels alone \
                (`ts/indel-ordering.ts:344`), so the `'trait-ctmc'` override SURVIVES the decoupling and \
                belongs to the kernel's base eval \u{2014} while the HOOK's `baseOwnedLL` \
                (`ts/indel-ordering.ts:334`) is `makeTKFLogLikelihoodComponents` = {logIndel, logSub} \
                ONLY and must NOT carry it. \u{26a0} The `*cur_ll` shortcut for the old state's owner forward \
                is RETIRED in both folds: `ts/indel-ordering.ts:351` RECOMPUTES `orderedLogLik` on the \
                old history rather than reading `currentLL`, and the shortcut was exact only while \
                `cur_ll` WAS the bare forward. \u{2714} BYTE-NEUTRAL for every non-trait run, MEASURED not \
                argued: 15 of 15 configurations identical to the pre-change binary on `-o`, the full \
                `--trace --thinning 1`, stdout, stderr AND the exit code. \u{2605} The guard that replaces this \
                refusal is STRUCTURAL and catches the SHAPE rather than the instance: \
                `every_both_factor_owner_has_an_arm_in_chain_target` fails by name when a both-factor \
                owner has no dispatch arm \u{2014} which is exactly how a future owner would re-introduce \
                I-21."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint / --resume is not compatible with --adapt-weights (move-weight adaptation is \
                iteration-index-dependent, so a resumed run would not be bit-identical). This is a named deferred \
                extension.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("RECLASSIFIED 2026-12-06 (W6.B sizing pass). MEASURED: the reference refuses with the IDENTICAL \
                message (exit 1, 'move-weight adaptation is iteration-index-dependent, so a resumed run would not be \
                bit-identical'). A MIRROR, not a capability the native lacks, so it is not funded work under D-C. It \
                had sat in the PORT class with no size since the register was built."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint / --resume is not compatible with --auto / --target-ess (their early-stop makes the run \
                length non-deterministic).",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--checkpoint/--resume × --auto/--target-ess`: an early stop makes the run length non-deterministic, \
                so a resume cannot be bit-identical. TS deferred this by name in F4.6. MIRRORED — and added natively \
                BECAUSE TS had it (Tranche 0 found the sibling missing)."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint/--resume is refused for {flag}: {why}. THE REFERENCE REFUSES IT TOO, by name (`--checkpoint / --resume does not yet support --time-tree / dated tree priors`), so this is a MIRRORED refusal and NOT a capability this port is missing - MEASURED 2026-12-26 for all three surviving members. Every other model this binary runs IS resumable, including --mixfrag, --sample-mixfrag, --trait-ctmc, --electric-monk, --partition, --sample-cmixture, --sample-tkfdp, --sample-raser-persite and --time-tree with a SIMPLE tree prior.",
            cls: C::MirroredRefusal,
            size: None,
            w6b: Some("W6.B table row - native resume model coverage. RE-CLASSED `Port` -> `MirroredRefusal` on 2026-12-26: with `--sample-mixfrag` PORTED (MixFrag gained a checkpoint resident), NO surviving member is a capability the reference has. MEASURED for all four: `--masco` / `--bdmm` / `--seir-phydyn` are refused UP FRONT by the reference at `--checkpoint` (`--checkpoint / --resume does not yet support --time-tree / dated tree priors`); `--summed-out-msa` fails on the OTHER LEG - the reference ACCEPTS `--checkpoint`, exits 0 and writes a snapshot, then DIES on `--resume` with `unknown StateSlot kind: AncestralSeqs` (GitHub issue #69), i.e. it leaves an unresumable file and a user who believes they have a resumable run. That is the `--weight-timevalid-slide` shape: BOTH tiers fail and the NATIVE IS THE BETTER ONE, since it refuses before writing anything. Nothing is owed under D-C either way."),
            why: Some("\u{26d4}\u{26d4} THE ROW USED TO BE SIZED L OVER SEVEN MEMBERS AND IS NOW S OVER ONE, and both \
                halves of that came from measurement rather than reading. \u{2714} THE REFERENCE TIER, probed \
                member by member with a control for each: `--mixfrag` and `--sample-mixfrag` RUN and resume \
                byte-identically (genuine capability gaps); `--masco` / `--bdmm` / `--seir-phydyn` are REFUSED \
                BY NAME, transitively via `--checkpoint / --resume does not yet support --time-tree`, so \
                nothing is owed for them under D-C; and `--trait-ctmc` / `--electric-monk` / `--summed-out-msa` \
                ACCEPT the flag, write a checkpoint, exit 0 and then DIE on `--resume` with an uncaught Node \
                exception - the `--weight-timevalid-slide` shape, where BOTH tiers fail and the native is the \
                better one, since writing an unresumable checkpoint at exit 0 is worse than refusing. \
                \u{2714} THE NATIVE TIER, with the guard lifted, at TWO cut points (straight-200 vs 100+100 AND \
                straight-400 vs 150+250) comparing `-o` AND the whole checkpoint: `--mixfrag` SAME/SAME, \
                `--trait-ctmc` SAME/SAME, `--electric-monk` SAME/SAME - all three LIFTED - while \
                `--sample-mixfrag` is SAME at the first cut and DIFFERS at the second. \u{2605} THAT SPLIT IS THE \
                FINDING: a resume gate written at ONE arbitrary cut can be GREEN against a completely absent \
                carry, because the sampled mixture has not moved far enough at 100 iterations for the missing \
                transport to express itself. \u{2605}\u{2605} AND `--sample-mixfrag` IS NOW PORTED (same day): the gap was STRUCTURAL, not arithmetic. MixFrag's state lived as FOUR loose `EngineState` fields, so there was no resident for `declare_checkpoint_residents!` to NAME, the generic `capture_sampled_slots()` channel carried NOTHING for it, and the restore never fired. `MixFragResident` (sampled / adapt / cfg) closes it, declaring the reference's own `mixfrag.mixture` slot packed `[r_1..r_F, w_1..w_F]` exactly as `mixtureToSlot` does - and ONLY when the mixture is SAMPLED, because the FIXED `--mixfrag` term registers no slot and adopting a config value from a checkpoint would let a checkpoint override the user's flags. \u{2714} straight-400 vs 150+250 is now BYTE-IDENTICAL on `-o` AND the whole checkpoint, with both halves of the latent demonstrably moved (exts 0.05 -> 0.059, weights 0.35 -> 0.580) and the adapt group carrying an ADAPTED sigma (0.409 vs the 0.3 init). \u{2714} The consolidation is byte-neutral on 8 of 8 configurations against the pre-change binary, including BOTH mixfrag paths. \u{26a0} `--masco` / `--seir-phydyn` genuinely DIVERGE natively \
                (`mode2.node_times` / `clock_rates` by up to 2.5e-2 / 3.7% with `rng_hex` IDENTICAL, i.e. the \
                same draw count consumed and different values reached), and `--bdmm` reads SAME for a VACUOUS \
                reason - no `bdmm_*` field exists in the checkpoint and every `mode2` tree-prior parameter is \
                FROZEN across the cut, so what agreed was the dated-tree carry and not a BDMM-parameter carry. \
                \u{26d4} WHAT IS STILL OWED is therefore ONE item and it is SIZED S: give MixFrag a checkpoint \
                resident with a `SampledSlots` impl over `mixfrag.mixture` (the reference's own slot name, \
                already in `REFERENCE_SLOT_NAMES`, and already what the reference's own checkpoint carries) \
                and add it to `declare_checkpoint_residents!`; the transport, restore and adapt channels all \
                exist and reach every other resident already."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--resume read {resume_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--resume {resume_path}: corrupt snapshot ({e})",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "plugin '{other}' declares ingestGapsAsMissing but the native CLI has no flag binding \
                 for it — the gaps-as-missing ingest would be silently skipped. Bind it here.",
            cls: C::InternalInvariant,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("★ PORT-DEBT A-4: `gaps_as_missing` used to read the `--electric-monk` flag directly, \
                re-deciding from the FLAG what the plugin registry already DECLARES; the reference derives it \
                (`ingestGapsAsMissingActive`, ts/evolbrew/build-run.ts).  Deriving it raises a new question the \
                hardcoding could not: what if a plugin declares the key and the native has no flag for it?  \
                ⛔ Defaulting to `false` there would SILENTLY SKIP the gaps-as-missing ingest — the issue-#159 \
                silent-drop class, and a wrong likelihood rather than a missing feature — so it is a loud \
                refusal naming the plugin.  ⚠ UNREACHABLE today and that is MEASURED: `electric-monk` is the \
                ONLY declarer and it IS bound, which is also why the derivation was byte-neutral (5 configs).  \
                It is a guard about a registry that does not exist yet, pinned by \
                `descriptor_key_census::every_gaps_as_missing_declarer_has_a_native_flag_binding` (proven to \
                bite: planting a second declarer fails it by name)."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--resume {resume_path}: run-identity fingerprint mismatch (the checkpoint was written for a \
                different model/seed/weights; refusing to resume)",
            cls: C::InternalInvariant,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("`--resume` run-identity fingerprint mismatch — a SAFETY INTERLOCK, not a narrowing: it refuses to \
                continue a chain the checkpoint was not written for. ★ Now DERIVED from the clap field set minus a \
                19-key deny list, so a new chain-defining flag is covered by default (it used to be a \
                121-of-382-field `format!` string that silently let a resume continue a DIFFERENT chain)."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--resume {resume_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--rungs must be ≥ 1",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint / --resume is single-chain only (not --replica). The reference refuses the \
                same pairing; a replica checkpoint would have to carry EVERY rung's state plus the swap rng, \
                which neither tier does.",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item — MIRRORED, re-classed from `port` 2026-12-21"),
            size: None,
            why: Some("⛔ RE-CLASSED `port` → `mirrored-refusal` 2026-12-21, on a measurement rather than a \
                reading.  The row sat in the Port class — i.e. counted as a CAPABILITY THE REFERENCE HAS AND \
                THE PORT LACKS — because the native message said 'C2b v1; deferred-by-name', which reads as a \
                native-only limitation.  ✔ MEASURED: the reference refuses the SAME pairing by name \
                ('--checkpoint / --resume is single-chain only (not --replica)'), so there is no capability \
                to lose and nothing is owed under D-C.  ★ The message now says so, which is what stops the \
                next reader opening a port row for work that does not exist — this register's job is as much \
                to stop unnecessary work as to find necessary work.  ⚠ The underlying reason is real on BOTH \
                tiers and worth keeping: a replica checkpoint has to carry EVERY rung's history and param \
                carry PLUS the swap rng position, not just the cold rung's, or a resume would restart the \
                ladder from a state the swaps never produced."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--replica does not support {} (these are NATIVE-ONLY readouts with no reference \
                behaviour under --replica, and --trajectory-hash additionally cannot be concatenated \
                across swap blocks — a per-move running digest over N blocks is not the digest of one \
                N-iteration chain; deferred-by-name). --trace, --samples, --target-ess and --auto-burn-in ARE supported. /",
            cls: C::MirroredRefusal,
            w6b: Some("NOT a W6.B item — RE-CLASSED port → mirrored-refusal 2026-12-25; see `why`"),
            size: None,
            why: Some("⛔⛔ RE-CLASSED port → mirrored-refusal 2026-12-25, because `C::Port` ASSERTS A FALSE FACT \
                here: its disposition reads \"The reference RUNS it and the native refuses\", and the reference \
                cannot even PARSE these three. ✔ MEASURED — `--sample-histories` / `--move-stats` / \
                `--trajectory-hash` each exit 1 on the TS CLI with `error: unknown option`, and all three are \
                ABSENT from the option spec (the CONTROL: `--nn-log-trajectories`, `--diagnostics-json`, \
                `--target-ess` and `--auto-burn-in` are all PRESENT, so the check discriminates). ⇒ the \
                reference refuses this command line MORE broadly than the native does — everywhere, not just \
                under `--replica` — so there is no reference capability to lose and D-C does not fund it. \
                ⚠ NOT `native-only-tooling`: that class has its membership CHECKED against \
                NATIVE_ONLY_SUBCOMMANDS, and `mcmc` IS a reference subcommand, so widening it to cover a \
                native-only FLAG would dilute a checked property to fit one row. The claim is checked instead \
                by `the_replica_native_only_readouts_have_no_reference_flag`, which goes STALE — and sends this \
                row back to `port` — the day the reference gains any of the three."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--beta-power {beta_power} is refused with --summed-out-msa: at any T_sub != 1 the REFERENCE's alignment auxiliary is not normalised \u{2014} `logServiceA` divides a TEMPERED numerator by a normaliser memoised against the first (untempered) params object, measured at `log q(a|x,y) = +60.22` where a log-conditional must be \u{2264} 0 (GitHub issue #76). Reproducing it would mean reproducing a value that depends on which params object reached a memo first. Deferred-by-name. Use --beta-power 1 (the default), which is byte-identical native == TS.",
            // ⛔ `C::Port`, NOT `C::MirroredRefusal`, and the distinction is the whole point: that
            //    class's disposition asserts *the reference refuses this too*, and it DOES NOT — it
            //    RUNS the composition and returns a wrong answer.  Same shape, and the same class, as
            //    `marginal-likelihood --bmtr-defer-pendant` (issue #72).
            cls: C::ReferenceDefect,
            w6b: Some("not a W6.B item \u{2014} a REFERENCE defect, GitHub issue #76; the SINGLE-CHAIN route to \
                the same memoised-normaliser bug as the `--replica` row below. \u{26a0} It is a NEW NARROWING of \
                a composition both tiers previously RAN, taken on the measured ground that the reference's \
                answer is not a probability."),
            size: None,
            why: Some("\u{03b2} enters as `T_sub = 1/\u{03b2}` on BOTH tiers, so `--beta-power != 1` reaches the \
                SAME memoised-normaliser defect as a hot `--replica` rung without any replica machinery. \
                \u{2714} MEASURED on the reference at `--beta-power 0.5`: ONE cache build at the untempered \
                initial evaluation, then `log q(a|x,y) = +60.22` for every later call against `+2.8e-14` \
                from a normaliser recomputed with the live params \u{2014} and the `P_seq` half \
                (`seq=-198.58575408715035`) is CONSTANT throughout, so the whole shift is the auxiliary. \
                At `--beta-power 0.25` the reference prints a POSITIVE final log-likelihood (`+9.4674`). \
                \u{26a0} The CONTROL is what makes this summed-out-specific rather than a `--beta-power` \
                problem: `--beta-power 0.5` is byte-identical cross-tier for base TKF92, `--gtr` and \
                `--sample-indel`. \u{26a0} \u{03b2} = 1 (the default) is untouched and remains byte-identical."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--replica is refused for {flag}: {why}. Deferred-by-name. Every other model this binary runs IS supported under --replica, including the per-column owners (--sample-cat / --partition / --sample-cmixture / --sample-raser-persite / --sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites), both MixDom forms (--mixdom / --sample-mixdom), --mixfrag / --sample-mixfrag, --electric-monk and --trait-ctmc.",
            cls: C::Port,
            w6b: Some("W6.B table row - native `--replica` model coverage. \u{2605}\u{2605} RE-MEASURED 2026-12-26 and \
                NARROWED from TWELVE refused members to TWO over the course of that day, then to \
                ONE FUNDED member on 2026-12-27: \
                `--sample-tkfdp` (kept on COST, and the cost figure was the wrong CONFIGURATION), \
                `--sample-mixfrag` (which had no checkpoint RESIDENT, and gaining one closed BOTH its \
                resume refusal and this one, since `RungCarry.extra` and `Snapshot.extra` are the SAME \
                `capture_sampled_slots()` channel) and finally `--mixdom`, whose recorded candidate \
                mechanism was RIGHT and INCOMPLETE - it named ONE of FOUR defects. \
                \u{2605}\u{2605} `--summed-out-msa` FOLLOWED ON 2026-12-27 AND IS NO LONGER FUNDED WORK: the \
                SAME four defects were fixed one owner over (post-restore re-score, overlay pre-install, \
                swap energies, target tempering), after which the tiers are byte-identical at \
                `--hot-temp 1.0` \u{2014} and the residual turned out to be a MEASURED REFERENCE DEFECT \
                (GitHub issue #76: `logServiceA` divides a TEMPERED numerator by a normaliser memoised \
                against the first, untempered, params object, reporting `log q(a|x,y) = +103.80` where \
                a log-conditional must be \u{2264} 0).  It keeps a refusal \u{2014} emitted through THIS shared \
                `die()`, from its own arm ahead of the generic carry check. \u{26a0} It is NOT a MIRRORED \
                member: the reference RUNS the composition and returns a wrong answer, which is the \
                `marginal-likelihood --bmtr-defer-pendant` (#72) shape, so what is owed is a REFERENCE \
                fix rather than a native port. The `--beta-power` half of #76 carries that disposition \
                as its own `Port` row; this member needs none, because the register is keyed on the \
                FORMAT STRING and it is emitted through this one. \
                \u{2605}\u{2605} `--time-tree` FOLLOWED ON <DATE> AND THE ROW IS NOW NARROW ENOUGH TO READ AS A \
                CONDITION RATHER THAN A MODEL LIST. The stated blocker was *'the native --replica driver \
                is Mode-1 only'*; re-measuring it found every piece already built but ONE FIELD. \
                `MoveChainOut` already emitted `final_mode2`, `NativeRunConfig` already took \
                `resume_mode2`, and `run.rs`'s restore already re-derived the Mode-2 DERIVED branch \
                lengths and re-scored `cur_ll` \u{2014} that is the `--resume` path, shared verbatim. What was \
                missing is a `RungCarry.mode2` twin (`Mode2State` is NOT a checkpoint resident, so the \
                generic `extra` channel carries nothing for it) plus the CO-7 draw skip: the tree-prior \
                `sampleInitial` draws ran at EVERY block and then had their values overwritten, burning \
                rng the reference does not consume. \u{2714} MEASURED: 14 cross-tier cuts byte-identical on the \
                TRACE *and* `-o` \u{2014} every SIMPLE dated prior (coalescent / yule / birth-death / fbd / \
                bdsky / bdsir / phydyn / epiinf / growth-exp / growth-logistic), strict clock, three \
                seeds, n = 60/120/200 \u{2014} with swaps ACCEPTED at 17-83%. \
                \u{26d4} WHAT SURVIVES IS A CONDITION, NOT THREE MODELS: the structured priors \
                (--masco / --bdmm / --seir-phydyn) are refused ONLY when a block can reach the \
                adaptation boundary, `min(--swap-interval, --iterations) >= 100`. \u{26a0} The blanket refusal \
                this increment FIRST wrote was OVER-BROAD by measurement \u{2014} `--masco` and `--bdmm` are \
                byte-identical at the default interval, and the boundary is EXACT (SAME at 99, DIFFERS \
                at 100)."),
            size: Some(PortSize::M),
            why: Some("\u{26d4}\u{26d4} THE ROW'S STATED BLOCKER HAD BEEN DISCHARGED FOR ELEVEN OF ITS TWELVE MEMBERS \
                AND NOBODY HAD RE-MEASURED IT. The refusal reads *'its latent state is not carried across an \
                inter-swap block boundary, so it would silently reset at every swap interval'*; I6b gave \
                `RungCarry` the generic `extra` slot channel and phase 3 gave it the sibling `adapt` channel, \
                and both reach EVERY declared resident. \u{2605}\u{2605} TWO MORE LIFTED LATER THE SAME DAY, leaving TWO. `--sample-tkfdp`: the cost \
                figure was `--rungs 4`; at `--rungs 3 --swap-interval 10 -n 40` the reference takes 233 s and \
                the tiers are BYTE-IDENTICAL, with swaps 100%/75% and both TKF-DP movers accepted 4/4. \
                `--sample-mixfrag`: byte-identical at `-n 200` (20 swap blocks) with BOTH slides accepted \
                (ext 5/6, weight 7/7) and swaps at 30% - NOT saturated, so a rejected swap is reachable. \
                \u{26d4} The `-n 200` cut is deliberate: at the suite's usual 40 the run is byte-identical too, \
                but only the EXT slide proposes, so the weight half never leaves its start value and a \
                'silently reset at every swap boundary' defect would be a NO-OP for it. \u{2714} MEASURED native-vs-reference, MATCHED argv, \
                `--rungs 3 --swap-interval 10 -n 40` (FOUR swap blocks), comparing the per-iteration TRACE as \
                well as `-o`: cat / partition / cmixture / site-nu / site-omega / branch-omega / \
                branch-site-omega (\u{00b1} moving) / mutsel-sites are byte-identical on BOTH layers, as are the \
                three non-owner conjuncts `--mixfrag` (FIXED), `--electric-monk` and `--trait-ctmc`. \
                \u{26a0} TWO greens were VACUOUS until a BITING CUT was found, which is the reusable half: at the \
                DEFAULT weights `--branch-omega`'s only slide fired ONCE and AFTER the last boundary, so \
                \u{03c9} sat at its SEED at every boundary the run crossed - and 'silently reset to seed' is a NO-OP \
                under exactly that condition. Re-run at `--weight-branch-omega 8` (20 accepted \u{03c9} moves, swaps \
                at 25%) it is still byte-identical; likewise `--trait-ctmc` at `--weight-trait-*` 6 over 120 \
                iterations (40 accepted trait moves). \u{2605}\u{2605} AND THESE CUTS ARE THE CROSS-TIER EVIDENCE THE \
                OWNER-ARM TEMPERING FIX COULD NOT BUY FOR ITSELF: a rung at `temperature_sub != 1` scores the \
                owner's substitution factor through its `SubFactor` arm, those nine arms only gained \
                `temper_logsub` on 2026-12-25, and that commit shipped with NO cross-tier replica evidence \
                because the one owner it fenced (`--sample-tkfdp`) costs 742 s to gate. \u{26d4} WHAT SURVIVES: \
                `--mixdom` is MEASURED TO DIVERGE (the trace separates at iteration 11, the FIRST past the \
                first swap block, with the structural columns IDENTICAL and `logL` off 0.830894 nats - the \
                same state scored differently; a control shows the identical argv WITHOUT `--replica` is \
                byte-identical cross-tier); `--sample-mixfrag`'s TRACE diverges while `-o` stays SAME, the \
                blind layer again; `--time-tree` is the Mode-2 dated carry, its own increment; and \
                `--sample-tkfdp` WAS kept on COST rather than evidence — ★ and on 2026-12-26 that cost figure \
                turned out to be the wrong CONFIGURATION, not the wrong order of magnitude: the 742 s is a \
                `--rungs 4` number, while at `--rungs 3 --swap-interval 10 -n 40` the reference takes **233 s**. \
                ✔ MEASURED there, the two tiers are BYTE-IDENTICAL on the TRACE and `-o`, with swaps at \
                100%/75% and BOTH halves of the TKF-DP latent accepted (`cluster.reassignColumns` 4/4, \
                `cluster.pottsSlide` 4/4) ⇒ the member is LIFTED, leaving THREE. ⛔ A cheaper cut \
                (`-n 20 --swap-interval 5`) is byte-identical too and was REJECTED: there `reassignColumns` \
                never proposes, so the column partition never leaves its seed and 'silently reset to seed' is a \
                NO-OP — the `--branch-omega` vacuity trap, one owner over. \u{2605}\u{2605} AND THEN `--mixdom` \
                LIFTED, WHICH LEAVES `--time-tree` ALONE. Its recorded candidate mechanism was RIGHT and \
                INCOMPLETE: it named ONE defect and there were FOUR, each hidden behind the one before it. \
                (1) the ordered-forward POST-RESTORE re-score was gated on the BESPOKE `resume_mixdom` \
                channel, so a `RungCarry` block fell through to the shared `recompute_cur_ll()`, which scores \
                base TKF92 on the DECOUPLED q/pi \u{2014} that IS the 0.830894 nats, reproduced to the digit. \
                (2) the supplied-\u{03c8} PRE-INSTALL was gated the same way, so `EngineState::new` burned a \
                variable number of SamplePaths draws seeding a \u{03c8} the restore then replaced; with (1) fixed \
                the separation simply MOVED to iteration 13, the native REJECTING a move the reference \
                accepts \u{2014} a re-phased move stream, not a wrong value. (3) the swap criterion's untempered \
                components were the base fold + base indel, where the reference routes them through MixDom's \
                OWN overrides (`orderedFactorKey: 'substitution-felsenstein'`, `ownedZeroFactors: \
                ['indel-pairhmm']`) \u{21d2} `logSub` IS the whole ordered logZ and `logIndel` is identically 0. \
                \u{26a0} That one is INVISIBLE to the per-iteration trace: a differing swap at the LAST block \
                boundary moves only `-o`, so the measured symptom was a cold trace byte-identical to the \
                reference beside a final history whose branch lengths were another rung's. (4) MixDom's TARGET \
                was scored UNTEMPERED at every accept site \u{2014} it is not a `SubFactor` arm, so the \
                2026-12-25 owner-arm tempering fix did not reach it, and the arm census could not see the gap \
                because MixDom has no arm for it to read. \u{2714} A CONTROL separated (4) from the rest before \
                it was built: at `--hot-temp 1.0` (every rung at T=1, no tempering anywhere) the two tiers \
                were already byte-identical on BOTH layers with swaps at 100%/100%. \u{2714} AFTER all four: SIX \
                cross-tier cuts byte-identical on the TRACE and `-o` (`--hot-temp` 1.5/2/4 \u{00d7} seeds 3/7/11 \
                \u{00d7} n 40/80/120, `--mixdom` AND `--sample-mixdom`), swaps ACCEPTED up to 100%/75%, and all \
                six MixDom param arms firing and accepting on the reference's own table."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {output}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--dump-engine-config serialize: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--dump-engine-config write {dump_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {th_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {ms_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {sh_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {s_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "buildRate4SiteConfig: gammaK must be an integer ≥ 1, got {rate4site_classes} (set via \
                --rate4site-classes)",
            cls: C::MirroredRefusal,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("2026-12-16 — `--rate4site --rate4site-classes 0` PANICKED the release binary (exit 101). The \
                reference's guard EXISTS (`ts/substmodels/rate4site.ts`) and carries this wording, but is \
                UNREACHABLE from its own CLI, so the native is the tier that can actually emit it. The wording is \
                reused verbatim so both tiers name the same cause if the reference's path is ever opened."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "write {p}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint serialize: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--checkpoint write {cp_path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "internal: run-identity fingerprint serialize: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "internal: run-identity fingerprint expects the Mcmc variant",
            cls: C::InternalInvariant,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("\"run-identity fingerprint expects the Mcmc variant\" — an internal invariant on a code path only \
                `mcmc` reaches. Not user-reachable, so it cannot narrow a capability."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "internal: run-identity fingerprint render: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/parse_options.rs",
            message: "read {raw}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/parse_options.rs",
            message: "parse {raw}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "tree-less input: no sequence rows found",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "tree-less input is NOT aligned (rows differ in length); run `evolmoves init` first to build an \
                initial alignment + tree, then pass the result (with its `#=GF NH` tree) to `mcmc`",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "tree-less input: encode row {name}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array). ★ The plain \
                `mcmc -m <mixture>.json` CHAIN *is* supported — the native installs a FIXED profile-mixture \
                substitution factor (mixture move weights zeroed), byte-identical to the reference — as are \
                --sample-cmixture and --sample-tkfdp. This CONSUMER is what is not ported: it resolves the \
                model through its own params path, which carries ONE A×A generator and has no \
                CMixtureResident slot for C per-class (Q_c, pi_c). Deferred-by-name.",
            cls: C::Port,
            w6b: Some("\u{26d4}\u{26d4} NOT IN THE W6.B SIZED TABLE AT ALL, and that is the finding rather than an omission in this row. The W6.B table enumerates the capability gaps the programme funds; this gap was classed `Precondition` \u{2014} a class whose definition ASSERTS the reference requires the same \u{2014} so it was never a candidate for that table and never counted. \u{2714} MEASURED 2026-12-28: the reference runs `mcmc -m lg-c10.json` with no owner at exit 0. \u{21d2} the funded queue was UNDERSTATED by two rows, and the W6.B table owes an entry; it is named here rather than invented, because sizing it needs the per-class seam measured first (port-debt I-34)."),
            size: Some(PortSize::M),
            why: Some("\u{26d4}\u{26d4} RE-CLASSED Precondition \u{2192} Port on 2026-12-28, because the Precondition class's OWN DEFINING CLAIM is measurably false here. That class means *'a flag needs its companion data or model to mean anything \u{2026} THE REFERENCE REQUIRES THE SAME, so refusing narrows nothing'*. \u{2714} MEASURED: the reference RUNS `mcmc -m lg-c10.json` with NO owner flag at exit 0, so refusing narrows a capability it has. \u{2605} Found by a syntactic census over the register itself, after the codon row (also Precondition, also carrying *'not yet ported'*) turned out to be a guard standing in front of WORKING code: a Precondition row is about missing companion DATA, so *'not ported'* can never be a precondition reason, and the two phrases cannot both be right in one row. \u{26a0} UNLIKE the codon row, this one's stated MECHANISM is NOT refuted and looks genuine \u{2014} the align/topology proposal emission needs per-class (Q_c, pi_c) which `MixtureCfg` cannot carry, corroborated by the 85-nat `--sample-cmixture` divergence (port-debt I-23). \u{21d2} correctly DESCRIBED, wrongly CLASSED: the work is real and was simply not being counted. \u{26a0} SIZE UNMEASURED \u{2014} do not infer one from I-23; it shares the per-class seam but not the scope. \u{2605}\u{2605}\u{2605} AND THE MECHANISM IS NOW MEASURED, NOT JUST STATED (2026-12-28, the probe the velocity doc named as the cheapest). With the guard lifted the native RUNS at exit 0 and DIVERGES: at TRACE ROW 1 \u{2014} the INITIAL state, before any move \u{2014} native -209.76954030980625 against the reference's -170.70011779664418, a 39.07-nat gap, with the ALIGNMENT LENGTH IDENTICAL (40). \u{21d2} the carried-likelihood signature at the initial state: the two tiers disagree about the TARGET itself, so no proposal, rng-phase or accept explanation can apply, and the stated reason (a single folded generator where a profile mixture needs per-class (Q_c, pi_c)) is exactly what that looks like. \u{2605} CONTRAST WITH THE CODON ROW, which carried the same self-contradicting shape and whose chain turned out byte-identical: this one is a REAL gap. \u{26a0} The 39.07 nat is a DIFFERENT magnitude from I-23's 85.10 nat (`--summed-out-msa \u{d7} --sample-cmixture`), and both are initial-state target disagreements on a mixture \u{2014} which CORROBORATES a shared per-class seam without establishing it; they are different call paths and neither has been traced to a common site. ★★★ AND THE CHAIN HALF IS NOW PORTED (2026-12-29), WHICH NARROWS THIS ROW TO TWO CONSUMERS. ✔ MEASURED: `mcmc -m <lg-cN.json>` with no owner flag is BYTE-IDENTICAL to the reference on the per-iteration TRACE *and* `-o` across 17 of 17 cross-tier cuts — three seeds at 200 iterations, lg-c10/c20/c60, a degenerate-residue fixture, a gapped fixture, a realign-heavy cut, and the compositions --sample-indel / --time-tree / --electric-monk / --sample-mixfrag / --bl-prior-rate / --weight-batch-reattach / --weight-nni, plus the --sample-cmixture owner control. The fix is to install the SAME CMixtureResident the sampling owner installs, with every mixture move weight ZEROED. ⛔⛔ AND THE STATED MECHANISM WAS TRUE WHILE ITS CONCLUSION WAS FALSE, which is the useful half. The row said a fixed resident would leave `alignNode`/`alignSubtree`/`reattachMtm` wrong because `MixtureCfg` cannot carry per-class (Q_c, pi_c). ✔ All three fire and ACCEPT with counts matching the reference EXACTLY (6/6, 7/11, 7/22 with 7 topology changes at one seed; 22/22, 15/22, 12/79 with 12 topology changes at another), because THE REFERENCE DOES NOT REACH THAT SEAM ON THIS PATH EITHER: its own proposal emission reads the blocky `params.sub`'s FOLDED equilibrium, not per-class pi. ⇒ parity needed the TARGET alone. ★ Both halves of the 2026-12-28 reading were right at once: there WAS a real target gap (the 39-nat initial-state divergence), and the stated BLOCKER on closing it was overstated. ⚠ WHAT THIS ROW STILL COVERS is the two consumers with no resident slot: `--final-target <mixture>` and `marginal-likelihood -m <mixture>`, both of which the reference RUNS. The COMPOSITION narrowing the lift exposed (a plain mixture with a SECOND substitution owner) is its own row, not this one."),
        },
        // ★★ NEW 2026-12-29, AND NEW BECAUSE A CAPABILITY SHIPPED.  Lifting the plain fixed profile-mixture
        //   chain made six compositions reachable that the blanket refusal had masked, and all six PANICKED.
        //   The pair below is ONE templated loop with TWO dies, so the mirror cannot borrow the gap row's
        //   "IS funded work under D-C" sentence — the self-contradicting-refusal shape this estate paid for
        //   on 2026-12-28.
        Row {
            file: "commands/mcmc.rs",
            message: "{flag} with a plain `-m '{model}'` (a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp) is refused by name: {why}. Deferred-by-name. ⛔ This IS funded work under D-C: the REFERENCE RUNS it (exit 0), so this binary is the narrower tier here. {FIXED_MIX_FIX}",
            cls: C::Port,
            w6b: Some("⛔⛔ NOT IN THE W6.B SIZED TABLE, and it could not have been: this narrowing did not EXIST until 2026-12-29. The blanket `require_profile_mixture_owner` refusal made every no-owner `-m <mixture>` run unreachable, so no composition of one with a second substitution owner was reachable either. Lifting the plain chain made SIX of them reachable in one step, and ✔ MEASURED, ALL SIX PANICKED (exit 101). ⇒ the W6.B table owes an entry, and the honest accounting is that porting a capability ADDED a Port row rather than removing one — the same direction as the 2026-12-28 Precondition finding and for the same reason: the work was always there and was not being counted."),
            size: Some(PortSize::M),
            why: Some("★★ THE SIX COMPOSITIONS THE FIXED-MIXTURE LIFT MADE REACHABLE, each MEASURED ON BOTH TIERS 2026-12-29 (mix4.sto × lg-c10.json, -n 6; the native probe is this guard lifted): --sample-cat, --sample-raser, --sample-raser-persite, --partition (with a VALID spec — `--partition 2` is a spec PARSE error and reads as a refusal if you do not check) and --mixdom/--sample-mixdom each PANIC at exit 101 on `engine/state.rs:897`, the engine's mutual-exclusion assert over the substitution owners, while the REFERENCE exits 0. ★ The reference's law there is an OVERRIDE, not co-ownership: its `loadModel` makes `params.sub` blocky and the owner's factor plugin then overrides it. Reproducing that is a different increment from installing a fixed resident, which is why this is refused rather than widened with it. ⚠ The codon-only owners (--sample-mutsel / --sample-site-omega / --sample-gy-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites) are deliberately NOT in this list: their 'requires a codon model' guard fires FIRST on a protein mixture, which is the right answer and needs no entry. ⛔ AND THE CLI MIRROR IS THE POINT RATHER THAN A NICETY: `EngineState::new` ASSERTS the exclusion, and the CAPABILITY_MIRRORS rule says every bit the engine asserts on needs a CLI `die()` to mirror it, or the binary exits 101 carrying a correct message instead of exiting 1. ★ SIZE, from the REFERENCE's producer: an override law needs native pieces that do not exist (there is no BlockyRateMatrix, and this project's rule keeps one SPARSE), so this is NOT the assembly-of-existing-primitives shape the last four lifted rows turned out to be. Ask 'does the port already have the pieces?' — here it does not."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "{flag} with a plain `-m '{model}'` (a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp) is refused by name: {why}. ⇒ BOTH tiers fail on this composition, so this is a MIRROR rather than a capability this binary lacks, and it is the better-worded tier (one named line against an uncaught wasm trap). {FIXED_MIX_FIX}",
            cls: C::MirroredRefusal,
            w6b: Some("No W6.B row — the ONE member of the fixed-mixture composition set on which BOTH tiers fail, \
                split out so the gap row's funded-work sentence cannot attach to it. Nothing is owed."),
            size: None,
            why: Some("★ `--gtr` with a plain `-m <profile-mixture>.json`. It seeds its Holmes-Rubin block-Gibbs prior from the `-m` model's SINGLE dense generator, and a profile mixture resolves to a PLACEHOLDER ZERO one — the `(alphabet, q, pi)` triple holds one A×A matrix while the real law arrives as a `CMixtureResident`. ✔ MEASURED 2026-12-29 on both tiers: with the guard lifted the native PANICS in `gtr_params_from_rate_matrix` ('non-positive exchangeability sum (degenerate rate matrix)', exit 101) and the REFERENCE dies on the same argv with a bare wasm `RuntimeError: unreachable` and no message at all — so this is the `--weight-timevalid-slide` shape: both tiers refuse and the native is the better-worded one. ⚠ IT PANICKED EARLIER THAN THE OTHER FIVE AND THAT MOVED THE GUARD: the GTR seed happens at `gtr_wire` construction, ~700 lines before the point where this guard first sat, so the first version of it exited 101 anyway. The predicate is now derived immediately after the `-m` default resolution. MEASURED, not foreseen."),
        },
        Row {
            file: "model.rs",
            message: "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array), which requires a \
                profile-mixture substitution factor; `{subcommand}` consumes a SINGLE dense (Q, pi, lambda, mu, r) \
                and the native port has no block-diagonal path there — the per-class (Q_c, pi_c) generator seam is \
                not ported (the same gap as the --sample-cmixture known divergence). ★ `init` IS supported (it \
                takes the REPRESENTATIVE dense, as the reference does); this subcommand needs the real \
                per-class generator, not a summary of it. Pass a dense single-class model .json instead. \
                Deferred-by-name.",
            cls: C::Port,
            w6b: Some("\u{26d4}\u{26d4} NOT IN THE W6.B SIZED TABLE AT ALL, and that is the finding rather than an omission in this row. The W6.B table enumerates the capability gaps the programme funds; this gap was classed `Precondition` \u{2014} a class whose definition ASSERTS the reference requires the same \u{2014} so it was never a candidate for that table and never counted. \u{2714} MEASURED 2026-12-28: the reference runs `mcmc -m lg-c10.json` with no owner at exit 0. \u{21d2} the funded queue was UNDERSTATED by two rows, and the W6.B table owes an entry; it is named here rather than invented, because sizing it needs the per-class seam measured first (port-debt I-34)."),
            size: Some(PortSize::M),
            why: Some("\u{26d4}\u{26d4} RE-CLASSED Precondition \u{2192} Port on 2026-12-28, because the Precondition class's OWN DEFINING CLAIM is measurably false here. That class means *'a flag needs its companion data or model to mean anything \u{2026} THE REFERENCE REQUIRES THE SAME, so refusing narrows nothing'*. \u{2714} MEASURED: the reference RUNS `mcmc -m lg-c10.json` with NO owner flag at exit 0, so refusing narrows a capability it has. \u{2605} Found by a syntactic census over the register itself, after the codon row (also Precondition, also carrying *'not yet ported'*) turned out to be a guard standing in front of WORKING code: a Precondition row is about missing companion DATA, so *'not ported'* can never be a precondition reason, and the two phrases cannot both be right in one row. \u{26a0} UNLIKE the codon row, this one's stated MECHANISM is NOT refuted and looks genuine \u{2014} the align/topology proposal emission needs per-class (Q_c, pi_c) which `MixtureCfg` cannot carry, corroborated by the 85-nat `--sample-cmixture` divergence (port-debt I-23). \u{21d2} correctly DESCRIBED, wrongly CLASSED: the work is real and was simply not being counted. \u{26a0} SIZE UNMEASURED \u{2014} do not infer one from I-23; it shares the per-class seam but not the scope."),
        },
        // ★ NEW 2026-12-29 — `init -m <profile-mixture>` is PORTED, so the two error paths its mixture
        //   branch can take are now reachable refusals and need rows.
        Row {
            file: "commands/init.rs",
            message: "Error: -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: parse -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        // ⛔⛔ THE ONE PLACE THE TWO TIERS' PER-CLASS LOADERS CAN DISAGREE — refused rather than risked.
        Row {
            file: "model.rs",
            message: "-m {model}: mixture class has expected substitution rate {rate} (not 1). This binary's per-class loader applies the #163 unit-rate rescale and the REFERENCE's blocky loader (denseRateMatrixFromJSON) does NOT, so the two tiers would score this class with generators differing by the factor {rate} — silently. Every mixture model shipped with this project is unit-rate per class to ~5e-16, so this is refused rather than risked. Deferred-by-name: normalise the class to unit expected rate, or pass a dense single-class model.",
            cls: C::Port,
            w6b: Some("Not in the W6.B sized table and arguably should not be — it is a CONDITIONAL narrowing on an                 input shape that does not exist in this repository, raised to a named refusal so a future one                 cannot diverge in silence. ⚠ It is classed `Port` rather than `Precondition` on purpose: the                 REFERENCE accepts a non-unit-rate mixture class and this binary does not, which is a capability                 difference however narrow. Size XS — the fix is a no-rescale per-class loader."),
            size: Some(PortSize::S),
            why: Some("★★ A LATENT SILENT DIVERGENCE, TURNED INTO A LOUD ONE.  The reference builds a blocky model's                 blocks with `denseRateMatrixFromJSON`, which does NOT apply the #163 unit-rate rescale; this                 binary's per-class loader is the port of `loadModel`, which DOES (rescale iff |rate−1| > 1e-9).                 ✔ MEASURED 2026-12-29 through the REFERENCE's own blocks: on every mixture fixture in the repo                 the rescale is INERT — lg-c10/c20/c30/c40 at 4.441e-16 and lg-c50/c60 at 5.551e-16, about seven                 orders inside the guard — so the two loaders agree and the shipped TKF-DP parity is unaffected.                 ⛔ But that is a property of THESE FIXTURES, which is exactly what the D13 unit census warned                 would 'port and pass BY ACCIDENT OF THE FIXTURE'. A non-unit-rate mixture file would have the                 two tiers score a class with generators differing by the rate factor, with no gate able to see                 it. ⇒ refused by name at the shared loader, which also protects the TKF-DP path that reaches                 the same function. ★ THE FIX IS SMALL AND NAMED: a per-class loader that skips the rescale, i.e.                 a true port of `denseRateMatrixFromJSON` rather than of `loadModel`. Not taken here because it                 would re-open a byte-gated shipped path for an input that does not exist yet."),
        },
        Row {
            file: "util.rs",
            message: "{ctx}: taxon {name:?} is not in the input tree",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "util.rs",
            message: "{ctx}: taxon {name:?} is an INTERNAL node of the input tree (degree {degree}), not a leaf. Per-leaf \
                sidecars may only name leaves; the reference refuses this too. ⚠ Supplying a different starting tree \
                cannot help — rename the row to a leaf, or remove it.",
            cls: C::MirroredRefusal,
            w6b: Some("No W6.B row — this is not a capability gap but a faithfulness repair in the OTHER direction: the \
                native was PERMISSIVE where the reference refuses, so porting the refusal removes nothing. It \
                replaces SEVEN hand-written copies whose message claimed leaf-ness while the predicate tested \
                node-existence (Pattern 8)."),
            size: None,
            why: Some("A per-leaf sidecar (--dates / --masco-deme-data / --bdmm-deme-data / --seir-phydyn-deme-data / \
                --trait-data / --date-uncertainty / --constraint) naming an INTERNAL node. ✔ MEASURED 2026-11-29: \
                the reference REFUSES this (validateLeafAnnotations: \"references x which is not a leaf in the \
                tree\"), while the native ACCEPTED it and silently dropped the row — --dates naming an internal node \
                exited 0 with output byte-identical to the run without it, so a mistyped tip name colliding with an \
                internal label silently lost that tip's date. MIRRORED, not a narrowing: the reference enforces the \
                same leaf-only rule (degree === 1). ⚠ If FBD sampled ancestors are ever un-refused (an SA is a \
                legitimately DATED degree-2 observed-internal node) BOTH tiers need revisiting together."),
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: Model file not found: {model}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: read model {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: calibrate-weights on a codon model reports topology statistics this binary cannot yet reconcile with the reference, and the ROOT CAUSE IS NOT THE ONE THIS MESSAGE USED TO GIVE. It said the standalone fixed-codon-Q chain was unported and pointed at `mcmc -m <codon.json>`; that refusal is LIFTED (2026-12-28) because the chain is BYTE-IDENTICAL cross-tier on 13 of 13 cuts, trace and -o. MEASURED with both guards lifted: the mcmc chain agrees while calibrate-weights still differs (native topoESS 4.7 / esjd 0.838 / accept 37.0%% / frozen 33%% against the reference's 7.8 / 0.733 / 33.3%% / 0%% at seed 1, grid 1, 60 iterations), so the divergence is in the PILOT, not the chain. The CONTROLS localise it further and point AWAY from this binary: on a PROTEIN fixture the two tiers agree exactly (6.2 / 0.730 / 37.0%% modelless, 7.8 / 0.733 / 33.3%% with -m lg.json, and those two DIFFER, so the reference does honour -m there) \u{2014} while on a CODON input the reference returns the SAME statistics for -m ecm-rest.json, for a MISMATCHED -m lg.json and for no -m at all, i.e. it appears not to honour the codon model. Refused rather than shipping a comparison whose reference leg is not yet understood; see port-debt I-33. The codon INGEST and the codon mcmc CHAIN are both ported and byte-identical.",
            cls: C::Port,
            w6b: Some("W6.B RE-POINTED TWICE. 2026-12-22 its stated blocker was disproved by porting `init`; \u{2605} 2026-12-28 its REPLACEMENT blocker was disproved the same way \u{2014} it blamed the standalone fixed-codon-Q chain, and that chain is now MEASURED byte-identical on 13 of 13 cross-tier cuts. \u{26a0} So this row has now had TWO root-causes refuted by measurement, which is itself the finding: both were inferred from a CONTROL (protein agrees) rather than from the mechanism, and a control localises WHERE a divergence is not, never WHAT it is."),
            size: Some(PortSize::M),
            why: Some("\u{26d4}\u{26d4} TWO ROOT-CAUSES REFUTED BY MEASUREMENT, and the second was this register's own. \u{2714} 2026-12-28, with BOTH guards lifted: the `mcmc -m ecm-rest.json` chain is BYTE-IDENTICAL cross-tier on 13 of 13 cuts (4 seeds, 200 iterations, \u{d7} --gamma/--invariable/--sample-indel/--time-tree, two realign-heavy cuts where the alignment genuinely moves, --sample-gy-omega, and the modelless control) \u{2014} so *\"the standalone fixed-codon-Q chain is not ported\"* is FALSE and that guard is lifted. calibrate-weights STILL diverges: native 4.7 / 0.838 / 37.0%% / frozen 33%% against 7.8 / 0.733 / 33.3%% / 0%%. \u{21d2} the divergence is in the PILOT. \u{2605}\u{2605} AND THE CONTROLS NOW POINT AT THE REFERENCE. On PROTEIN the tiers agree exactly, and `-m lg.json` (7.8) DIFFERS from modelless (6.2), so the reference honours `-m` there. On CODON the reference returns the SAME statistics for `-m ecm-rest.json`, for a MISMATCHED `-m lg.json` and for NO `-m` \u{2014} it appears not to honour the codon model at all, while the native does (its numbers move with the model, and it reports 33%% FROZEN chains the reference never reports). \u{26a0} STATED AS A READING, NOT A MEASUREMENT: that the reference ignores `-m` on codon input is what three probes are CONSISTENT with; the mechanism is not localised and the 4-taxon fixture makes coincidence cheap (only three unrooted topologies). \u{26d4} Do NOT lift on this reading \u{2014} if the native is the better tier the disposition becomes ReferenceDefect, and that needs the mechanism, not three agreeing numbers. Port-debt I-33 carries the next steps.")
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: alignment not found: {path}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: read {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: {path} has < 3 sequences.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error building fixture from {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: no fixtures — pass --input <msa>[,<msa>...] and/or --simulate.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/calibrate_weights.rs",
            message: "Error: write {file}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/capabilities.rs",
            message: "Error: capabilities: no options-spec entries for command '{c}'. Known commands: {} ,",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: Input trace not found: {input}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: Model file not found: {model}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: read model {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: read input {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: no Stockholm records found in input",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: write {prefix}.fasta: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_alignment.rs",
            message: "Error: write {prefix}.reliabilities.tsv: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: Input trace not found: {input}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: Model file not found: {model}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: read model {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: read input {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: no Stockholm records found in input",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: No #=GF NH line found",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: write {prefix}.nex: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: write {prefix}.nwk: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/consensus_tree.rs",
            message: "Error: write {prefix}.clades.tsv: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/import.rs",
            message: "Error: the imported BEAST analysis does not compose into a legal EvolMoves run: - [{code}] {msg} \
                unsupported: {} — {}",
            cls: C::CompositionGuard,
            w6b: Some("not a W6.B item"),
            size: None,
            why: Some("The reference refuses the same composition, VERIFIED by reading its source rather than inferred: \
                `ts/cli/evolmoves.ts:2294-2298` runs the SAME `validateComposition(conv.config, plugins)` gate on \
                the converted options and, when it returns violations, writes the identical header (\"Error: the \
                imported BEAST analysis does not compose into a legal EvolMoves run:\"), the same per-violation `- \
                [code] message` lines and the same unsupported-construct list, then exits 1. ★ And the \
                violation CODES come from the shared plugin declarations, so the two tiers cannot drift on which \
                compositions are legal. ⚠ The message carries the unsupported list as well because an XML that \
                converts cleanly but composes illegally and one that could not be fully converted are different \
                diagnoses, and a user needs both."),
        },
        Row {
            file: "commands/init.rs",
            message: "Error: Input FASTA not found: {input}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: Model file not found: {model}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: Newick file not found: {nw}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: read model {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: --aligner must be one of fsa | viterbi-sl | profile-nj (got '{other}')",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: --pair-strategy must be full | erdos_renyi | auto (got '{other}')",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: read input {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: no sequences found in FASTA input",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: read newick {nw}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/init.rs",
            message: "Error: write {path}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/model_finder.rs",
            message: "Error: alignment not found: {input}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/model_finder.rs",
            message: "Error: read {input}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/model_finder.rs",
            message: "Error: need at least 3 sequences to fit a tree (got {}).",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/model_finder.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/model_finder.rs",
            message: "Error: write {file}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: {label} file not found: {p}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: read model {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: read observed {observed}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: read posterior {posterior}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: no Stockholm records in posterior trace",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: No #=GF NH line found",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: write {prefix}.tsv: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/posterior_predictive.rs",
            message: "Error: write {prefix}.html: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: {label} alignment not found: {p}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: Test alignment not found: {test}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: Reference alignment not found: {reference}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: no sequences parsed from test alignment: {test}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: no sequences parsed from reference alignment: {reference}",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: {msg}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/score_msa.rs",
            message: "Error: the test and reference alignments share no taxon names; nothing to score.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: Model file not found: {m}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: read model {m}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: read newick {newick}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: --newick: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: --newick parsed to a single node with no branches, so there is nothing to simulate along. \
                Supply a tree with at least two taxa, e.g. '(A:0.1,B:0.2);'.",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: internal inconsistency — {} nodes but {} ordered edges (expected nodes-1). The Newick \
                numbering contract (`io::newick::ordered_edges_contract`) has changed; refusing rather than \
                simulating from an unverified root.",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: simulate: rejection sampling for --max-seq-length {} gave up after 1000 whole-history \
                redraws. <none> The cap is a REJECTION SAMPLER, not a truncation: every node must fall under it, so \
                a cap below the model's equilibrium sequence length is satisfied only by an extreme draw and the \
                acceptance fraction collapses. Raise --max-seq-length, shorten the tree's branches, or lower the \
                model's indel rates (insrate/delrate).",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/simulate.rs",
            message: "Error: write {path}: {e}",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "main.rs",
            message: "Error: --fast (now the default) and --reproducible/--ledger are contradictory.",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: Some("★ One of the THREE refusals that were MISSING from the population until 2026-12-19, because \
                `main.rs`'s own `#[cfg(test)] mod refusals;` declaration truncated the file above them — and the \
                census passed, since the register had been built from the same truncated read. Caught by reconciling \
                the extractor's count against a raw `grep -c 'exit(1)'`. ⚠ Classed NATIVE-ONLY because the flag it \
                names is a top-level GLOBAL the reference does not have: ✔ MEASURED, the reference's top-level \
                `--help` lists only `-V` and `-h`. Classing it argument-validation would be a quiet lie — that \
                class's disposition says the reference validates the same argument, and here there is no such \
                argument to validate."),
        },
        Row {
            file: "main.rs",
            message: "Error: --gpu must be one of neither|felsenstein|both (got '{}').",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: Some("★ One of the THREE refusals that were MISSING from the population until 2026-12-19, because \
                `main.rs`'s own `#[cfg(test)] mod refusals;` declaration truncated the file above them — and the \
                census passed, since the register had been built from the same truncated read. Caught by reconciling \
                the extractor's count against a raw `grep -c 'exit(1)'`. ⚠ Classed NATIVE-ONLY because the flag it \
                names is a top-level GLOBAL the reference does not have: ✔ MEASURED, the reference's top-level \
                `--help` lists only `-V` and `-h`. Classing it argument-validation would be a quiet lie — that \
                class's disposition says the reference validates the same argument, and here there is no such \
                argument to validate."),
        },
        Row {
            file: "main.rs",
            message: "Error: --gpu (the GPU-f32 statistical tier) and --reproducible/--ledger (the bit-identical audit \
                tier) are contradictory — the GPU tier is never audit/ledger-eligible.",
            cls: C::NativeOnlyTooling,
            w6b: None,
            size: None,
            why: Some("★ One of the THREE refusals that were MISSING from the population until 2026-12-19, because \
                `main.rs`'s own `#[cfg(test)] mod refusals;` declaration truncated the file above them — and the \
                census passed, since the register had been built from the same truncated read. Caught by reconciling \
                the extractor's count against a raw `grep -c 'exit(1)'`. ⚠ Classed NATIVE-ONLY because the flag it \
                names is a top-level GLOBAL the reference does not have: ✔ MEASURED, the reference's top-level \
                `--help` lists only `-V` and `-h`. Classing it argument-validation would be a quiet lie — that \
                class's disposition says the reference validates the same argument, and here there is no such \
                argument to validate."),
        },
    ];
}

#[cfg(test)]
mod census {
    //! The register cannot drift from the binary.
    //!
    //! ⛔ The load-bearing property is **no refusal is absent**, so the population is compared as a
    //! SET in BOTH directions: a MISSING key is a refusal with no disposition (the one that
    //! matters), a STALE key is a row naming a refusal that no longer exists or whose message was
    //! reworded.
    //!
    //! ★ **Rewording counts as drift ON PURPOSE.**  The key is `file + message`, so changing a
    //! refusal's wording turns this red — which is right: the wording is how a reader knows which
    //! capability a row is about, and a reworded refusal is one whose disposition somebody should
    //! re-read.  Keying on LINE NUMBERS instead would be red on every unrelated edit, and a register
    //! that is red constantly gets regenerated without being read.

    use super::extract::*;
    use super::register::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn row_key(r: &Row) -> String {
        format!("{} {}", r.file, r.message)
    }

    /// The subcommand a file belongs to, or `None` for the shared plumbing.
    fn subcommand_of(file: &str) -> Option<&str> {
        file.strip_prefix("commands/").and_then(|f| f.strip_suffix(".rs"))
    }

    #[test]
    fn every_refusal_the_binary_can_emit_has_a_row_and_every_row_names_one() {
        let sites = extract_refusals();
        let counted = keyed(&sites);

        // ⛔ NON-VACUITY FIRST.  If the extractor broke — a moved directory, a changed `die`
        //    signature, a truncation rule that cut too early — both set comparisons below would pass
        //    with two empty lists and the register would read as complete while covering nothing.
        assert!(
            sites.len() >= 300,
            "refusal extraction collapsed: {} sites (expected ~{STATED_SITES}).  The register's \
             comparisons are vacuous when the population is empty, so this floor runs first.",
            sites.len()
        );

        let extracted: BTreeSet<String> = counted.keys().cloned().collect();
        let registered: BTreeSet<String> = ROWS.iter().map(row_key).collect();

        let missing: Vec<&String> = extracted.difference(&registered).collect();
        let stale: Vec<&String> = registered.difference(&extracted).collect();

        // Live line numbers, for navigation, only when something is wrong.
        let locate = |k: &str| -> String {
            sites
                .iter()
                .filter(|r| key(r) == k)
                .map(|r| format!("{}:{}", r.file, r.line))
                .collect::<Vec<_>>()
                .join(", ")
        };

        assert!(
            missing.is_empty(),
            "{} refusal(s) in the native binary have NO disposition — which is how a capability loss \
             enters without anybody deciding to accept one (D-C).  Add a row to `register::ROWS`:\n{}",
            missing.len(),
            missing.iter().map(|k| format!("  [{}]  at {}", k, locate(k))).collect::<Vec<_>>().join("\n")
        );
        assert!(
            stale.is_empty(),
            "{} register row(s) name a refusal the binary cannot emit — it was deleted, or its \
             message was REWORDED (the key is file+message, deliberately).  Re-read the disposition, \
             then update the row:\n{}",
            stale.len(),
            stale.iter().map(|k| format!("  [{k}]")).collect::<Vec<_>>().join("\n")
        );

        // ⚠ Collapsed keys are REPORTED, not asserted: two code paths refusing the same thing in the
        //   same words are one capability decision, and turning this red for a third would be churn.
        let collapsed: Vec<(&String, &usize)> = counted.iter().filter(|(_, n)| **n > 1).collect();
        eprintln!(
            "refusal census: {} sites, {} distinct keys, {} key(s) carrying more than one site",
            sites.len(),
            extracted.len(),
            collapsed.len()
        );
    }

    #[test]
    fn every_row_whose_class_does_not_determine_its_disposition_says_what_it_is() {
        // ⚠ The 24-character bar is the REFERENCE REGISTER'S, carried over rather than re-chosen.
        //    A first version used 40 and rejected two authored values that are terse because they are
        //    precise — "W6.B table row — `--adapt-ladder`" names the row it maps to, and nothing is
        //    added by padding it.  ⇒ when a transcription trips a threshold, check the threshold
        //    before editing the content it was transcribed from.
        let thin = |s: Option<&str>| s.is_none_or(|x| x.trim().chars().count() < 24);
        let thin_w6b = |s: Option<&str>| s != Some(W6B_NOT_APPLICABLE) && thin(s);
        let mut bad: Vec<String> = Vec::new();
        let mut used_sentinel = false;
        let mut unsized_rows: Vec<&str> = Vec::new();
        for r in ROWS {
            if r.w6b == Some(W6B_NOT_APPLICABLE) {
                used_sentinel = true;
                if r.cls == RefusalClass::Port {
                    bad.push(format!(
                        "{}: a PORT row carries the not-a-W6.B-item sentinel, but a capability gap \
                         BY DEFINITION has a W6.B disposition",
                        row_key(r)
                    ));
                }
            }
            if !r.cls.owes_prose() {
                continue;
            }
            if thin(r.why) {
                bad.push(format!("{}: class {} owes a substantive `why`", row_key(r), r.cls.name()));
            }
            if thin_w6b(r.w6b) {
                bad.push(format!("{}: class {} owes a `w6b`", row_key(r), r.cls.name()));
            }
            if r.cls == RefusalClass::Port {
                match r.size {
                    None => bad.push(format!("{}: a PORT row owes a size", row_key(r))),
                    Some(PortSize::Unsized) => unsized_rows.push(r.message),
                    Some(_) => {}
                }
            } else if r.size.is_some() {
                // ⛔ A size on a non-PORT row reads as funded scope that nobody funded.
                bad.push(format!("{}: class {} carries a size", row_key(r), r.cls.name()));
            }
        }
        assert!(bad.is_empty(), "{} row(s) are under-dispositioned:\n  {}", bad.len(), bad.join("\n  "));
        assert_eq!(PortSize::ALL.len(), 6, "the W6.B size scale changed; the rows' sizes mean something else now");
        for r in ROWS {
            if let Some(sz) = r.size {
                assert!(PortSize::ALL.contains(&sz), "{}: a size outside the declared scale", row_key(r));
            }
        }
        assert!(
            used_sentinel,
            "nothing uses W6B_NOT_APPLICABLE, so its exemption from the length bar is a silent hole"
        );

        // ⛔ Every UNSIZED port row costs a declared line naming the reason and the NEXT ACTION.
        for m in &unsized_rows {
            assert!(
                UNSIZED_PORT_ROWS.iter().any(|(needle, _)| m.starts_with(needle)),
                "a PORT row is UNSIZED but is not declared in UNSIZED_PORT_ROWS: {m}"
            );
        }
        for (needle, reason) in UNSIZED_PORT_ROWS {
            assert!(
                unsized_rows.iter().any(|m| m.starts_with(needle)),
                "UNSIZED_PORT_ROWS declares '{needle}' but no PORT row is unsized — the escape has \
                 outlived its reason and the entry should go"
            );
            assert!(reason.len() > 80, "the UNSIZED reason for '{needle}' is a placeholder, not a reason");
            assert!(
                reason.contains("NEXT ACTION"),
                "the UNSIZED reason for '{needle}' names no NEXT ACTION, so nothing retires it"
            );
        }
    }

    #[test]
    fn the_only_dropped_because_rows_are_the_declared_ones() {
        let declared: BTreeSet<&str> = DECLARED_DROPS.iter().copied().collect();
        let actual: BTreeSet<String> = ROWS
            .iter()
            .filter(|r| r.cls == RefusalClass::DroppedBecause)
            .map(|r| format!("{} {}", r.file, r.message))
            .collect();
        assert_eq!(
            actual.len(),
            DECLARED_DROPS.len(),
            "the DROPPED-BECAUSE set changed: {} rows against {} declared.  ⛔ Under D-C a new entry \
             needs an OWNER EXCEPTION, not a row edit.\n  rows: {:#?}",
            actual.len(),
            DECLARED_DROPS.len(),
            actual
        );
        for a in &actual {
            assert!(
                declared.contains(a.as_str()),
                "an undeclared DROPPED-BECAUSE row: [{a}].  That column is CLOSED without an owner exception."
            );
        }
    }

    /// ★★★ **NO NON-PORT ROW MAY CARRY A PORT IDIOM — the class whose own definition contradicts its
    /// message.**  Added 2026-12-28 after TWO capability gaps were found hiding in `Precondition`.
    ///
    /// ⛔⛔ **WHY THIS SHAPE IS INVISIBLE TO EVERY OTHER GUARD.**  `Precondition` means *"a flag needs its
    /// companion data or model to mean anything … THE REFERENCE REQUIRES THE SAME, so refusing narrows
    /// nothing"*, and `every_row_whose_class_does_not_determine_its_disposition_says_what_it_is` therefore
    /// asks a `Precondition` row for NOTHING — its class is taken to settle it.  So a row that says
    /// *"… is not ported"* while classed `Precondition` asserts both *"there is no gap"* and *"there is a
    /// gap"*, and no census was reading the contradiction.
    ///
    /// ✔ **BOTH HITS WERE REAL, AND IN OPPOSITE WAYS — which is why the check is on the CONTRADICTION and
    /// not on the conclusion.**
    /// * `-m <codon.json>` with no codon owner: the message claimed *"the standalone fixed-codon-Q native
    ///   path is not yet ported"*.  MEASURED byte-identical cross-tier on 13 of 13 cuts ⇒ **the guard stood
    ///   in front of WORKING CODE** and was deleted.
    /// * `-m <profile-mixture>.json` with no owner: the message claims the per-class `(Q_c, pi_c)` seam is
    ///   unported.  MEASURED that the REFERENCE runs it at exit 0 ⇒ **a genuine gap**, correctly described
    ///   and wrongly classed, re-classed to `Port`.
    /// ⇒ one was an over-refusal and one was an under-counted port; the single thing they shared was a
    /// non-Port class carrying a Port idiom.
    ///
    /// ⚠ **SCOPED TO THE THREE CLASSES WHERE THE PHRASE IS NEVER LEGITIMATE.**  `MirroredRefusal` is
    /// deliberately EXCLUDED: a mirrored row's message may say *"deferred-by-name"* while the row records
    /// that the reference refuses too, and ✔ all six current such rows were read by hand and are correct.
    /// Including them would make this fire on correct rows, which is how a guard gets switched off.
    #[test]
    fn no_non_port_row_claims_something_is_unported() {
        const PORT_IDIOMS: [&str; 3] = ["not ported", "not yet ported", "deferred-by-name"];
        // ⛔ These three say, by definition, that there is NO capability gap.  `MirroredRefusal` says the
        //   reference refuses too, which is compatible with the phrase; it is excluded on purpose.
        let suspect: Vec<String> = ROWS
            .iter()
            .filter(|r| {
                matches!(
                    r.cls,
                    RefusalClass::Precondition
                        | RefusalClass::ArgumentValidation
                        | RefusalClass::ErrorPropagation
                )
            })
            .filter(|r| {
                let m = r.message.to_ascii_lowercase();
                PORT_IDIOMS.iter().any(|i| m.contains(i))
            })
            .map(|r| format!("[{}] {} {}", r.cls.name(), r.file, &r.message[..r.message.len().min(140)]))
            .collect();
        assert!(
            suspect.is_empty(),
            "{} row(s) are classed as needing no port while their own message says something is NOT \
             PORTED.  A `precondition` is about missing companion DATA and an `argument-validation` about \
             a malformed VALUE \u{2014} neither can be a port gap, so the row contradicts itself and the \
             capability is going uncounted.  Decide which half is true: if the reference REQUIRES the same \
             thing, drop the port idiom from the message; if the reference RUNS it, the row is a `Port` \
             (or a `ReferenceDefect`) and belongs in the funded queue.\n  {}",
            suspect.len(),
            suspect.join("\n  ")
        );

        // ⛔ NON-VACUITY: the three classes must actually be POPULATED, or this passes by having nothing
        //   to look at.  (Measured 2026-12-28: 59 + 65 + 83 = 207 of the 318 rows.)
        let scanned = ROWS
            .iter()
            .filter(|r| {
                matches!(
                    r.cls,
                    RefusalClass::Precondition
                        | RefusalClass::ArgumentValidation
                        | RefusalClass::ErrorPropagation
                )
            })
            .count();
        assert!(
            scanned > 150,
            "only {scanned} rows are in the three scanned classes \u{2014} either the classes were renamed or \
             the register shrank dramatically; this census is reading almost nothing."
        );
    }

    #[test]
    fn the_class_set_is_exactly_the_ten_and_none_is_an_unconditional_narrowing() {
        // ⛔ A `permanent-narrowing` class is ABSENT BY DIRECTIVE (D-C), and in Rust the enum is the
        //    enforcement: this test guards the SECOND half — that nobody encodes one as prose.
        //
        // ★★ WIDENED 9 → 10 on 2026-12-28 UNDER AN EXPLICIT OWNER EXCEPTION, which is the mechanism this
        //    assertion's own failure message demanded (*"that needs an owner exception, not a code
        //    change"*).  `reference-defect` is the new member.  ⚠ It is NOT a permanent narrowing: every
        //    one of its rows is lifted the day the REFERENCE is fixed, and
        //    `every_reference_defect_row_names_what_would_lift_it` is what holds that line — without it the
        //    class WOULD be what D-C bars.  ⇒ widening this literal again needs the same conversation.
        assert_eq!(RefusalClass::ALL.len(), 10);
        let names: BTreeSet<&str> = RefusalClass::ALL.iter().map(|c| c.name()).collect();
        assert_eq!(names.len(), 10, "two classes render to the same name");
        assert!(
            !names.contains("permanent-narrowing"),
            "a permanent-narrowing class has appeared; that needs an owner exception, not a code change"
        );
        for c in RefusalClass::ALL {
            assert!(
                c.disposition().len() > 80,
                "class {} has a placeholder disposition, not one a reader can check a row against",
                c.name()
            );
        }
        // Every class the rows use must be one of the nine — true by construction in Rust, asserted
        // so the enum's totality is stated rather than assumed.
        for r in ROWS {
            assert!(RefusalClass::ALL.contains(&r.cls), "{}: unknown class", row_key(r));
        }
    }

    #[test]
    fn a_native_only_tooling_row_names_a_subcommand_the_reference_does_not_have() {
        // ★ The REFERENCE register asserted this class per row.  Here it is CHECKED against the
        //   measured native-only subcommand set, in both directions — which is the direction that
        //   has teeth: a `port` row inside a native-only subcommand is a contradiction, because a
        //   subcommand the reference does not have cannot narrow a capability it offers.
        let native_only: BTreeSet<&str> = NATIVE_ONLY_SUBCOMMANDS.iter().copied().collect();
        let mut bad: Vec<String> = Vec::new();
        let mut covered: BTreeSet<&str> = BTreeSet::new();
        for r in ROWS {
            let sub = subcommand_of(r.file);
            let is_native_only = sub.is_some_and(|s| native_only.contains(s));
            if r.cls == RefusalClass::NativeOnlyTooling {
                match sub {
                    Some(s) if native_only.contains(s) => {
                        covered.insert(s);
                    }
                    // ★ A top-level global the reference does not have is the same disposition one
                    //   level up: it cannot narrow a capability the reference offers.  Checked, not
                    //   asserted — the row's own MESSAGE must name the flag.
                    None if r.file == "main.rs"
                        && NATIVE_ONLY_GLOBAL_FLAGS.iter().any(|f| r.message.contains(f)) =>
                    {
                        covered.insert("main.rs");
                    }
                    _ => bad.push(format!(
                        "{}: classed native-only-tooling, but {} is neither a file of a subcommand in \
                         NATIVE_ONLY_SUBCOMMANDS nor a main.rs refusal naming a flag in \
                         NATIVE_ONLY_GLOBAL_FLAGS",
                        row_key(r),
                        r.file
                    )),
                }
            } else if is_native_only && matches!(r.cls, RefusalClass::Port | RefusalClass::MirroredRefusal) {
                bad.push(format!(
                    "{}: classed {} inside {}, a subcommand the REFERENCE DOES NOT HAVE — it can \
                     neither narrow nor mirror a capability the reference offers",
                    row_key(r),
                    r.cls.name(),
                    r.file
                ));
            }
        }
        assert!(bad.is_empty(), "{} row(s) contradict the native-only set:\n  {}", bad.len(), bad.join("\n  "));
        assert!(
            covered.len() >= 3,
            "only {} native-only subcommand(s) carry a row; the cross-check is nearly vacuous",
            covered.len()
        );
    }

    #[test]
    fn the_population_covers_both_refusal_idioms() {
        // ⛔ The widening is the point of this module's existence: the reference register scanned
        //    `die()` ALONE and so covered 72.6 % of the refusal surface, with two DECLARED CAPABILITY
        //    NARROWINGS (codon `init` — since PORTED — and codon `calibrate-weights`) sitting in the other
        //    27.4 %.  A regression to one idiom must fail here, not pass quietly with a smaller
        //    population.
        let sites = extract_refusals();
        let die = sites.iter().filter(|r| r.idiom == Idiom::Die).count();
        let ee = sites.iter().filter(|r| r.idiom == Idiom::EprintlnExit).count();
        assert!(die >= 200, "the die() population collapsed to {die}");
        assert!(ee >= 80, "the eprintln!/exit(1) population collapsed to {ee} — the 27.4 % the reference could not see");

        // The measured capability narrowing must be IN the population and classed PORT.
        //
        // ★ THIS LIST SHRANK 2026-12-22, which is the healthy direction: codon `init` was one of the two
        //   and is now PORTED (byte-identical to the reference), so its row is gone and asserting it would
        //   be asserting a refusal that no longer exists.  ⚠ Its sibling SURVIVES and is still the right
        //   guard — for a DIFFERENT reason than it carried: `calibrate-weights` on a codon model runs the
        //   standalone fixed-codon-Q chain, which `mcmc` refuses by its own guard, and lifting it was
        //   MEASURED to diverge (topoESS 6.9 vs 9.4) while a protein control agrees exactly.
        //   ⇒ if THIS one is ever ported too, replace it with another live `eprintln!/exit(1)` refusal
        //   rather than deleting the loop: the point is that the second idiom stays covered.
        for needle in ["calibrate-weights on a codon model"] {
            let row = ROWS.iter().find(|r| r.message.contains(needle));
            let row = row.unwrap_or_else(|| {
                panic!("the declared narrowing '{needle}' has no register row — it is the one the \
                        reference's narrower population could not see")
            });
            assert_eq!(
                row.cls,
                RefusalClass::Port,
                "'{needle}' is a MEASURED capability gap (the reference runs it); it must be classed port"
            );
            assert!(
                sites.iter().any(|s| s.message.contains("calibrate-weights on a codon model") && s.idiom == Idiom::EprintlnExit),
                "'{needle}' is no longer reached through the eprintln!/exit(1) idiom; re-check the extractor"
            );
        }
    }

    /// ★★ The CHECKED half of the `--replica` native-only-readouts row's re-class (port →
    /// mirrored-refusal, 2026-12-25).  That row's `why` rests on a FACT about the OTHER tier —
    /// `--sample-histories` / `--move-stats` / `--trajectory-hash` are not flags the reference has —
    /// and a fact about the other tier is exactly what a register cannot keep true by itself.
    ///
    /// ⛔ It is written to GO STALE: the day the reference gains any of the three, this fails and the
    /// row has to go back to `port`, because the refusal would then be narrowing a real capability.
    /// ⚠ The CONTROL is what makes it a measurement rather than a tautology — four flags the reference
    /// DOES have must be PRESENT, so a `specs_for` that returned nothing cannot pass it.
    #[test]
    fn the_replica_native_only_readouts_have_no_reference_flag() {
        // ⛔⛔ `cli_flag` IS NOT A BARE FLAG, and an exact-match membership test against it is wrong in
        //    BOTH directions.  ✔ MEASURED on the live spec: it carries the ARGUMENT PLACEHOLDER and may
        //    list a short alias — `"--target-ess <N>"`, `"-m, --model <file>"` — so `contains("--target-ess")`
        //    reports a REFERENCE flag as native-only.  My first version of this guard did exactly that and
        //    its CONTROL half caught it, which is the control working.  (Same class as the
        //    `native-cli-flag-surface` scrape that missed all NINE short-aliased flags.)
        //    ⚠ It is also `String`, not `&'static str` — the recorded trap that made an earlier population
        //    guard compile clean under `cargo check` and fail in the gate run.
        let mut flags: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for s in evolmoves::cli::options_spec::specs_for("mcmc") {
            for part in s.cli_flag.split(',') {
                let tok: String = part.trim().chars().take_while(|c| !c.is_whitespace()).collect();
                if tok.starts_with('-') { flags.insert(tok); }
            }
        }
        for f in ["--sample-histories", "--move-stats", "--trajectory-hash"] {
            assert!(!flags.contains(f),
                "{f} is now a REFERENCE flag — the `--replica` readout row must go back to C::Port, \
                 because refusing it would then narrow a capability the reference offers");
        }
        for f in ["--nn-log-trajectories", "--diagnostics-json", "--target-ess", "--auto-burn-in"] {
            assert!(flags.contains(f),
                "the control flag {f} is missing from specs_for(\"mcmc\") — this check cannot \
                 discriminate, so its negative half proves nothing");
        }
    }

    #[test]
    fn the_stated_counts_are_the_derived_counts_exactly() {
        let sites = extract_refusals();
        assert_eq!(sites.len(), STATED_SITES, "the site count moved");
        assert_eq!(ROWS.len(), STATED_ROWS, "the row count moved");
        assert_eq!(keyed(&sites).len(), STATED_ROWS, "distinct keys and rows must agree one-to-one");
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        for r in ROWS {
            *by.entry(r.cls.name()).or_insert(0) += 1;
        }
        for (cls, n) in STATED_BY_CLASS {
            assert_eq!(
                by.get(cls.name()).copied().unwrap_or(0),
                n,
                "class {} is stated as {} rows",
                cls.name(),
                n
            );
        }
        let stated_total: usize = STATED_BY_CLASS.iter().map(|(_, n)| n).sum();
        assert_eq!(stated_total, STATED_ROWS, "the stated per-class counts do not sum to the stated row count");
    }

    #[test]
    fn the_scan_is_code_aware_and_production_only() {
        // ⛔ Each of these cost a measurement.  The reference extractor read RAW source, and against
        //    this crate that scraped FOUR phantom refusals out of comment prose (`mcmc.rs` ×3,
        //    `score_msa.rs` ×1 — all the word `die()` inside an explanatory comment), and spliced a
        //    comment's text into the middle of a fifth's real message.
        let src = r#"
            fn a() {
                // a comment mentioning die("phantom") must not be scraped
                /* nor a block comment with die("phantom2") in it */
                let s = "a string containing die(\"phantom3\")";
                if bad { die(format!("REAL: {x} is wrong")); }
            }
        "#;
        let got = refusals_in("probe.rs", src);
        assert_eq!(got.len(), 1, "expected exactly the one real site, got {got:#?}");
        assert_eq!(got[0].message, "REAL: {x} is wrong");

        // ⛔⛔ A COMMENT DIRECTLY ABOVE A `die(` MUST NOT HIDE IT.  The preceding-character guard
        //    exists to skip `maybe_die(`, but read off the RAW source it lands on the comment's last
        //    LETTER instead of on code, and the refusal vanishes from the census with nothing red —
        //    the one failure mode this file must not have.  ✔ MEASURED live 2026-12-24 (a
        //    `// ... verbatim` line hid a real `--leaf-annotations` refusal); the tell was
        //    arithmetic, three new sites reported as two.
        let src_c = r#"
            fn c() {
                let Some(x) = f(y) else {
                    // the reference's own wording, verbatim
                    die(format!("REAL: entry {e} must be feature=file"))
                };
                if z { maybe_die(format!("NOT a refusal — identifier ending in die")); }
            }
        "#;
        let got_c = refusals_in("probe_c.rs", src_c);
        assert_eq!(got_c.len(), 1, "a comment above a die( hid it, or maybe_die( leaked in: {got_c:#?}");
        assert_eq!(got_c[0].message, "REAL: entry {e} must be feature=file");

        // ⚠ And `fn die(`'s own definition stays excluded by that same test — the last CODE
        //   character before it is the `n` of `fn`, whatever comments sit above.
        let src_d = "// a doc comment ending in a word
fn die(msg: String) -> ! { eprintln!(\"{msg}\"); exit(1) }
";
        let got_d = refusals_in("probe_d.rs", src_d);
        assert!(
            got_d.iter().all(|r| r.idiom != Idiom::Die),
            "die's own definition was scraped as a refusal: {got_d:#?}"
        );

        // The enclosing BLOCK, not the nearest preceding `eprintln!`: a refusal may print a header
        // and then a continuation, and an unrelated print may sit just above an exit.
        let src2 = r#"
            fn b() {
                if !quiet { eprintln!("Parsing..."); }
                if empty {
                    eprintln!("Error: nothing found.");
                    eprintln!("  Known: {}", list.join(", "));
                    exit(1);
                }
            }
        "#;
        let got2 = refusals_in("probe2.rs", src2);
        assert_eq!(got2.len(), 1, "{got2:#?}");
        assert_eq!(got2[0].message, "Error: nothing found. Known: {} ,");
        assert!(!got2[0].message.contains("Parsing"), "an unrelated print leaked in from another block");

        // Production-only truncation.
        let src3 = "fn c() { die(\"real\"); }\n#[cfg(test)]\nmod t { fn d() { die(\"fixture\"); } }\n";
        let got3 = refusals_in("probe3.rs", src3);
        assert_eq!(got3.len(), 1);
        assert_eq!(got3[0].message, "real");

        // ⛔ …but a `#[cfg(test)] mod foo;` DECLARATION must NOT truncate: it names another file, and
        //    the production code below it is still production.  This is the defect that hid `main.rs`'s
        //    three global-flag refusals the moment this module was declared there.
        let src4 = "mod a;\n#[cfg(test)]\nmod reg;\nfn f() { die(\"below the declaration\"); }\n                    #[cfg(test)]\nmod t { fn g() { die(\"fixture\"); } }\n";
        let got4 = refusals_in("probe4.rs", src4);
        assert_eq!(
            got4.len(),
            1,
            "a cfg(test) MODULE DECLARATION truncated the file, hiding production refusals below it: {got4:#?}"
        );
        assert_eq!(got4[0].message, "below the declaration");

        // ★ And the self-reference: THIS file is full of refusal text in string literals, and its
        //   first item is `#[cfg(test)]`, so the uniform rule makes it contribute nothing.  No
        //   by-name exception, which is what keeps the rule honest.
        // ⛔ RE-POINTED 2026-12-28 when this register MOVED out of the `[[bin]]` target (a one-line edit
        //    to a `why` string cost 161.7 s of release rebuild to run 50 tests that execute in 0.31 s).
        //    The property is PRESERVED EXACTLY, not weakened: this file still opens with `#[cfg(test)]`,
        //    so it is still the degenerate case the cut must yield NOTHING for — only its path changed.
        //    ⚠ Had the path been left pointing into `src/bin/evolmoves/`, the read would have failed
        //    loudly; had the guard instead been deleted as "no longer applicable", the cut would have
        //    lost its only real-world degenerate case.
        let me = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refusal_register.rs"),
        )
        .expect("read tests/refusal_register.rs");
        assert!(
            refusals_in("tests/refusal_register.rs", &me).is_empty(),
            "the register scraped ITSELF — the production-only cut has moved above the first #[cfg(test)]"
        );
        assert!(me.contains("codon/multi-char-alphabet init"), "the self-reference check is vacuous");
    }

    /// ★★★ **W6.B — a `--help` string may not tell a user a flag is unavailable when the binary RUNS it.**
    ///
    /// ⛔⛔ **This is the worst tier for a stale refusal, and it is the one nothing checked.**  The
    /// refusal register guards the `die()` messages; the deferral census guards `DEFERRED-BY-NAME`
    /// comments.  **`--help` was guarded by nothing** — and it is the tier a user reads *INSTEAD OF*
    /// trying the flag, so a stale *"Not available in this binary"* does not merely mislead a
    /// maintainer: it **suppresses a shipped capability at the point of use**.  Nobody files a bug
    /// about a flag the tool told them it does not have.
    ///
    /// ✔ **MEASURED 2026-12-28, by running the binary with each of the 17 flags whose help claimed
    /// unavailability: TEN of them RAN.**  `--families` printed *"Multi-family: 2 families"*;
    /// `--shared-tree` printed *"Mode-b shared tree: 2 families on ONE tree"*; `--manifest`,
    /// `--diagnostics-json` and `--nn-log-trajectories` each WROTE a non-empty file (8398 / 1564 /
    /// 1271 bytes); `--max-seconds` and `--adapt-ladder` ran; `--ledger-tier` and `--leaf-annotations`
    /// rejected only a bad VALUE or FORMAT, which is a flag that is implemented.  With
    /// `--shared-topology-moves` — whose help said *"Not available"* while the source comment beside it
    /// said *"is PORTED"* — that is **ELEVEN of twenty** help strings denying a shipped capability.
    ///
    /// ## ★ The rule, and why it is one-directional
    /// A flag whose help claims unavailability MUST be named by a refusal the binary can actually
    /// emit.  The converse — every refused flag's help says so — is deliberately NOT asserted: most
    /// refusals here are about flag COMBINATIONS (`--summed-out-msa × --align-aux uniform`), and a
    /// flag that is fine alone should not have to apologise in its own help text.  A guard that
    /// demanded that would produce false failures on correct help, which is how a guard gets switched
    /// off.
    ///
    /// ⚠ It reads the message text, never the exit code: a flag can exit non-zero for its own
    /// precondition (`--adapt-ladder` without `--replica`) while being fully implemented, which is
    /// exactly the invalid-probe trap this estate has recorded four times.
    #[test]
    fn no_help_string_claims_a_flag_is_unavailable_unless_a_refusal_names_it() {
        // ★ ONE list, read by BOTH channels (hoisted 2026-12-29 when channel two was added — a second
        //   copy is how the two halves would come to disagree about what a narrowing claim even is).
        // ⛔⛔ THE IDIOM LIST IS WIDER THAN THE PHRASE THIS CENSUS SHIPPED WITH, AND A MEASURED MISS IS
        //    WHY.  The first version keyed on *"not available in this binary"* alone, and its own
        //    landmark named the limit: *"a future author who invents a new way to say 'unsupported' is
        //    invisible to it"*.  ✔ That happened within 24 hours, to a flag the same programme had just
        //    SHIPPED: `--shared-topology-beta`'s help still read *"Only 0 (the default, uniform) is
        //    supported: a weighted draw needs a forward/reverse selection ratio this engine does not
        //    compute"* a full day after the port computed it.
        // ⚠ Deliberately NOT a general "sounds negative" heuristic: each entry is a phrase this codebase
        //    has actually used to tell a user a flag is narrowed, and widening it further would start
        //    firing on correct help (which is how a guard gets switched off).
        const NARROWING_CLAIMS: [&str; 4] = [
            "not available in this binary",
            "not ported",
            "refused rather than",
            "is supported:",
        ];
        let args_src = std::fs::read_to_string(native_bin_dir().join("args.rs")).expect("read args.rs");

        // (doc comment, flag) pairs — a line scan, because the claim lives in the COMMENTS that the
        // code lexer exists to strip.  The doc block is the run of `///` lines immediately above the
        // `#[arg(long = "…")]` attribute, so it is bounded by the source's own structure.
        let lines: Vec<&str> = args_src.lines().collect();
        let mut claimed: BTreeSet<String> = BTreeSet::new();
        for (i, l) in lines.iter().enumerate() {
            let Some(rest) = l.trim().strip_prefix("#[arg(long = \"") else { continue };
            let Some(flag) = rest.split('"').next() else { continue };
            let mut doc = String::new();
            let mut j = i;
            while j > 0 && lines[j - 1].trim().starts_with("///") {
                doc.insert_str(0, lines[j - 1].trim().trim_start_matches("///").trim());
                doc.insert(0, ' ');
                j -= 1;
            }
            let d = doc.to_ascii_lowercase();
            // ⛔⛔ THE IDIOM LIST IS WIDER THAN THE PHRASE THIS CENSUS SHIPPED WITH, AND A MEASURED
            //    MISS IS WHY.  The first version keyed on *"not available in this binary"* alone, and
            //    its own landmark named the limit: *"a future author who invents a new way to say
            //    'unsupported' is invisible to it"*.  ✔ That happened within 24 hours, to a flag the
            //    same programme had just SHIPPED: `--shared-topology-beta`'s help still read *"Only 0
            //    (the default, uniform) is supported: a weighted draw needs a forward/reverse
            //    selection ratio this engine does not compute"* a full day after the port computed it.
            //    ⇒ a narrowing CLAIM is not one phrase, so the census reads the family.
            // ⚠ Deliberately NOT a general "sounds negative" heuristic: each entry is a phrase this
            //    codebase has actually used to tell a user a flag is narrowed, and widening it further
            //    would start firing on correct help (which is how a guard gets switched off).
            if NARROWING_CLAIMS.iter().any(|c| d.contains(c)) {
                claimed.insert(flag.to_string());
            }
        }

        // ★★ CHANNEL TWO — ADDED 2026-12-29 (port-debt I-30).  The same flag's help is AUTHORED TWICE:
        //    `args.rs` doc comments become clap's `--help` (what a CLI user reads), and
        //    `cli/options_spec_table.rs`'s `help:` fields are generated into `ts/options-spec.generated.ts`
        //    and become the WEB UI's help (what a web user reads).  This census guarded only the first.
        // ★ AND THE MEASURED ASYMMETRY IS THE OPPOSITE OF THE OBVIOUS GUESS: on all five flags of the
        //    2026-12-28 help audit the AUTHORED SPEC was RIGHT and the clap help was WRONG —
        //    `options_spec_table.rs` never carried a narrowing claim at all while `args.rs` claimed three
        //    of them unavailable.  ⇒ the staleness is not *docs rot*, it is **the unguarded copy rots**,
        //    which is exactly why the guard must cover both rather than the one that happened to be wrong.
        // ⚠ It is NOT a string-equality check between the channels: the two are written for different
        //    audiences and different lengths on purpose, so only the CLAIM is compared.
        let spec_src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cli/options_spec_table.rs"),
        )
        .expect("read options_spec_table.rs");
        let spec_lines: Vec<&str> = spec_src.lines().collect();
        let mut spec_pairs = 0usize;
        let mut last_flag: Option<String> = None;
        for l in spec_lines.iter() {
            let t = l.trim();
            // ⚠⚠ `find`, NOT `strip_prefix`, AND THE FLOOR IS WHAT CAUGHT THE DIFFERENCE.  In this table
            //    `cli_flag:` shares its line with the field before it
            //    (`manifest_role: ManifestRole::Binding, cli_flag: "-i, --input <file>",`), so a
            //    prefix match finds NOTHING.  ✔ The first version of this scan paired **0** entries and
            //    the non-vacuity floor fired immediately.
            // ★ AND THE MEASUREMENT THAT "VALIDATED" THE IDIOM USED A DIFFERENT MATCHING RULE FROM THE
            //    CODE: `grep -c 'cli_flag: "'` reports 484 because grep searches ANYWHERE in the line,
            //    while `strip_prefix` anchors at the start.  Same string, same file, opposite answers —
            //    the [[binary-sha-mismatch-proves-nothing]] family: *measure with the rule you will
            //    actually run*.
            if let Some(ix) = t.find("cli_flag: \"") {
                let rest = &t[ix + "cli_flag: \"".len()..];
                // `-i, --input <file>` / `--shared-topology-beta <x>` → the LONG flag, without dashes.
                last_flag = rest
                    .split('"')
                    .next()
                    .and_then(|f| f.split(',').map(str::trim).find(|p| p.starts_with("--")))
                    .map(|f| f.trim_start_matches("--").split(' ').next().unwrap_or("").to_string());
                continue;
            }
            let Some(rest) = t.strip_prefix("help: \"") else { continue };
            let Some(flag) = last_flag.take() else { continue };
            spec_pairs += 1;
            let d = rest.to_ascii_lowercase();
            if NARROWING_CLAIMS.iter().any(|c| d.contains(c)) && !flag.is_empty() {
                claimed.insert(flag);
            }
        }
        // ⛔ NON-VACUITY FOR CHANNEL TWO, and it needs its OWN floor rather than sharing channel one's:
        //    the two scans key on completely different idioms, so a reformat of `cli_flag:`/`help:` would
        //    leave the `args.rs` floor perfectly satisfied while this half silently read nothing.
        assert!(
            spec_pairs > 400,
            "the options_spec_table.rs scan paired only {spec_pairs} (cli_flag, help) entries — the \
             literal idiom has changed, so HALF this census is reading nothing while the other half's \
             floor still passes.  Fix the scan, do not relax the floor."
        );

        // ⛔ NON-VACUITY: the scan must find the attribute idiom at all.  If `#[arg(long = …)]` is
        //    ever reformatted (a trailing-comma style, a multi-line attribute) this loop silently
        //    finds nothing and the test passes while checking zero flags.
        let total_flags = lines
            .iter()
            .filter(|l| l.trim().starts_with("#[arg(long = \""))
            .count();
        assert!(
            total_flags > 200,
            "the args.rs flag scan found only {total_flags} `#[arg(long = \"…\")]` attributes — the \
             attribute idiom has changed, so this census is reading nothing.  Fix the scan, do not \
             relax the floor."
        );

        // Every refusal the binary can actually emit, from the shared comment-aware extractor.
        let refusal_msgs: Vec<String> = extract_refusals().iter().map(|r| r.message.clone()).collect();
        assert!(
            refusal_msgs.len() > 100,
            "the refusal extractor returned only {} messages — this census is reading nothing",
            refusal_msgs.len()
        );

        // ⛔⛔ THE REFUSAL MUST NAME THE FLAG *AS UNAVAILABLE*, NOT MERELY MENTION IT — measured, because
        //    the first version of this check was satisfied by evidence of the OPPOSITE.  Perturbing
        //    `--manifest`'s help to re-claim unavailability did NOT trip it, because the binary carries
        //    `--manifest serialize: {e}` and `--manifest write {mpath}: {e}` — I/O-error refusals that
        //    exist precisely BECAUSE the flag is implemented.  A mention test would therefore pass for
        //    every well-implemented sink, i.e. exactly where this guard is most needed.
        let unavailable_idiom = |m: &str| {
            let l = m.to_ascii_lowercase();
            l.contains("not ported")
                || l.contains("deferred-by-name")
                || l.contains("not available")
                || l.contains("does not have")
                || l.contains("does not support")
                || l.contains("is refused")
                || l.contains("are not ported")
                || l.contains("no meaning here")
                // ★ THE VALUE-ENUMERATION FORM.  A flag can be live while ONE of its VALUES is not, and
                //   the way this binary says so is `--reattach-attach must be likelihood|uniform` — an
                //   argument validation that refuses `nn` by omitting it.  Without this the census
                //   reports such a flag as lying when its help is exactly right, and a guard that fails
                //   on correct help is a guard somebody switches off.
                // ⛔ It does NOT re-open the false negative this list was built for: the `--manifest`
                //   hole was an I/O-error refusal (`--manifest serialize: {e}`), which carries no "must
                //   be".  ✔ Checked, not assumed — that perturbation still bites.
                || l.contains("must be")
        };
        let unavailable_msgs: Vec<&str> = refusal_msgs
            .iter()
            .filter(|m| unavailable_idiom(m))
            .map(|s| s.as_str())
            .collect();
        let mut liars: Vec<String> = Vec::new();
        for flag in &claimed {
            let named = unavailable_msgs.iter().any(|m| m.contains(&format!("--{flag}")));
            if !named {
                liars.push(format!("--{flag}"));
            }
        }
        assert!(
            liars.is_empty(),
            "{} `--help` string(s) claim \"Not available in this binary\" for a flag that NO refusal \
             names, i.e. the binary accepts it:\n  {}\n\n⛔ `--help` is the tier a user reads INSTEAD \
             of trying the flag, so a stale claim here suppresses a shipped capability at the point of \
             use.  Either correct the help text to say what the flag DOES, or add the refusal it \
             claims.  (Measured 2026-12-28: ten such strings had accumulated, including --families \
             and --shared-tree, both of which run.)",
            liars.len(),
            liars.join("\n  ")
        );

        // ★ The checked literal: the TWELVE flags whose narrowing is MEASURED TRUE.  Pinned as a
        //   SET in both directions, so lifting one of these capabilities without correcting its help
        //   turns this red — which is the whole failure mode, caught on the lift rather than months
        //   later by somebody running the binary by hand.
        // ★★ 7 → 12 on 2026-12-28 when the claim idiom was widened past *"not available in this
        //   binary"*.  ⛔ That is NOT five new refusals: all five were ALREADY refused and already had
        //   rows; the census simply could not SEE their help text before.  The same widening found
        //   THREE genuinely stale strings in the same pass — `--max-branch-length` (its refusal lifted
        //   2026-12-07, so the help had been wrong for 21 days), `--align-aux` ('uniform' is threaded
        //   end-to-end and ✔ MEASURED to change the trace) and `--trait-kind` (lifted under S7, whose
        //   own source comment records the kind as deliberately inert natively) — none of which the
        //   original idiom could reach.  ⇒ the census's blind spot was bigger than its catch.
        let stated: BTreeSet<String> = [
            "allow-ts-fallback", "asdsf", "auto", "chains", "ladder-coup", "reattach-attach",
            "rung-concurrency", "s-coup", "tkfdp-anneal-rungs", "trace-dashboard",
            "weight-tkfdp-topology",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            claimed, stated,
            "the set of flags whose help claims unavailability has changed.  Added: {:?}.  Removed: \
             {:?}.  A REMOVED flag means a capability shipped — correct its help text and drop it from \
             `stated`.  An ADDED flag means a new refusal — keep it only if the binary really refuses \
             it by name.",
            claimed.difference(&stated).collect::<Vec<_>>(),
            stated.difference(&claimed).collect::<Vec<_>>()
        );
    }

    /// ★★★ **THE CONDITION THAT MAKES THE D-C EXCEPTION HONEST.**
    ///
    /// `C::ReferenceDefect` exists under an owner exception granted on 2026-12-28, and the exception was
    /// granted on the understanding that the class is **CONDITIONAL**: each member is refused only while
    /// the REFERENCE behaves as measured, and is lifted the day the reference is fixed.
    ///
    /// ⛔⛔ **That is a claim about the FUTURE, and the only thing that keeps it from being empty is this
    /// assertion.**  A `ReferenceDefect` row that does not say what would lift it is indistinguishable
    /// from a permanent narrowing — exactly what D-C bars — so the class would quietly become the thing
    /// the directive forbids, one undocumented row at a time.
    ///
    /// ⚠ The accepted forms are deliberately narrow: a GitHub issue reference (`#NN` / `issue #NN`), or
    /// prose naming what the reference must do differently.  A row saying merely *"the reference is
    /// wrong"* does NOT pass: that states the diagnosis, not the exit.
    #[test]
    fn every_reference_defect_row_names_what_would_lift_it() {
        let rows: Vec<&Row> = ROWS.iter().filter(|r| r.cls == RefusalClass::ReferenceDefect).collect();
        // ⛔ NON-VACUITY: the class must be INHABITED, or this guard passes by having nothing to check —
        //    and an empty terminal class is itself a signal (it would mean the four rows were re-classed
        //    away without this assertion being re-pointed).
        assert!(
            rows.len() >= 4,
            "expected at least the four measured reference-defect rows, found {}.  If a row left this \
             class, say where it went; if the class is empty, delete it rather than leaving an \
             unenforced owner exception standing.",
            rows.len()
        );
        let mut silent: Vec<String> = Vec::new();
        for r in rows {
            // ⛔ BOTH fields, and this was MEASURED — the first draft read `why` alone and reported two
            //    FALSE positives: `--beta-power` cites "(GitHub issue #76)" and `--final-target` cites
            //    "Filed as GitHub issue #77" in their user-facing MESSAGE, which is the better place for
            //    it (the user reading the refusal is the one who wants to know when it lifts).
            let w = &format!("{} {}", r.message, r.why.unwrap_or(""));
            let cites_issue = w.contains('#')
                && w.split('#').skip(1).any(|t| t.chars().next().is_some_and(|c| c.is_ascii_digit()));
            // ⛔ CASE-INSENSITIVE, and that was MEASURED too: the first draft matched the literals
            //    "the day the reference" and "goes red", while the row that needed it says "the day the
            //    REFERENCE's rate4site" and "go red by design".  A case-sensitive literal match on prose
            //    produces FALSE failures on correct rows, which is how a guard gets switched off — the
            //    same reasoning `cited-paths.ts` gives for refusing to guess.
            let lw = w.to_ascii_lowercase();
            let names_the_exit = ["ts-side fix", "when the reference", "the day the reference",
                                  "reference is fixed", "once issue", "lifted then", "go red",
                                  "goes red", "reference change"]
                .iter()
                .any(|k| lw.contains(k));
            if !(cites_issue || names_the_exit) {
                silent.push(row_key(r));
            }
        }
        assert!(
            silent.is_empty(),
            "{} reference-defect row(s) do not name what would LIFT them:\n  {}\n\n⛔ The D-C exception \
             for this class was granted on the understanding that every member is CONDITIONAL — refused \
             while the reference behaves as measured, lifted when it is fixed.  A row that does not say \
             what would lift it is a PERMANENT narrowing, which the directive bars.  Cite the issue, or \
             state what the reference must do differently.",
            silent.len(),
            silent.join("\n  ")
        );
    }
}
