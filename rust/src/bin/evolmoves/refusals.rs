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
            // Exclude `die`'s own definition, and any identifier merely ending in `die`.
            let before = src[..at].trim_end();
            if before.ends_with("fn") {
                continue;
            }
            if before.chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_') {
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
        pub(crate) const ALL: [RefusalClass; 9] = [
            C::Port,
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
            matches!(self, C::Port | C::MirroredRefusal | C::CompositionGuard | C::DroppedBecause)
        }

        /// What the class means as a disposition — written once, here, rather than per row.
        pub(crate) fn disposition(self) -> &'static str {
            match self {
                C::Port =>
                    "The reference RUNS it and the native refuses, so it is a capability gap.  D-C funds every \
                     one of these; the row names the W6.B item it maps to (or records that W6.B has no row for \
                     it) and a size.",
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
    pub(crate) const UNSIZED_PORT_ROWS: [(&str, &str); 1] = [(
        "an EXTENDED observed residue",
        "The refusal could not be made to FIRE.  MEASURED 2026-12-06: an IUPAC code with --sample-cat runs on \
         both tiers (exit 0), and `*` placeholder rows with --sample-tkfdp also run on both, matching the source \
         comment that tkfdp works with `*` and is refused only under --electric-monk.  So the guard is narrower \
         than its message, or its live trigger is an owner not probed.  NEXT ACTION: find the owner that trips \
         it; a size before that would be a guess.",
    )];

    /// The three DROPPED-BECAUSE rows, pinned so a fourth cannot be slipped in.
    ///
    /// ⛔ Under D-C this set is CLOSED without an owner exception.  Two premises are demonstrably
    /// gone; the third is the one standing owner-approved omission (cap>2 dynfield).
    pub(crate) const DECLARED_DROPS: [&str; 3] = [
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
        pub(crate) const STATED_SITES: usize = 362;
        pub(crate) const STATED_ROWS: usize = 317;
    pub(crate) const STATED_BY_CLASS: [(RefusalClass, usize); 9] = [
        (C::Port, 38),
        (C::MirroredRefusal, 31),
        (C::CompositionGuard, 8),
        (C::DroppedBecause, 3),
        (C::Precondition, 61),
        (C::ArgumentValidation, 61),
        (C::ErrorPropagation, 79),
        (C::NativeOnlyTooling, 33),
        (C::InternalInvariant, 3),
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
        // ── `--families` (F-1, the UNCOUPLED cut) ──────────────────────────────────────────────
        // ⚠ FOUR of these five are the REFERENCE's own wording (`ts/cli/evolmoves.ts
        //   runFamiliesMode`), so they are MIRRORED, not narrowings: the reference refuses the same
        //   four compositions in its own first cut.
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
            message: "--families with a rate mixture is not ported: the reference POOLS {} across \
                families (its own \"Shared (global) parameters\" line names them), and a shared-parameter \
                move is accepted over the SUM of the per-family data likelihoods. Running them uncoupled \
                would give each family its OWN copy, targeting prior^F instead of prior — a DIFFERENT \
                STATIONARY LAW, not a slower chain. Run each family separately, or drop the mixture. ,",
            cls: C::Port,
            w6b: Some("W6.B - `--families` coupled RATE MIXTURE (rates.gammaAlpha / gammaK / invariantFraction)"),
            size: Some(PortSize::M),
            why: Some("A MEASURED SILENT WRONG ANSWER, refused 2026-12-21. `--families --gamma 4` \
                printed \"No shared sampling terms\"and ran N INDEPENDENT families, each sampling its \
                OWN rates.gammaAlpha - targeting prior^F instead of prior, a DIFFERENT STATIONARY LAW \
                rather than a slower chain, at exit 0 with a plausible file. MEASURED: the reference \
                POOLS them by name - `--gamma 4` gives rates.gammaAlpha + rates.gammaK, `--invariable` \
                gives rates.invariantFraction. The pre-existing guard was `gtr && (gamma || \
                invariable)`, so a mixture WITHOUT --gtr fell straight through: the owner is the RATE \
                MIXTURE itself, not its combination with --gtr. Same class as the --gtr --families \
                defect F-5 fixed. SIZED M: the two movers are SCALAR slides (alphaSlide / pInvSlide), \
                far simpler than the mixfrag mixture or the five mixdom slot families, and the engine \
                already pools Holmes-Rubin stats ACROSS RATE CLASSES (engine_holmes_rubin_estep_gtrmix). \
                The TERM ORDER is measured and load-bearing: run-analysis.ts pushes gtr at :650, \
                gammaIidRateMixture at :656, invariableSites at :661 and indelRates at :685, so the two \
                new movers sit BETWEEN gtr and indel."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families with --gtr and a rate mixture (--gamma / --invariable) is not ported: the POOLED Holmes-Rubin E-step needs ONE shared substitution model, but the mixture values are per-family state here, so pooling under a mixture would score each family's statistic at another family's mixture. Run --gtr --families without the mixture, or use the TypeScript CLI — deferred-by-name.",
            cls: C::Port,
            w6b: Some("W6.B — `--families` coupled --gtr under a rate mixture (`doc/plans/rust-families.md`)"),
            size: Some(PortSize::M),
            why: Some("The reference RUNS this.  ⛔ Refused rather than approximated because the pooled \
                conditional needs ONE shared substitution model: `pooledHolmesRubinStats` sums each \
                family's E-step under the SAME `sub`, while `rates.gammaAlpha` / `p_inv` are per-family \
                state on this path, so pooling under a mixture would score one family's sufficient \
                statistic at another family's mixture.  Lifting it is the mixture's LINKAGE question — \
                whether the mixture parameters are themselves shared — not a transcription gap."),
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
            cls: C::Port,
            w6b: Some("not a W6.B item - a REFERENCE defect, GitHub issue #72"),
            size: Some(PortSize::S),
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
            message: "marginal-likelihood: {flag} is not wired on the native tier ({why}). The reference accepts it; this \
                is a PORT GAP, not a refusal on the merits.",
            cls: C::Port,
            w6b: Some("ABSENT from W6.B's sized table — it is the TAIL of the `marginal-likelihood` plumbing row: 30 of the \
                subcommand's 41 spec flags were wired 2026-12-16, and these FOUR have no `NativeRunConfig` field at \
                all (`--weight-timevalid-slide[-mtm]` have no dated-mover weights, `--bmtr-defer-pendant` has no \
                field, `--reattach-attach uniform` has only a β and the engine coerces β=0 to 1.0 at use, so no \
                value here MEANS uniform)."),
            size: Some(PortSize::S),
            why: Some("2026-12-16 — ⛔ their spec DEFAULTS are all 0/false, so ACCEPTING the default is faithful and only a \
                NON-default value refuses. That distinction is the point: a flag quietly ignored looks exactly like \
                a flag honoured, and the same subcommand has already produced that failure twice (four move weights \
                falling through to zero, and `--json` parsed-and-ignored). Sized S: three are new `NativeRunConfig` \
                fields, and `--reattach-attach uniform` needs a value that means \"uniform\" rather than a β."),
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
                Fixed built-in matrices: jc69, k80, hky85, f81, lg, wag, jtt, dayhoff, mtrev, hivb, gy94 (+ aliases \
                jc, k2p, hky, lg08, gy) — those are refused for now; see the next message.",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: Some("an unknown selector name. The class disposes of it: a value outside the option's own vocabulary, \
                refused with the vocabulary listed."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--subst-model '{}' names a FIXED built-in matrix, which is not ported yet — deferred-by-name: the \
                reference builds it through the MODELLESS path (alphabet + named matrix, modelless indel defaults), \
                and the native `build_modelless_params` auto-picks the generator by alphabet kind with no by-name \
                selector — routing it through `-m` instead is MEASURED to give a different chain. Use `-m \
                <model.json|lg|wag|jtt|dayhoff|jc69>` to choose a fixed model. The STRUCTURE families are ported and \
                available: gtr, cat, cat-gtr, cmixture, mutsel, m0 (gy-omega, kaks), raser (covarion), fubar \
                (site-omega).",
            cls: C::Port,
            w6b: Some("W6.B RE-SIZED S → S+M (2026-12-07): --subst-model has TWO branches and only one was S. Branch (a), \
                the STRUCTURE FAMILIES, is PORTED and byte-identical cross-tier (gate native-cli-front-door-flags). \
                Branch (b), a FIXED matrix name, is this refusal: the reference routes it through \
                buildModellessParams(alphabetSpec, substModel), NOT through -m, and ✔ MEASURED, shadowing -m gives \
                native ≠ TS on wag, jc69 AND jtt. The remaining work is a by-name selector in model.rs \
                build_modelless_params (plus empirical-pi for k80/hky85/f81) — i.e. in the MODEL BUILDER, not in \
                this resolver."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED 2026-12-07 (fixture: 4-taxon protein, -m lg.json, -n 20, -s 42): `--subst-model \
                {wag,jc69,jtt}` runs on the reference and the obvious native implementation (shadow `-m` with the \
                name) produces a DIFFERENT chain on all three. Refused rather than routed through a path measured to \
                disagree. The eight structure families are ported and are byte-identical to their explicit flags."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--families with --sample-mixdom is the COUPLED path: the reference POOLS five MixDom \
                slots across families (mixdom.sub.frequencies, mixdom.sub.exchangeabilities, mixdom.indel, \
                mixdom.top.kappa, mixdom.top.nu). The native driver carries the whole coupled wiring for it \
                but is NOT yet byte-identical to the reference, and running it would give a DIFFERENT CHAIN \
                rather than a slower one. Use --mixdom (FIXED per-domain parameters, which families \
                legitimately share), drop --families, or use the TypeScript CLI — deferred-by-name.",
            cls: C::Port,
            w6b: Some("W6.B table row — the COUPLED `--families` path for the MixDom owner (F2.8 Seam-1)"),
            size: Some(PortSize::L),
            why: Some("⛔ MOSTLY BUILT, STILL REFUSED (2026-12-21) — the driver carries five                 GLOBAL_SLOTS_MIXDOM slots, all six training movers, a pooled E-step and the per-family psi                 carry, and it is NOT byte-identical, so lifting it would ship a DIFFERENT CHAIN. ✔ MEASURED,                 so the next attempt does not re-derive it: the slot list, the mover COUNT (6) and the mover                 SEQUENCE all match; the reference registers SIX SINGLE-ChainState operators and NO collection                 operator, so its proposals read family 0 ALONE (pooling over-accepts — 41/48 vs 40/48, 41 vs                 37, 42 vs 39 across three seeds, and both are DB-correct under the reverse-E-step firewall, so                 only a byte comparison separates them); by the THIRD sweep move logHR and dPrior agree to the                 BIT and only dData differs; both tiers start at approximately (-131.2, -131.8) and the SAME                 family improves, to -52.592 here against -51.587 there. The block seed formula is identical,                 the shared params reaching the block are bit-identical to the wire, and single-family                 --sample-mixdom is byte-identical on BOTH fixtures — so the engine agrees and the residual is                 in how the BLOCK is configured. ⬜ NEXT SUSPECT, named rather than guessed: the reference hands                 the block `resumeExtra = mergedExtra(overrideSlots, families[f].extra)`, so the shared slots                 travel as OVERRIDE slots rather than baked params, and `globalOverrideSlots` may include                 `indel.ordering` (psi) — which would change what SamplePaths seeds in the round-0 block.                 Check that membership first. ⚠ ORIGINAL NOTE: ✔ The                 reference reports five shared `mixdom.*` slots on a 2-family collection; the native printed `No                 shared sampling terms` and ran N independent families at exit 0. SIZE L rather than M because                 the shared state is FIVE slot families spanning both likelihood factors (MixDom owns the                 substitution AND the indel factor) and its pooled resample runs a MixDom-specific E-step                 (`holmes_rubin_mixdom_estep`) — a different object from the GTR pooled conditional, which is                 the same reason `--sample-cmixture` is refused beside it. ⚠ `multifamily-mixdom-sharing.test.ts`                 additionally names a DESIGN question this refusal does not settle: Rust's MixDom is ONE                 resident struct, so `split a term into a global half and a per-family latent half` has no                 counterpart shape. ★ CONTROL, measured the same day: `--sample-raser` and `--sample-cat` pool                 NOTHING on the reference, so the native's uncoupled handling of those is CORRECT and they are                 deliberately not refused."),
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
            message: "--auto (hands-free mode; its DEFAULT stop is the MULTI-CHAIN ASDSF topology criterion) is not ported \
                — the native binary is single-chain — deferred-by-name. The ported single-chain pieces are \
                --auto-burn-in (post-run burn-in cut) and --target-ess (single-chain ESS auto-stop).",
            cls: C::Port,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--chains sets the number of independent chains for the --auto ASDSF stop, which the native binary \
                does not support — deferred-by-name. Use --target-ess for the single-chain ESS stop.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--asdsf sets the threshold for the --auto multi-chain ASDSF stop, which the native binary does not \
                support — deferred-by-name. Use --target-ess for the single-chain ESS stop.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--auto`/`--chains`/`--asdsf` (multi-chain ASDSF)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--nn-log-trajectories (the per-move attachment-selection JSONL sink) is not ported — \
                deferred-by-name. It is a pure sink in TS, so a native run without it samples the identical chain; \
                use the TypeScript CLI to collect the trajectories.",
            cls: C::Port,
            w6b: Some("W6.B RE-SIZED S → M, engine-touching (2026-12-07). ⛔ The S sizing read it as 'a pure sink'. It is a \
                sink for data the native engine DOES NOT PRODUCE: each JSONL row is one regraft move's forward \
                attachment-selection trajectory (candidate edges, selection logits, chosen index) — \
                ts/nn-trajectory-logger.ts's TrajectoryRow, fed by MoveOutcome.reattachTrace from INSIDE the \
                reattach kernels. Porting it needs a new per-move observability channel out of engine/topology/, not \
                a writer."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED 2026-12-07. ⚠ Still true that it cannot move a trajectory (a native run without it \
                samples the identical chain), so it stays unschedulable-urgent — but it is not an S writer."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--manifest (write the run manifest JSON) is not ported for `mcmc` — deferred-by-name (the TS-exact \
                manifestDigest is a named deferral). Use the TypeScript CLI, or `evolmoves import` for a manifest \
                you can `launch`.",
            cls: C::Port,
            w6b: Some("W6.B RE-SIZED S → M (2026-12-07). ⛔ The S sizing said cli/manifest_builder.rs 'already emits a \
                310-key manifest … this wires the SAME builder to the mcmc path'. ✔ MEASURED: `mcmc --manifest` does \
                NOT call buildRunManifest at all — it is `writeManifest` (ts/cli/evolmoves.ts:356) over the RAW \
                coerced opts bag, emitting {manifestVersion, evolmovesVersion, gitSha, timestamp, command, options, \
                inputs, outputs}. `Cmd` is already Serialize (the resume fingerprint uses it) but its keys are clap \
                field names where the reference's are the camelCase option-spec keys, so the port needs the \
                options_spec_table.rs mapping; timestamp/gitSha additionally need the W1-5 --no-provenance \
                discipline or the file is non-deterministic."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS \
                CLI RUNS `--manifest <file>` ⇒ a real gap. ⚠ DISTINCT from the table's \"TS-exact manifestDigest\" \
                row: that is about the digest VALUE matching cross-tier, this is about `mcmc` being able to WRITE a \
                manifest at all. Porting the flag without the digest gives a manifest `launch` can replay natively \
                but whose digest a TS reader would reject."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--diagnostics-json is not ported yet — deferred-by-name: its `moves[]` profile carries per-move \
                WALL-CLOCK (totalMs, acceptsPerSec) and per-move TOPOLOGY-JUMP (topoChanges, sumRfJump, \
                rfJumpPerSec) fields that the native engine does not record, and the thinned-history trace cannot \
                reconstruct them after the run. Emitting only the fields that are available would write a file with \
                the same name and a different schema. The acceptance half is available now via --move-stats.",
            cls: C::Port,
            w6b: Some("W6.B RE-SIZED S → M, engine-touching (2026-12-07). ⛔ The S sizing rested on a FALSE premise — it \
                said trace_diag.rs already carries every estimator the reference reports. ✔ MEASURED \
                (ts/cli/evolmoves.ts:2030): the JSON contains NONE of them. It is {samples, iterations, \
                finalLogLikelihood, stopReason, moves[]}, and moves[] is a per-move PROFILE of eleven fields. Four \
                of five top-level fields and four of eleven per-move fields are available today; the rest need TWO \
                new MoveChainOut channels — (a) a per-move-type wall-clock accumulator — and the engine measures NO \
                wall clock at all today, MoveChainOut.wall_clock_ms being a vector of ZEROS reproducing the \
                reference's own .map(()=>0), so there is nothing to subdivide (NOT firewall-barred either: the \
                firewall bans a clock that INFLUENCES the chain, and a readout accumulator influences nothing), and \
                (b) the Robinson-Foulds jump per ACCEPTED topology move, which cannot be recovered post hoc because \
                only THINNED histories are kept. sumEsjd IS derivable from log_likelihoods + log_priors + \
                per_iter_move_type, except at iteration 0."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED 2026-12-07: the reference JSON is a per-move PROFILE, not a convergence-diagnostics \
                block, so emitting the deterministic subset would put a different schema behind the same flag name — \
                a consumer reading `esjdPerSec` would get `undefined` with no error anywhere. ⚠ Also measured, and \
                load-bearing for whoever ports it: the write sits INSIDE the acceptance-report block, so \
                `--diagnostics-json -q` writes NO FILE AT ALL on the reference."),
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
            file: "commands/mcmc.rs",
            message: "--shared-topology-moves / --shared-topology-beta / --shared-topology-mtm configure the \
                SHARED-TOPOLOGY half of --shared-tree (reference increment 6c): one NNI applied to the \
                shared tree, EVERY family realigned, accepted over the pooled Sum_f. That half is not \
                ported — deferred-by-name. The shared-tree sampler ITSELF is supported (--shared-tree \
                with --families): it samples each family's alignment, the per-family rate multipliers \
                and the shared branch lengths, with the shared TOPOLOGY held fixed — which is exactly \
                what the reference does at the default --shared-topology-moves 0.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--shared-tree` increment 6c (the SHARED-TOPOLOGY half only)"),
            size: Some(PortSize::M),
            why: Some("★ RE-SCOPED 2026-12-20, L → M: `--shared-tree` ITSELF shipped, so what remains is the 6c \
                half alone — `proposeSharedTopologyStep` / `proposeSharedTopologyMTM` / `drawSharedAttachment` / \
                `pooledCarriedEdgeScores`. ⚠ The reference DEFAULTS `--shared-topology-moves` to 0, so the shipped \
                sampler is what a plain `--shared-tree` run does on BOTH tiers; this is an opt-in extension, not \
                the feature. ⛔ The refusal names which HALF is missing and says the other half works, because a \
                message that reads \"--shared-tree is not ported\" would now send a reader away from a capability \
                that shipped."),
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
                from the opposite direction. The FIRST two constraints are now GONE — `--sample-tkfdp` × `--replica` \
                ships (2026-12-21) — so what remains really is the T_coup decomposition: `tkfdp_sub_logl` already \
                accumulates `f_sub` and `f_coup` SEPARATELY and returns their sum, so exposing the pair is small; \
                the work is threading a THIRD temperature axis through the rung config and the swap term."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--leaf-annotations (per-leaf annotation sidecars, `feature=file`) is not ported — deferred-by-name. \
                The native structured tree priors + trait CTMC take their own sidecars (--masco-deme-data / \
                --bdmm-deme-data / --seir-phydyn-deme-data / --trait-data / --dates).",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — a feature=file sidecar reader plus the routing that \
                hands a parsed annotation to its consuming term; the native already reads --dates and \
                --masco-deme-data, so the parse is shared and the work is the generic FEATURE dispatch. MEASURED \
                gap."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS \
                CLI RUNS `--leaf-annotations phylogeography.deme=<tsv>` ⇒ a real gap. ⚠ It is the GENERIC sidecar \
                channel; the native has only the per-prior ones (`--masco-deme-data`, `--bdmm-deme-data`, \
                `--trait-data`), so the port is one channel that subsumes three — and F1.6 declares the feature \
                registry it keys on, which Rust does not have."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--tabulate-time-grid (the tabulated-transition time grid) is not ported — deferred-by-name.",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the cMin:ratio:K tabulated-transition grid — a distinct \
                interpolated RateMatrix variant with its own log-expm path. MEASURED gap (with the correct \
                1e-4:1.414:30 syntax; a malformed value is refused by BOTH tiers)."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS \
                CLI RUNS `--tabulate-time-grid 1e-4:1.414:30` ⇒ a real gap. (⚠ the first measurement passed `8` and \
                got a FORMAT refusal from TS — the flag takes `cMin:ratio:K`; a value-shaped refusal is not evidence \
                of a missing capability, and reading it as one would have mis-classified this row.)"),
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
            message: "--summed-out-msa --align-aux uniform is not ported to the native engine (deferred-by-name); use the \
                default --align-aux tkf92",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the uniform auxiliary alignment proposal for the \
                summed-out target — a second align_aux policy alongside the current one. MEASURED gap."),
            size: Some(PortSize::M),
            why: Some("`--summed-out-msa --align-aux uniform`: the native engine implements only the `tkf92` auxiliary. One \
                of the five `summed-out ×` narrowings the prose list names as a family."),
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
            message: "--reattach-attach nn is not ported (use likelihood or uniform)",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the symmetric nearest-neighbour attachment policy. The \
                KERNEL EXISTS natively — propose_nni_point / enumerate_nni_moves implement exactly this for the NNI \
                movers — so the work is exposing it as a reattach_attach policy, not writing a new proposal. \
                MEASURED gap."),
            size: Some(PortSize::M),
            why: Some("✔ MEASURED against the reference 2026-11-26 (fixture ts/__tests__/__data__/test.stk, -n 3): the TS \
                CLI RUNS `--reattach-attach nn` (exit 0, output written) ⇒ a real capability gap. ⚠ The ENGINE has \
                the nn policy (it is what `nni`/`nniAlign` use internally, `propose_nni_point`); what is missing is \
                the WIRE from this flag to a reattachMtm whose attachment policy is nn. Sized M not S because the nn \
                attach has a count-invariant `logAttach = 0` the MTM weight path must honour."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--reattach-attach must be likelihood|uniform, got {other}",
            cls: C::ArgumentValidation,
            w6b: None,
            size: None,
            why: None,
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
            message: "tree-less --electric-monk input is DEFERRED-BY-NAME in the native port (supply a `#=GF NH` tree)",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — MEASURED gap: a tree-less protein FASTA under \
                --electric-monk exits 0 on the reference and 1 natively. The native already has a tree-less warm \
                start (init / BioNJ), so the work is running it under the gaps-as-missing ingest, whose column \
                connectivity differs."),
            size: Some(PortSize::M),
            why: Some("`treeless-electric-monk`: the native requires a `#=GF NH` tree for the gaps-as-missing ingest, where \
                TS builds one. ⚠ Related to W6.A-20 (native `mcmc` cannot read an aligned FASTA at all) — the same \
                tree-less ingest path — so sequence them together or the port is done twice."),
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
            message: "--final-target with --gtr / --gamma / --invariable is deferred-by-name in the native binary (the \
                resident substitution generator + rate mixture are shared by the proposal and target). Run \
                --final-target against a fixed base -m model.",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the resident substitution generator and the rate \
                mixture are shared between the base and final targets; separating them extends the B3 \
                SubSpace/TargetSpace seam to carry a SECOND generator. MEASURED gap."),
            size: Some(PortSize::M),
            why: Some("`--final-target × {--gtr, --gamma, --invariable}` — the `final-target × folded mixture` item. The \
                resident generator and the rate mixture are shared by the proposal and the target, so a second \
                target needs the proposal/target split W6 has elsewhere."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--final-target alphabet '{}' must match -m alphabet '{}'.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--rate4site with a per-column / compound / domain mixture substitution owner (--sample-site-omega / \
                --sample-raser[-persite] / --sample-cat / --sample-cmixture / --sample-tkfdp / --mixdom / \
                --sample-mixdom / --partition / branch-(site)-ω) is deferred-by-name (TS reads a blocky-params \
                representative Q + a column-keyed latent off the sampled extra, which the native trace does not \
                record). Use --rate4site on a plain or rate-mixture model (optionally --gamma / --invariable / --gtr \
                / --sample-gy-omega / --sample-mutsel).",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the Rate4Site readout under a \
                per-column/compound/domain mixture owner. The readout is chain-INERT (a trace-averaged report), so \
                this is a reporting-path composition, not a sampler change. MEASURED gap at --rate4site \
                --sample-cat."),
            size: Some(PortSize::M),
            why: Some("`rate4site × column owner`. ★ The refusal is STRICTLY STRONGER than necessary and the register \
                should say so: the Rate4Site readout is chain-INERT, so refusing the whole RUN is broader than \
                refusing the readout. The port is to compute the readout under the owner, or to narrow the refusal \
                to the report."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--samples with sampled parameters or a dated time-tree is deferred-by-name (v2: the per-draw `#=GF \
                param.<slot>` trace is not recorded natively); v1 supports FIXED-parameter Mode-1 runs.{} For \
                --mixdom specifically the parameters ARE fixed; what blocks it is a CONSTANT 1.7053025658242404e-13 \
                offset in the reported `#=GF logL` (an unmatched summation order in the MixDom ordered-forward \
                READOUT — the chain itself is byte-identical), which would make the samples file differ from TS. \
                Tracked as a named canary.",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — the per-draw #=GF param.* records. The native already \
                emits the unsimulable marker and the scalar-param trace channels exist, so this is a WRITER over \
                values already traced. MEASURED gap at --samples --sample-indel."),
            size: Some(PortSize::M),
            why: Some("`samples-v2-per-draw-params`: `--samples` with sampled parameters or a dated tree needs the per-draw \
                `#=GF param.<slot>` trace. ⚠ Load-bearing beyond the sink: `posterior-predictive` REFUSES a trace \
                carrying `#=GF param.unsimulable`, so a natively-produced samples file that omits the per-draw block \
                loses a guard rather than just a column."),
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
                needs `repair_bookkeeping`/`annealed_repair`, ✔ MEASURED absent."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "a codon model (-m <codon.json>) requires a codon substitution factor (--sample-gy-omega, \
                --sample-mutsel, --sample-site-omega, --sample-mutsel-sites, --branch-omega, --branch-site-omega, \
                --partition, --sample-cat or --sample-cmixture); the standalone fixed-codon-Q native path is not yet \
                ported",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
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
            message: "--tkfdp-realign (S-1 pinned-pair realign co-sampling) is not ported to the native binary \
                (deferred-by-name); --sample-tkfdp is cap-2 FIXED-alignment",
            cls: C::Port,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — the S-1 pinned-pair realign co-sampling kernel — a \
                distinct realign path, not a flag. MEASURED gap (needs a profile-mixture model to reach)."),
            size: Some(PortSize::L),
            why: Some("`--tkfdp-realign` (S-1 pinned-pair realign co-sampling) — the TKF-DP co-sampling family. ⚠ The \
                table's `--weight-cat-topology` row says \"+ TKF-DP co-sampling\", so :1255 is ARGUABLY covered \
                there; :1252 and :1258 are not, and the three are one engine capability, so they should be sized as \
                one item rather than three."),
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
            size: Some(PortSize::M),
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
        Row {
            file: "commands/mcmc.rs",
            message: "read -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "parse -m {model}: {e}",
            cls: C::ErrorPropagation,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "-m {model}: --sample-tkfdp needs a profile-mixture model with a 'mixture' array",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "commands/mcmc.rs",
            message: "-m {model} per-class dense: {e}",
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
            why: None,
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
            message: "--summed-out-msa × {flag} is refused by name: {why}. Deferred-by-name. {SUB_CLAIMANT_FIX}",
            cls: C::Port,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — the summed-out ancestral overlay composed with a rate \
                mixture / indel sampler / per-column owner. W6.A-2 fixed the --gtr case and BOTH defects it found \
                were in the SCORING, so each remaining composition is a scoring question rather than plumbing. \
                MEASURED gap at --summed-out-msa --gamma 4."),
            size: Some(PortSize::L),
            why: Some("`--summed-out-msa × <flag>`, the generic claimant refusal — part of the \
                `owner-fixed-alignment-narrowings` XL family. ⛔ The XL bucket NAMES that family but the sized table \
                has NO ROW for it, which is why this register exists.  ★ **W6.A-2 (shipped 2026-11-27) removed \
                `--gtr` from this list and is the TEMPLATE for the rest**: the two defects it fixed were the §A7 \
                term-op POOL POSITION and `summed_out_ell` evaluating the P_seq half at the LIVE rather than the \
                BASE equilibrium, plus the GTR arms differencing `engine_likelihood` against a `summed_out_ell` \
                `cur_ll`. ⚠ The `--weight-slice-branch` sibling (`move_classes.rs:160-175`) is the SAME wrong-factor \
                shape — `slice_branch_move` scores the folded peel while the target is `summed_out_ell` — so it is a \
                scoring fix of the same kind, not a new investigation."),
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
            message: "--forward-memory-budget <finite>: the native engine's realign path is full-matrix only (the \
                linear-strip traceback's RNG order is not reproduced) — deferred-by-name. Omit the flag (Infinity) \
                for byte-identical behavior.",
            cls: C::Port,
            w6b: Some("W6.B table row — finite `--forward-memory-budget`"),
            size: Some(PortSize::M),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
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
            message: "--adapt-weights does not yet cover {} — the native adapt table tracks only {{treeScale, branchSlide, \
                alignBranch, alignNode, alignSubtree, pruneGraft, reattachMtm, nni, nniAlign}}, while the reference \
                renormalises within each move class over its FULL nineteen-move membership, so an untracked move \
                with a nonzero weight makes the per-class denominators diverge from the reference at the first adapt \
                interval. Drop --adapt-weights or zero that move's weight; deferred-by-name. ,",
            cls: C::Port,
            w6b: Some("W6.B SIZED M (2026-12-06 measurement pass) — extend engine/adapt.rs adapt_move_class + parse_adapt's \
                selection order to carry the 9 untracked codes (spra, sliceBranch, slideNode, slideNodeAlign, \
                batchReattach, timeValidSlide, timeValidSlideMtm, tkfdpTopology x2). MEASURED gaps at \
                --adapt-weights --weight-slide-node 1 and --weight-spra 1; at DEFAULT weights both tiers agree, \
                which is why no gate saw it."),
            size: Some(PortSize::M),
            why: Some("`adapt-weights with an untracked move`: TS renormalises within each class over NINETEEN moves, the \
                native adapt table tracks NINE, so the per-class denominators diverge at the first adapt interval \
                (measured first differing row 101-127 across four moves). A DECLARED NARROWING today; under D-C it \
                is a PORT."),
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
            message: "--electric-monk gaps-as-missing wildcards composed with {flag} is deferred-by-name: that owner's \
                substitution peel runs over an m·A compound / profile-mixture alphabet, and the extended observation \
                table is built over the BASE alphabet (it is widened only for a FOLDED rate mixture), so the \
                Felsenstein leaf fill would index outside it. --electric-monk composes with a single-class model, \
                --gtr, the folded rate mixture (--gamma / --invariable), --sample-cat and --partition.",
            cls: C::Port,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — MEASURED gap at --electric-monk --sample-tkfdp. ⚠ The \
                guard is DECLARED over-broad at the site: --sample-raser / --sample-raser-persite are byte-identical \
                native == TS on GAPLESS input and fail only when the fixed alignment really contains a gap, so part \
                of this row is a NARROWING of the guard rather than a port."),
            size: Some(PortSize::L),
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
            cls: C::Port,
            w6b: Some("W6.B UNSIZED (2026-12-06) — the refusal could not be made to FIRE; see UNSIZED_PORT_ROWS. An IUPAC \
                code with --sample-cat runs on BOTH tiers, and `*` placeholder rows with --sample-tkfdp also run on \
                both. The NEXT ACTION is to find the owner that trips it, not to estimate a size."),
            size: Some(PortSize::Unsized),
            why: Some("`extended-obs × m·A`: an IUPAC degenerate code or `*` placeholder composed with a compound-alphabet \
                owner. ⚠ Entangled with W6.A-19 (`uses_extended` read by one of five consumers) — that is the \
                FAITHFULNESS half, this is the CAPABILITY half; fixing one does not close the other."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--trait-ctmc composed with {flag} is deferred-by-name: that owner's likelihood target is not the \
                additive logSub+logIndel+logTrait sum, so the trait factor cannot be folded into it (it would be \
                silently dropped from the carried likelihood and then overwritten by the trait parameter moves). Run \
                --trait-ctmc without a both-factor owner.",
            cls: C::Port,
            w6b: Some("W6.B SIZED L (2026-12-06 measurement pass) — MEASURED: --trait-ctmc composes fine with --sample-cat \
                on both tiers, so the guard is narrower than its message. Its live trigger is the {mixdom, \
                mixdom-sampled, summed-out} set, whose carried targets have NO additive trait term — a measured \
                CONSTANT offset of 14.9491 nat (mixdom) and ~100 nat (summed-out). The reference RUNS these, so it \
                is funded work: folding trait_log_likelihood into both owner targets at the reference's exact float \
                sites."),
            size: Some(PortSize::L),
            why: Some("`owner × trait-ctmc`: the owner's carried target is not the additive logSub+logIndel+logTrait sum, \
                so the trait factor cannot be folded in. ★ Measured as a CONSTANT offset (14.9491 nat for mixdom, \
                ~100 nat for summed-out) with exit 0 — i.e. the refusal replaced a SILENT WRONG ANSWER, which is why \
                it must not simply be lifted."),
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
            message: "--checkpoint/--resume: supports base TKF92 + --sample-indel + --gamma/--invariable + --gtr + \
                --sample-gy-omega + --sample-cat + --sample-raser + --sample-mutsel + the per-column mixtures \
                (--sample-site-omega / --branch-omega / --branch-site-omega / --sample-mutsel-sites) + \
                --mixdom/--sample-mixdom + --time-tree (dated, SIMPLE tree priors) only (no --partition / C-mixture \
                / MixFrag / trait / electric-monk / --bdmm / --masco / --seir-phydyn); those resumes are I3b, \
                deferred-by-name{} (refused here: {f} — its latent state is not captured in the checkpoint snapshot, \
                so a resume would silently restart it from the initial value)",
            cls: C::Port,
            w6b: Some("W6.B table row — native resume model coverage (the 9 missing models)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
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
            message: "--replica does not support --target-ess: the ESS stop has to interrupt a run \
                mid-flight, but the replica driver advances in --swap-interval blocks, so stopping inside \
                one leaves the rungs un-swapped — deferred-by-name. --trace IS supported.",
            cls: C::Port,
            w6b: Some("W6.B table row — `--replica` × readouts"),
            size: Some(PortSize::M),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--replica does not support {} (these are NATIVE-ONLY readouts with no reference \
                behaviour under --replica, and --trajectory-hash additionally cannot be concatenated \
                across swap blocks — a per-move running digest over N blocks is not the digest of one \
                N-iteration chain; deferred-by-name). --trace and --samples ARE supported. /",
            cls: C::Port,
            w6b: Some("W6.B table row — `--replica` × readouts"),
            size: Some(PortSize::M),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
        },
        Row {
            file: "commands/mcmc.rs",
            message: "--replica (C2b) supports base TKF92 + the FOLDED sampled-param rungs (--sample-indel / --gtr / \
                --sample-gy-omega / --sample-raser / --sample-mutsel) + the folded rate mixture (--gamma / \
                --invariable) only; --time-tree (Mode-2), the per-column owner models (--sample-cat / \
                --sample-cmixture / --sample-site-omega / --branch-omega / --branch-site-omega / \
                --sample-mutsel-sites / --mixdom / --sample-mixdom / --partition), electric-monk, MixFrag and \
                trait-ctmc replica rungs are deferred-by-name{} (refused here: {f} — its latent state is not carried \
                across an inter-swap block boundary, so it would silently reset at every swap interval)",
            cls: C::Port,
            w6b: Some("W6.B table row — native `--replica` model coverage (the 6 missing models)"),
            size: Some(PortSize::L),
            why: Some("COVERED: the refusal is one of the sites W6.B's sized table already names, so its disposition is \
                that row. Listed here so the register is COMPLETE over the binary rather than over the subset \
                someone remembered."),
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
            message: "write {trace_path}: {e}",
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
            message: "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array), which requires a \
                profile-mixture substitution factor (--sample-cmixture or --sample-tkfdp); the plain \
                fixed-profile-mixture native path is not ported — the align/topology proposal emission needs \
                per-class (Q_c, pi_c), which MixtureCfg cannot carry (see the --sample-cmixture known divergence). \
                Deferred-by-name.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
        },
        Row {
            file: "model.rs",
            message: "{what} '{model}' is a C-mixture profile-mixture model (a 'mixture' array), which requires a \
                profile-mixture substitution factor; `{subcommand}` consumes a SINGLE dense (Q, pi, lambda, mu, r) \
                and the native port has no block-diagonal path there — the per-class (Q_c, pi_c) generator seam is \
                not ported (the same gap as the --sample-cmixture known divergence). Pass a dense single-class model \
                .json instead. Deferred-by-name.",
            cls: C::Precondition,
            w6b: None,
            size: None,
            why: None,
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
            message: "Error: codon/multi-char-alphabet calibrate-weights is DEFERRED-BY-NAME in the native port",
            cls: C::Port,
            w6b: Some("ABSENT from W6.B's sized table — and absent from the REFERENCE REGISTER's population too, which is \
                the point: both codon warm-start refusals use the `eprintln!; exit(1)` idiom, so neither was visible \
                to an instrument that scanned `die()` alone. A declared capability narrowing invisible to D-C's only \
                instrument is the one failure mode D-C cannot tolerate."),
            size: Some(PortSize::S),
            why: Some("MEASURED 2026-12-19: the REFERENCE RUNS it. `calibrate-weights -m ecm-rest.json --input codon-x4.stk \
                --iterations 60 --grid 1` exits 0 on the reference (`C_topology=1.00 topoESS=9.4`) and exits 1 \
                natively. ⚠ It is the SAME guard as `init`'s — the identical `alphabet.iter().any(|t| \
                t.chars().count() != 1)` predicate, sited immediately after the model load and before the warm start \
                — and this subcommand builds its fixtures through the same BioNJ warm start, so it FOLLOWS `init` \
                rather than being independent work. Sized S on that condition; standalone it is the same M."),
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
            message: "Error: codon/multi-char-alphabet init is DEFERRED-BY-NAME in the native port",
            cls: C::Port,
            w6b: Some("ABSENT from W6.B's sized table — and absent from the REFERENCE REGISTER's population too, which is \
                the point: both codon warm-start refusals use the `eprintln!; exit(1)` idiom, so neither was visible \
                to an instrument that scanned `die()` alone. A declared capability narrowing invisible to D-C's only \
                instrument is the one failure mode D-C cannot tolerate."),
            size: Some(PortSize::M),
            why: Some("MEASURED 2026-12-19, not inferred from the refusal's own wording: the REFERENCE RUNS it. `npx tsx \
                ts/cli/evolmoves.ts init -i <codon.fa> -m ecm-rest.json` exits 0, reports “Multi-character-token \
                (codon) alphabet detected (61 tokens); warm-starting on codon-tokenized input” and writes a tree + \
                MSA; the native exits 1 on this message. ⇒ a real capability gap, and one the reference register \
                could not see at all — it scanned only `die()`, and this refusal uses the `eprintln!; exit(1)` \
                idiom. ★ The blocker is the warm-start INGEST, not the DP: `encode_with_gaps_tolerant` \
                (`fsa/pipeline.rs`) walks CHARACTERS, while the aligners index `a = pi.len()`, which is already 61 \
                and alphabet-agnostic. The generic fixed-width tokenizer the reference uses is ALREADY PORTED \
                (`sequence::alphabet_token_width` / `tokenize_fixed_width`, task #36) and \
                `model::load_codon_model_file` already builds the full ECM Q, so the work is threading a token width \
                through the decode and the FSA/BioNJ stages rather than building new machinery."),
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

    #[test]
    fn the_class_set_is_exactly_the_nine_and_none_is_a_permanent_narrowing() {
        // ⛔ A `permanent-narrowing` class is ABSENT BY DIRECTIVE (D-C), and in Rust the enum is the
        //    enforcement: this test guards the SECOND half — that nobody encodes one as prose.
        assert_eq!(RefusalClass::ALL.len(), 9);
        let names: BTreeSet<&str> = RefusalClass::ALL.iter().map(|c| c.name()).collect();
        assert_eq!(names.len(), 9, "two classes render to the same name");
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
        //    NARROWINGS (codon `init`, codon `calibrate-weights`) sitting invisibly in the other
        //    27.4 %.  A regression to one idiom must fail here, not pass quietly with a smaller
        //    population.
        let sites = extract_refusals();
        let die = sites.iter().filter(|r| r.idiom == Idiom::Die).count();
        let ee = sites.iter().filter(|r| r.idiom == Idiom::EprintlnExit).count();
        assert!(die >= 200, "the die() population collapsed to {die}");
        assert!(ee >= 80, "the eprintln!/exit(1) population collapsed to {ee} — the 27.4 % the reference could not see");

        // The two measured capability narrowings must be IN the population and classed PORT.
        for needle in ["codon/multi-char-alphabet init", "codon/multi-char-alphabet calibrate-weights"] {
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
                sites.iter().any(|s| s.message.contains(needle) && s.idiom == Idiom::EprintlnExit),
                "'{needle}' is no longer reached through the eprintln!/exit(1) idiom; re-check the extractor"
            );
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
        let me = std::fs::read_to_string(native_bin_dir().join("refusals.rs")).expect("read refusals.rs");
        assert!(
            refusals_in("refusals.rs", &me).is_empty(),
            "the register scraped ITSELF — the production-only cut has moved above the first #[cfg(test)]"
        );
        assert!(me.contains("codon/multi-char-alphabet init"), "the self-reference check is vacuous");
    }
}
