//! #45 -- refuse CLI path collisions BEFORE any sink is opened.
//!
//! Ported from `ts/cli/path-collisions.ts` (2026-12-28).  The native `mcmc` command opened every
//! output sink without comparing paths, so `--trace` could name the `-i` input: the run exited 0
//! having **overwritten the only copy of the input alignment with TSV**.  Two outputs naming one
//! file was equally silent -- the run exited 0 having produced only one of the two requested
//! artifacts.  Both are the "silent wrong answer, exit 0" class.
//!
//! Two collision classes are rejected (each would silently lose data):
//!   - an OUTPUT that is the same file as an INPUT (the input is overwritten);
//!   - two OUTPUTS that are the same file (one requested artifact overwrites the other).
//!
//! Paths are compared after normalisation: resolve against the cwd, then canonicalise where the
//! file (or failing that, its directory) exists, so `./a.stk`, `a.stk`, `dir/../a.stk` and a symlink
//! to it all compare equal.  Two INPUTS may share a file (reading twice is harmless), and specific
//! `(input, output)` label pairs may be explicitly allowed -- `--checkpoint` and `--resume` naming
//! one file is the intended "continue and keep checkpointing" idiom.

use std::path::{Path, PathBuf};

/// One CLI file argument: a user-facing label (e.g. `--trace`) and the path as given.
#[derive(Clone, Debug)]
pub struct PathArg {
    pub label: String,
    pub path: String,
}

impl PathArg {
    pub fn new(label: impl Into<String>, path: impl Into<String>) -> Self {
        Self { label: label.into(), path: path.into() }
    }
}

/// Normalise a path for identity comparison (see module doc).
///
/// Mirrors the TS `normalizePathForCompare`: `path.resolve` then `fs.realpathSync`, falling back to
/// canonicalising the DIRECTORY part for a file that does not exist yet (every output is in that
/// state at the time of the check -- which is the point: the check runs before any sink is opened).
pub fn normalize_path_for_compare(p: &str, cwd: &Path) -> PathBuf {
    let abs = if Path::new(p).is_absolute() { PathBuf::from(p) } else { cwd.join(p) };
    if let Ok(real) = std::fs::canonicalize(&abs) {
        return real;
    }
    match (abs.parent(), abs.file_name()) {
        (Some(dir), Some(base)) => match std::fs::canonicalize(dir) {
            Ok(rd) => rd.join(base),
            // Neither the file nor its directory exists: compare the lexically-resolved path. `..`
            // is folded here because `canonicalize` cannot do it for us on a missing directory.
            Err(_) => lexical_resolve(&abs),
        },
        _ => lexical_resolve(&abs),
    }
}

/// Fold `.` and `..` lexically (no filesystem access), for a path whose directory does not exist.
fn lexical_resolve(p: &Path) -> PathBuf {
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str().to_os_string()),
        }
    }
    out.iter().fold(PathBuf::new(), |acc, c| acc.join(c))
}

/// Return a user-facing error message describing the first collision, or `None` when every output is
/// distinct from every input and from every other output.  `allowed` lists `(input_label,
/// output_label)` pairs that may legitimately name the same file.
pub fn find_path_collision(
    inputs: &[PathArg],
    outputs: &[PathArg],
    allowed: &[(&str, &str)],
    cwd: &Path,
) -> Option<String> {
    let key = |a: &PathArg| normalize_path_for_compare(&a.path, cwd);
    let ins: Vec<(&PathArg, PathBuf)> =
        inputs.iter().filter(|a| !a.path.is_empty()).map(|a| (a, key(a))).collect();
    let outs: Vec<(&PathArg, PathBuf)> =
        outputs.iter().filter(|a| !a.path.is_empty()).map(|a| (a, key(a))).collect();
    let is_allowed =
        |i: &str, o: &str| allowed.iter().any(|(a, b)| *a == i && *b == o);
    for (o, ok) in &outs {
        for (i, ik) in &ins {
            if ok == ik && !is_allowed(&i.label, &o.label) {
                return Some(format!(
                    "{} ({}) is the same file as the input {} ({}); refusing to overwrite an input. Choose a different output path.",
                    o.label, o.path, i.label, i.path
                ));
            }
        }
    }
    for a in 0..outs.len() {
        for b in (a + 1)..outs.len() {
            if outs[a].1 == outs[b].1 {
                return Some(format!(
                    "{} and {} both write to {}; each output needs its own file (one would overwrite the other).",
                    outs[a].0.label, outs[b].0.label, outs[a].0.path
                ));
            }
        }
    }
    None
}

/// #45 -- `--checkpoint` and `--resume` naming the same file is intentional (resume, keep
/// checkpointing).  Mirrors the TS `MCMC_ALLOWED_SAME_PATH`.
pub const MCMC_ALLOWED_SAME_PATH: &[(&str, &str)] = &[("--resume", "--checkpoint")];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn pa(label: &str, p: &str) -> PathArg {
        PathArg::new(label, p)
    }

    /// ★★ THE DEFECT THIS MODULE EXISTS TO STOP: an output naming an input. The native used
    /// to exit 0 having overwritten the only copy of the input alignment with TSV.
    #[test]
    fn an_output_naming_an_input_is_refused_and_the_message_names_both_flags() {
        let cwd = PathBuf::from("/tmp");
        let msg = find_path_collision(
            &[pa("-i/--input", "aln.stk")],
            &[pa("--trace", "aln.stk")],
            MCMC_ALLOWED_SAME_PATH,
            &cwd,
        )
        .expect("a --trace naming the input MUST collide");
        assert!(msg.contains("--trace"), "{msg}");
        assert!(msg.contains("same file as the input -i/--input"), "{msg}");
        assert!(msg.contains("refusing to overwrite an input"), "{msg}");
    }

    /// Normalisation is what makes the check hard to evade: `./a`, `a`, and `sub/../a` are one file.
    #[test]
    fn a_collision_is_found_through_a_different_spelling_of_the_same_path() {
        let cwd = PathBuf::from("/tmp");
        for spelling in ["./aln.stk", "sub/../aln.stk", "././aln.stk"] {
            assert!(
                find_path_collision(
                    &[pa("-i/--input", "aln.stk")],
                    &[pa("-o/--output", spelling)],
                    MCMC_ALLOWED_SAME_PATH,
                    &cwd,
                )
                .is_some(),
                "spelling {spelling} must still collide with 'aln.stk'"
            );
        }
    }

    /// Two OUTPUTS naming one file: the run would exit 0 having produced one of two artifacts.
    #[test]
    fn two_outputs_naming_one_file_are_refused() {
        let cwd = PathBuf::from("/tmp");
        let msg = find_path_collision(
            &[],
            &[pa("--trace", "both.out"), pa("--samples", "both.out")],
            MCMC_ALLOWED_SAME_PATH,
            &cwd,
        )
        .expect("two outputs on one path MUST collide");
        assert!(msg.contains("--trace and --samples both write to"), "{msg}");
    }

    /// ⛔ THE ALLOW-LIST IS LOAD-BEARING, and it is DIRECTIONAL. `--resume`+`--checkpoint` on one
    /// file is the intended "continue and keep checkpointing" idiom; refusing it would break a
    /// documented workflow. The reverse pair is NOT allowed, matching the TS tuple order.
    #[test]
    fn resume_and_checkpoint_may_name_one_file_but_the_allowance_is_directional() {
        let cwd = PathBuf::from("/tmp");
        assert!(
            find_path_collision(
                &[pa("--resume", "run.ckpt")],
                &[pa("--checkpoint", "run.ckpt")],
                MCMC_ALLOWED_SAME_PATH,
                &cwd,
            )
            .is_none(),
            "resume+checkpoint on one file is the intended idiom"
        );
        // A DIFFERENT input flag on the checkpoint path is still a collision.
        assert!(
            find_path_collision(
                &[pa("-i/--input", "run.ckpt")],
                &[pa("--checkpoint", "run.ckpt")],
                MCMC_ALLOWED_SAME_PATH,
                &cwd,
            )
            .is_some(),
            "only the (--resume, --checkpoint) pair is allowed to share a path"
        );
    }

    /// Two INPUTS sharing a file is harmless (reading twice costs nothing) and must NOT be refused.
    #[test]
    fn two_inputs_sharing_a_file_is_allowed() {
        let cwd = PathBuf::from("/tmp");
        assert!(
            find_path_collision(
                &[pa("-i/--input", "a.stk"), pa("--families", "a.stk")],
                &[pa("-o/--output", "out.stk")],
                MCMC_ALLOWED_SAME_PATH,
                &cwd,
            )
            .is_none(),
            "reading one file twice is not a data-loss collision"
        );
    }

    /// An empty path is "flag not given" and must not alias another empty one.
    #[test]
    fn empty_paths_are_ignored_rather_than_colliding_with_each_other() {
        let cwd = PathBuf::from("/tmp");
        assert!(find_path_collision(
            &[pa("-m/--model", "")],
            &[pa("--trace", ""), pa("--samples", "")],
            MCMC_ALLOWED_SAME_PATH,
            &cwd,
        )
        .is_none());
    }

    /// `..` must fold even when neither the file nor its directory exists -- every output is in
    /// exactly that state at check time, which is the whole point of checking before opening.
    #[test]
    fn a_missing_paths_parent_dir_still_folds_dot_dot_lexically() {
        let cwd = PathBuf::from("/tmp/definitely/not/here");
        let a = normalize_path_for_compare("x/../out.stk", &cwd);
        let b = normalize_path_for_compare("out.stk", &cwd);
        assert_eq!(a, b, "'x/../out.stk' and 'out.stk' are the same file");
    }
}
