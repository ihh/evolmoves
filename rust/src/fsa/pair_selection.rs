//! Pair selection strategies for the FSA aligner.
//!
//! Mirrors `ts/fsa/pair_selection.ts`:
//!   - `select_pairs_full(N)`        : all O(N²) pairs.
//!   - `select_pairs_erdos_renyi(...)`: each pair w.p. p = c·ln(N)/N, with a
//!     connectivity patch (every isolated node gets a random edge).
//!   - `select_pairs(...)`           : auto-dispatcher.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;

pub type Pair = (u32, u32);

/// Trait for a parity-friendly RNG.  Implementations should match the
/// TS-side LCG when crossing the parity boundary; otherwise any closure
/// returning [0, 1) reals works.
pub trait FsaRng {
    fn next_f64(&mut self) -> Real;
}

/// `(closure)` adapter so callers can pass a `|| -> f64`.
pub struct ClosureRng<F: FnMut() -> Real>(pub F);
impl<F: FnMut() -> Real> FsaRng for ClosureRng<F> {
    fn next_f64(&mut self) -> Real { (self.0)() }
}

pub fn select_pairs_full(n_seqs: u32) -> Vec<Pair> {
    let mut pairs = Vec::with_capacity((n_seqs as usize) * (n_seqs as usize - 1) / 2);
    for i in 0..n_seqs {
        for j in (i + 1)..n_seqs {
            pairs.push((i, j));
        }
    }
    pairs
}

pub fn select_pairs_erdos_renyi<R: FsaRng>(
    n_seqs: u32, rng: &mut R, c: Real,
) -> Vec<Pair> {
    if n_seqs <= 3 { return select_pairs_full(n_seqs); }
    let n = n_seqs as Real;
    let p = (c * n.dln() / n).min(1.0);
    let mut pairs: Vec<Pair> = Vec::new();
    let mut pair_set: std::collections::HashSet<Pair> = std::collections::HashSet::new();
    for i in 0..n_seqs {
        for j in (i + 1)..n_seqs {
            if rng.next_f64() < p {
                pairs.push((i, j));
                pair_set.insert((i, j));
            }
        }
    }
    // Connectivity patch: any sequence with degree 0 gets one random edge.
    let mut degree = vec![0u32; n_seqs as usize];
    for &(i, j) in &pairs {
        degree[i as usize] += 1;
        degree[j as usize] += 1;
    }
    for i in 0..n_seqs {
        if degree[i as usize] == 0 {
            loop {
                let jr = (rng.next_f64() * n).floor() as u32;
                if jr == i || jr >= n_seqs { continue; }
                let (lo, hi) = if i < jr { (i, jr) } else { (jr, i) };
                if !pair_set.contains(&(lo, hi)) {
                    pairs.push((lo, hi));
                    pair_set.insert((lo, hi));
                    degree[lo as usize] += 1;
                    degree[hi as usize] += 1;
                }
                break;
            }
        }
    }
    pairs.sort();
    pairs
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy { Full, ErdosRenyi, Auto }

pub fn select_pairs<R: FsaRng>(
    n_seqs: u32, rng: &mut R, strategy: Strategy, full_threshold: u32, c: Real,
) -> Vec<Pair> {
    match strategy {
        Strategy::Full => select_pairs_full(n_seqs),
        Strategy::ErdosRenyi => select_pairs_erdos_renyi(n_seqs, rng, c),
        Strategy::Auto => {
            if n_seqs <= full_threshold {
                select_pairs_full(n_seqs)
            } else {
                select_pairs_erdos_renyi(n_seqs, rng, c)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedRng(Vec<Real>, usize);
    impl FsaRng for FixedRng {
        fn next_f64(&mut self) -> Real {
            let v = self.0[self.1 % self.0.len()];
            self.1 += 1;
            v
        }
    }

    #[test]
    fn full_has_all_pairs() {
        let pairs = select_pairs_full(5);
        assert_eq!(pairs.len(), 10);
        assert!(pairs.contains(&(0, 4)));
        assert!(pairs.contains(&(3, 4)));
    }

    #[test]
    fn er_small_falls_back_to_full() {
        let mut rng = FixedRng(vec![0.5, 0.5, 0.5], 0);
        let pairs = select_pairs_erdos_renyi(3, &mut rng, 2.0);
        assert_eq!(pairs.len(), 3);  // 3 choose 2
    }

    #[test]
    fn er_connectivity_patch() {
        // 20 nodes, ER probability ~1.0/N → expect isolated nodes.  The patch
        // must ensure every node has degree ≥ 1 in the returned edge set.
        let mut rng = FixedRng(vec![0.99; 1024], 0);  // mostly skip; patch will fire
        let pairs = select_pairs_erdos_renyi(20, &mut rng, 2.0);
        let mut deg = vec![0u32; 20];
        for &(i, j) in &pairs {
            deg[i as usize] += 1;
            deg[j as usize] += 1;
        }
        for (i, d) in deg.iter().enumerate() {
            assert!(*d >= 1, "node {} has degree 0", i);
        }
    }
}
