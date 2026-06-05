//! Tree types: interned `Node` + packed `BranchKey` + helpers.
//!
//! - `Node` is a dense `u32`.
//! - `BranchKey` is a packed `u64`: `(min as u64) << 32 | (max as u64)`.
//! - `Tree` is a `FxHashSet<BranchKey>` (matches TS `Set<BranchKey>`
//!   semantics without `SipHash`).

use rustc_hash::FxHashSet;

pub type Node = u32;
pub type BranchKey = u64;
pub type Tree = FxHashSet<BranchKey>;

#[inline]
pub fn make_branch_key(i: Node, j: Node) -> BranchKey {
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    ((lo as u64) << 32) | (hi as u64)
}

#[inline]
pub fn parse_branch(b: BranchKey) -> (Node, Node) {
    let lo = (b >> 32) as Node;
    let hi = (b & 0xFFFF_FFFF) as Node;
    (lo, hi)
}

#[inline]
pub fn degree(n: Node, t: &Tree) -> u32 {
    let mut d = 0u32;
    for &b in t {
        let (lo, hi) = parse_branch(b);
        if lo == n || hi == n {
            d += 1;
        }
    }
    d
}

pub fn get_tree_nodes(t: &Tree) -> FxHashSet<Node> {
    let mut nodes = FxHashSet::default();
    for &b in t {
        let (lo, hi) = parse_branch(b);
        nodes.insert(lo);
        nodes.insert(hi);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_canonical() {
        assert_eq!(make_branch_key(1, 5), make_branch_key(5, 1));
        let (lo, hi) = parse_branch(make_branch_key(1, 5));
        assert_eq!((lo, hi), (1, 5));
    }

    #[test]
    fn degree_basic() {
        let mut t = Tree::default();
        for i in 0..4 {
            t.insert(make_branch_key(i, 4));
        }
        assert_eq!(degree(4, &t), 4);
        assert_eq!(degree(0, &t), 1);
    }
}
