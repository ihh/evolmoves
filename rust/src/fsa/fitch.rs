//! Fitch parsimony for ancestral presence/absence imputation.
//!
//! Mirrors `ts/fsa/fitch.ts`.  Bottom-up intersection-or-union pass,
//! top-down "prefer parent's state" pass.  Binary character per
//! (column, node).  Bitmask: bit 0 = ABSENT, bit 1 = PRESENT.

use crate::tree::{Tree, Node, parse_branch};

#[derive(Clone, Debug)]
pub struct FitchResult {
    /// `presence[col][node]` = true iff `node` carries a residue in MSA column `col`.
    pub presence: Vec<Vec<bool>>,
}

const ABSENT: u8 = 1;
const PRESENT: u8 = 2;
const ABSENT_PRESENT: u8 = ABSENT | PRESENT;

/// Adjacency from the unordered tree, rooted at `root`.  Returns children
/// as the neighbour set with the parent excluded.  We compute `children_of`
/// once per call.
fn build_children(tree: &Tree, root: Node, n_nodes: usize) -> Vec<Vec<Node>> {
    // Adjacency from undirected branches
    let mut adj: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for &b in tree {
        let (a, c) = parse_branch(b);
        adj[a as usize].push(c);
        adj[c as usize].push(a);
    }
    // BFS from root to derive a parent vector
    let mut parent: Vec<Option<Node>> = vec![None; n_nodes];
    let mut visited: Vec<bool> = vec![false; n_nodes];
    let mut stack: Vec<Node> = vec![root];
    visited[root as usize] = true;
    while let Some(v) = stack.pop() {
        for &nb in &adj[v as usize] {
            if !visited[nb as usize] {
                visited[nb as usize] = true;
                parent[nb as usize] = Some(v);
                stack.push(nb);
            }
        }
    }
    // Children: every neighbour that isn't the parent
    let mut children: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for n in 0..n_nodes {
        for &nb in &adj[n] {
            if parent[n] != Some(nb) {
                children[n].push(nb);
            }
        }
    }
    children
}

/// Run Fitch parsimony per MSA column.
///
/// - `leaf_presence[col][li]` = true iff leaf `li` has a residue in column `col`
/// - `leaf_nodes[li]`         = the Node ID for leaf index `li`
/// - `internal_nodes`         = internal nodes in postorder (children before parent)
/// - `tree`                   = undirected branch set
/// - `root`                   = topological root for the top-down pass
pub fn fitch_presence(
    leaf_presence: &[Vec<bool>],
    leaf_nodes: &[Node],
    internal_nodes: &[Node],
    tree: &Tree,
    root: Node,
) -> FitchResult {
    let n_cols = leaf_presence.len();
    // Highest node id present + 1 = n_nodes (mirrors the TS impl).
    let mut max_id: u32 = root;
    for &n in leaf_nodes { if n > max_id { max_id = n; } }
    for &n in internal_nodes { if n > max_id { max_id = n; } }
    let n_nodes = (max_id as usize) + 1;

    let children = build_children(tree, root, n_nodes);

    // State sets (bitmask) per (col, node)
    let mut state_set: Vec<Vec<u8>> = vec![vec![0u8; n_nodes]; n_cols];

    // Bottom-up pass
    for col in 0..n_cols {
        // Init leaves
        for (li, &n) in leaf_nodes.iter().enumerate() {
            state_set[col][n as usize] = if leaf_presence[col][li] { PRESENT } else { ABSENT };
        }
        // Internal nodes in postorder
        for &n in internal_nodes {
            let kids = &children[n as usize];
            let mut inter: u8 = ABSENT_PRESENT;
            let mut union: u8 = 0;
            for &k in kids {
                inter &= state_set[col][k as usize];
                union |= state_set[col][k as usize];
            }
            state_set[col][n as usize] = if inter != 0 { inter } else { union };
        }
    }

    // Top-down pass: preorder = [root, then non-root internals in reverse postorder, then leaves].
    let mut preorder: Vec<Node> = Vec::with_capacity(n_nodes);
    preorder.push(root);
    for i in (0..internal_nodes.len()).rev() {
        if internal_nodes[i] != root { preorder.push(internal_nodes[i]); }
    }
    for &l in leaf_nodes { preorder.push(l); }

    let mut final_state: Vec<Vec<u8>> = vec![vec![0u8; n_nodes]; n_cols];
    for col in 0..n_cols {
        let rs = state_set[col][root as usize];
        final_state[col][root as usize] = if rs & PRESENT != 0 { PRESENT } else { ABSENT };
        for &parent in &preorder {
            let parent_state = final_state[col][parent as usize];
            for &k in &children[parent as usize] {
                let child_set = state_set[col][k as usize];
                final_state[col][k as usize] = if child_set & parent_state != 0 {
                    parent_state
                } else if child_set & PRESENT != 0 {
                    PRESENT
                } else {
                    ABSENT
                };
            }
        }
    }

    let mut presence: Vec<Vec<bool>> = vec![vec![false; n_nodes]; n_cols];
    for col in 0..n_cols {
        for n in 0..n_nodes {
            presence[col][n] = final_state[col][n] == PRESENT;
        }
    }
    FitchResult { presence }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{Tree, make_branch_key};

    /// 4-leaf balanced tree:  (A, B) and (C, D) cherries; root joins them.
    /// Leaves: 0=A, 1=B, 2=C, 3=D.  Internals: 4=AB, 5=CD, 6=root.
    /// Branches: 0-4, 1-4, 4-6, 2-5, 3-5, 5-6.
    #[test]
    fn min_change_two_cherries() {
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 4));
        tree.insert(make_branch_key(1, 4));
        tree.insert(make_branch_key(4, 6));
        tree.insert(make_branch_key(2, 5));
        tree.insert(make_branch_key(3, 5));
        tree.insert(make_branch_key(5, 6));

        // Column 0: A, B present; C, D absent → presence intersects to {present} at 4, {absent} at 5
        let lp = vec![vec![true, true, false, false]];
        let leaf_nodes: Vec<Node> = vec![0, 1, 2, 3];
        // postorder (children before parent): 4, 5, 6
        let internal: Vec<Node> = vec![4, 5, 6];
        let root: Node = 6;
        let r = fitch_presence(&lp, &leaf_nodes, &internal, &tree, root);
        assert_eq!(r.presence.len(), 1);
        assert_eq!(r.presence[0][4], true,  "AB ancestor should be present");
        assert_eq!(r.presence[0][5], false, "CD ancestor should be absent");
        // Root can go either way; the TS impl picks PRESENT when ambiguous.
        // Just check finite.
        let _ = r.presence[0][6];
    }
}
