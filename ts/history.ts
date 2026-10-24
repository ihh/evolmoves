import { Integer } from "./mathutil";
import { SeqLen, Alphabet, NodeSeqMap, SeqLenMap, SeqPos } from "./sequence";
import { PairwiseAlignment, PairwiseAlignmentMap } from "./pairalign";
import { Anc, Desc, parseNewick, Tree, Node, Parent, Children, degree, GetTreeNodes, postorderTraversal, parseBranch, Descendants, BranchLength, BranchLengthMap, makeBranchKey, treeToNewick  } from "./tree";
import { PairHMM } from "./hmm";
import { MSA, MSALengths, parseMSA, NodeNameMap, GetPair, AlignedPos, MSAColumn, ColumnResidues, isValidNodeNameMap } from "./msa";
import { FullEnvelope, AlignmentEnvelope, LocalAlignmentEnvelope, AlignmentBandedEnvelope, minimalRealignBand } from "./envelope";
import { SmideStateIndex, MostProbableStatePath } from './smide';
import { stripNewickMetadata } from './io/newick-meta';
import { StockholmAnnotations, encodeStockholmAnnotationLines } from './io/stockholm-annotations';

/**
 * Represents a complete evolutionary history including tree, alignments, and sequences.
 * 
 * A History object encapsulates all the information needed to describe the evolutionary
 * relationships between sequences: the phylogenetic tree structure, pairwise alignments
 * between adjacent nodes, branch lengths, and the sequences themselves.
 * 
 * This is the central data structure used throughout the MCMC sampling process.
 */
export type History = {
  pairwise: PairwiseAlignmentMap;
  tree: Tree;
  branchLength: BranchLengthMap;
  nodeName: NodeNameMap;  // optional output key used by some formats to tie tree & alignment
  seqs: NodeSeqMap;
  seqLen: SeqLenMap; // Lengths of sequences for each Node
  /** F1.6 — per-leaf static input data, keyed by annotation kind name
   *  registered in `LEAF_ANNOTATION_SPECS` (e.g. `'phylogeography.deme'`,
   *  `'sampling.date'`, `'trait.location'`).  Inner map keys are leaf
   *  `Node` ids; value types are kind-specific (validated against the
   *  registry at chain start).  Plugins read; never written during the
   *  chain.  Optional — chains that don't need annotation data leave it
   *  unset and existing code paths are unaffected. */
  leafAnnotations?: Map<string, Map<Node, unknown>>;
};

/** F1.6 — propagate `leafAnnotations` through a subtree extraction (keep only entries for nodes in
 *  `nodeset`), so per-leaf annotation data survives `MakeSubtree`/`DeleteBranch` and thus every
 *  topology/alignment move (the trait CTMC + MASCO read it mid-chain).  Mirrors the `nodeName`
 *  filtering.  `undefined` in ⇒ `undefined` out (chains without annotations are unaffected). */
export function filterLeafAnnotations(
  la: Map<string, Map<Node, unknown>> | undefined, nodeset: Set<Node>,
): Map<string, Map<Node, unknown>> | undefined {
  if (la === undefined) return undefined;
  const out = new Map<string, Map<Node, unknown>>();
  for (const [kind, m] of la) { const inner = new Map<Node, unknown>(); for (const [n, v] of m) if (nodeset.has(n)) inner.set(n, v); out.set(kind, inner); }
  return out;
}
/** F1.6 — union two histories' `leafAnnotations` at `AddBranch` (the merge point), per kind.  In a
 *  move both halves carry the same originating set (split by {@link filterLeafAnnotations}); the
 *  union restores the full per-leaf data on the recombined history. */
export function unionLeafAnnotations(
  a: Map<string, Map<Node, unknown>> | undefined, b: Map<string, Map<Node, unknown>> | undefined,
): Map<string, Map<Node, unknown>> | undefined {
  if (a === undefined) return b;
  if (b === undefined) return a;
  const out = new Map<string, Map<Node, unknown>>();
  for (const [kind, m] of a) out.set(kind, new Map(m));
  for (const [kind, m] of b) { const e = out.get(kind) ?? new Map<Node, unknown>(); for (const [n, v] of m) e.set(n, v); out.set(kind, e); }
  return out;
}


/**
 * Validates that a History object is well-formed.
 * 
 * This function checks that all components of a History are consistent:
 * - 'tree' is a rooted binary tree
 * - 'branchLength' has a non-negative numerical value for every branch in 'tree' (and no extra values)
 * - either 'nodeName' is empty, or it represents a one-to-one mapping between leaf node indices and unique names
 * - 'seqs' has an entry for every leaf node (and no other entries)
 * - 'seqLen' has an entry for every node
 * - 'pairwise' has a pairwise alignment for every branch in 'tree', and for every match (i,j) between sequences of lengths L,M, the coords are all consistent with the lengths, i.e. 1<=i<=L and 1<=j<=M
 * 
 * @param history - The History object to validate
 * @param opts - Options for validation
 * @returns True if the History is valid, false otherwise
 */
const defaultIsValidHistoryOpts = { requireBinaryTree: false, logWarnings: false };
export function isValidHistory(history: History, opts: { requireBinaryTree?: boolean, logWarnings?: boolean, logger?: (msg: string) => void } = {}): boolean {
  opts = {...defaultIsValidHistoryOpts, ...opts};
  const log = opts.logger ? opts.logger : (opts.logWarnings ? console.warn : () => {});
  try {
    const { tree, branchLength, nodeName, seqs, seqLen, pairwise } = history;
    
    // Get all nodes from the tree
    const allNodes = GetTreeNodes(tree);
    if (allNodes.size === 0) {
      return false; // Empty tree
    }
    
    // Check that tree is rooted binary tree
    // Every internal node should have exactly 2 children, leaf nodes should have 0 children
    const leafNodes = new Set<Node>();
    const root = Math.max(...allNodes); // for the root-relative checks below (rootCount, binary)

    // Leaf classification is by DEGREE (root-INVARIANT): a leaf has degree 1.
    // Rooting the classification at `Math.max(node)` mis-labelled a leaf as internal
    // whenever the highest node-id IS a leaf — an unrooted Mode-1 star, or any
    // caterpillar whose deepest leaf carries the max id — because rooting AT a leaf
    // gives it a child.  That produced a spurious "sequence count mismatch" (the move
    // was correct; the predicate was wrong).  Degree is independent of the root.
    // Leaf = degree 1 (root-INDEPENDENT).  Classifying leaves by "no children when
    // rooted at max" is root-DEPENDENT and mis-labels the max-id node whenever it is
    // itself a leaf — a Mode-1 unrooted star, or a caterpillar whose deepest leaf
    // carries the max id (the regression-#27 bug).  A degree-1 node is a leaf even
    // when it is the ROOT: `(a)b;` is a 2-leaf tree rooted at tip b (b is a leaf AND
    // the root), and a 2-taxon tree may be rooted at either tip.  Every leaf carries
    // observed data, so `seqs.keys()` must equal this set exactly (checked below).
    // (An earlier "exclude the unobserved max-id root" refinement was reverted: it
    // weakened this backstop — a cyclic graph with an unobserved degree-1 max-id node
    // then balanced the leaf count and slipped through — and it diverged from the
    // degree==1 convention that `tree.ts:Leaves()` and the whole kernel already use.)
    for (const node of allNodes) if (degree(node, tree) === 1) leafNodes.add(node);

    // Binary-tree structure check (root-relative; only when required, e.g. a Mode-2
    // rooted binary tree, where Math.max is the genuine degree-2 root).
    if (opts.requireBinaryTree) {
      for (const node of allNodes) {
        const children = Children(node, tree, root);
        if (children.length === 0 || children.length === 2) continue;
        // A degree-2 FBD sampled ancestor (`\secref{fbdsa}`) is observed-internal:
        // one parent + one child ⇒ exactly 1 child when rooted, and its residues
        // are pinned in `seqs`.  Admit it; every other 1-child / >2-child node is
        // malformed.  With no sampled ancestors in `seqs` this never fires ⇒ the
        // check is byte-identical to the old "0 or 2 children" rule.
        if (children.length === 1 && degree(node, tree) === 2 && seqs.has(node)) continue;
        log('not binary');
        return false; // Not a binary tree
      }
    }
    
    // Check that there is exactly one root (node with no parent).
    // Must compare `=== null` rather than `!parent`, because Parent
    // returns `Node | null` and `Node = number`: the node index 0 is
    // falsy in JS, so `if (!parent)` mis-counts any node whose parent
    // is index 0 as a root.
    let rootCount = 0;
    for (const node of allNodes) {
      const parent = Parent(node, tree, root);
      if (parent === null) {
        rootCount++;
      }
    }
    if (rootCount !== 1) {
      log('not rooted');
      return false; // Not rooted or multiple roots
    }
    
    // Check branchLength has non-negative value for every branch and no extras
    const treeBranches = new Set(tree.keys());
    const branchLengthKeys = new Set(branchLength.keys());
    
    if (treeBranches.size !== branchLengthKeys.size) {
      log('wrong branch count');
      return false; // Mismatch in number of branches
    }
    
    for (const branch of treeBranches) {
      if (!branchLengthKeys.has(branch)) {
        log('missing branch length');
        return false; // Missing branch length
      }
      const length = branchLength.get(branch)!;
      if (typeof length !== 'number' || length < 0) {
        log('invalid branch length');
        return false; // Invalid branch length
      }
    }
    
    // Check nodeName mapping using the dedicated validator
    if (!isValidNodeNameMap(nodeName)) {
      log('invalid node name mapping');
      return false; // Invalid node name mapping
    }
    
    // Check that all nodes referenced in nodeName actually exist in the tree
    for (const node of nodeName.nodeToName.keys()) {
      if (!allNodes.has(node)) {
        log('node name references non-existent node');
        return false; // Node name references non-existent node
      }
    }
    
    // seqs must carry every degree-1 leaf, PLUS (optionally) any degree-2 FBD
    // sampled-ancestor node (`\secref{fbdsa}`) — an observed-internal node with
    // one parent + one child whose residues are pinned like a leaf's.  Any other
    // seqs key (an internal node of degree ≠ 1, 2) is invalid.  With no sampled
    // ancestors present (no seqs key of degree 2) this reduces EXACTLY to the old
    // "seqs.keys() == degree-1 leaves" check, so no-SA histories are byte-identical.
    const seqsKeys = new Set(seqs.keys());
    for (const node of leafNodes) {
      if (!seqsKeys.has(node)) {
        log('missing sequence for leaf node');
        return false; // Missing sequence for leaf node
      }
    }
    for (const node of seqsKeys) {
      if (leafNodes.has(node)) continue;               // a degree-1 leaf: observed data
      if (degree(node, tree) === 2) continue;          // a degree-2 sampled ancestor: observed-internal
      log('sequence for non-leaf node');
      return false; // Sequence for a non-leaf, non-SA node
    }
    
    // Check seqLen has entry for every node
    const seqLenKeys = new Set(seqLen.keys());
    if (seqLenKeys.size !== allNodes.size) {
      log('sequence length count mismatch');
      return false; // Mismatch in sequence length count
    }
    
    for (const node of allNodes) {
      if (!seqLenKeys.has(node)) {
        log('missing sequence length');
        return false; // Missing sequence length
      }
      const length = seqLen.get(node)!;
      if (typeof length !== 'number' || length < 0) {
        log('invalid sequence length');
        return false; // Invalid sequence length
      }
    }
    
    // Check pairwise alignments
    const pairwiseKeys = new Set(pairwise.keys());
    if (pairwiseKeys.size !== treeBranches.size) {
      log('pairwise alignment count mismatch');
      return false; // Mismatch in pairwise alignment count
    }
    
    for (const branch of treeBranches) {
      if (!pairwiseKeys.has(branch)) {
        log('missing pairwise alignment');
        return false; // Missing pairwise alignment
      }
      
      const [ancestor, descendant] = parseBranch(branch);
      const alignment = pairwise.get(ancestor, descendant)!;
      const ancestorLength = seqLen.get(ancestor)!;
      const descendantLength = seqLen.get(descendant)!;
      
      // Check alignment coordinates are valid
      for (const [i, j] of alignment.getPairs()) {
        if (i < 0 || i >= ancestorLength || j < 0 || j >= descendantLength) {
          log(`invalid alignment coordinates: (${i}, ${j}) for nodes (${ancestor}, ${descendant}) with sequence lengths (${ancestorLength}, ${descendantLength})`);
          return false; // Invalid alignment coordinates
        }
      }
    }
    
    return true;
  } catch (error) {
    log('error occurred during validation');
    return false; // Any error means invalid
  }
}

/**
 * Observed-internal nodes: nodes that carry an observed sequence (`history.seqs`)
 * yet are NOT degree-1 leaves — the FBD **sampled ancestors** (`\secref{fbdsa}`),
 * degree-2 nodes with one incoming + one outgoing tree edge whose residues are
 * pinned exactly like a leaf's.
 *
 * The set is EMPTY for every ordinary history (only degree-1 leaves are ever in
 * `seqs`; the Mode-2 degree-2 root is unobserved), so callers that special-case
 * these nodes (the substitution-likelihood TS routing in `mcmc.ts`, the LaTeX
 * degree-2 Felsenstein factor) stay byte-identical when there are no sampled
 * ancestors.  Detection is purely structural — seqs-membership × degree === 2 —
 * so no SA-set threading through the history is required.
 */
export function observedInternalNodes(history: History): Set<Node> {
  const out = new Set<Node>();
  for (const n of history.seqs.keys()) {
    if (degree(n, history.tree) === 2) out.add(n);
  }
  return out;
}

/**
 * Constructs a multiple sequence alignment from a History object.
 * 
 * This function implements the core algorithm for building an MSA from the tree
 * and pairwise alignments stored in a History. It performs a postorder traversal
 * of the tree, using state paths to coordinate the alignment construction.
 * 
 * The algorithm follows the mathematical description in the technical documentation,
 * using cursors to track positions in sequences and building columns incrementally.
 * 
 * @param history The evolutionary history containing tree, alignments, and sequences
 * @returns A multiple sequence alignment representing the history
 */
export function BuildMSA(history: History): MSA {
  const { tree, seqLen } = history;

  if (tree.size === 0)
    return []; // Empty tree, return empty MSA

  // Choose a root node (e.g., the last node in the tree)
  const allNodes = GetTreeNodes(tree);
  const rootNode = Math.max (...allNodes);

  // Perform a postorder traversal of the tree
  const postorderNodes = postorderTraversal(tree, rootNode);

  // Initialize state paths
  const statePath: Map<Node, SmideStateIndex[]> = new Map();
  statePath.set(rootNode, [SmideStateIndex.SmideStateS,
                           ...Array(seqLen.get(rootNode)!).fill(SmideStateIndex.SmideStateI),
                           SmideStateIndex.SmideStateE]);

  for (const branchKey of tree) {
    const branch = parseBranch(branchKey);
    const m = Anc(branch,rootNode,tree);
    const n = Desc(branch,rootNode,tree);
    const alignment = history.pairwise.get(m, n);
    if (!alignment) throw new Error(`No pairwise alignment found for branch ${branch}`);
    statePath.set(n, MostProbableStatePath(alignment, seqLen.get(m)!, seqLen.get(n)!));
  }

  // Initialize cursors and MSA
  const j: Map<Node, SeqPos> = new Map();
  const k: Map<Node, SeqPos> = new Map();
  allNodes.forEach(node => {
    j.set(node, 0);
    k.set(node, 0);
  });
  const msa: MSA = [];

  while (statePath.get(rootNode)![k.get(rootNode)!] !== SmideStateIndex.SmideStateE) {
    let m = rootNode;

    for (const n of postorderNodes) {
      if (statePath.get(n)![k.get(n)! + 1] === SmideStateIndex.SmideStateI) {
        m = n;
        break;
      }
    }

    const column: MSAColumn = new Map();
    const unexpandedNodes: Node[] = [m];

    while (unexpandedNodes.length > 0) {
      const currentNode = unexpandedNodes.pop()!;
      k.set(currentNode, k.get(currentNode)! + 1);

      const state = statePath.get(currentNode)![k.get(currentNode)!];
      if (state === SmideStateIndex.SmideStateM || state === SmideStateIndex.SmideStateI) {
        column.set(currentNode, j.get(currentNode)!);
        j.set(currentNode, j.get(currentNode)! + 1);
      }

      if (state !== SmideStateIndex.SmideStateD) {
        for (const child of Children(currentNode, tree, rootNode))
          unexpandedNodes.push(child);
      }
    }

    if (column.size > 0) {
      msa.push(column);
    }
  }

  return msa;
}

/**
 * Parses a Newick tree and FASTA alignment into a History object.
 * 
 * This function combines tree topology from a Newick string with sequence alignment
 * data from a FASTA format string. It handles the conversion from string-based
 * formats to the internal History representation.
 * 
 * @param newickFormatString Newick-format phylogenetic tree string
 * @param fastaFormatString FASTA-format alignment string
 * @param alphabet The sequence alphabet
 * @param gapChar Character representing gaps in the alignment (default: '-')
 * @returns Object containing the parsed History and corresponding MSA
 */
export function parseNewickAndFasta(
  newickFormatString: string,
  fastaFormatString: string,
  alphabet: Alphabet,
  gapChar: string = '-',
  decodeChar?: (c: string) => number,
  /** Optional per-column token splitter for multi-char-token alphabets (F2.3
   *  codons).  Passed through to {@link parseMSA}; default one-char-per-column. */
  tokenizeRow?: (row: string) => string[],
): { history: History, msa: MSA } {
  // Parse the FASTA file into a map of Node names to alignment rows
  const rowMap = new Map<string, string>();
  const lines = fastaFormatString.split(/\r?\n/);
  let currentName = '';
  for (const line of lines) {
    if (line.startsWith('>')) {
      currentName = line.slice(1).trim();
    } else if (currentName) {
      rowMap.set(currentName, (rowMap.get(currentName) || '') + line.trim());
    }
  }
  return parseTreeAndMSA(newickFormatString, rowMap, alphabet, gapChar, decodeChar, tokenizeRow);
}

/**
 * Extracts pairwise alignments from an MSA for all branches in a tree.
 * 
 * This function builds a complete pairwise alignment map by extracting
 * the alignment between every pair of nodes connected by a branch in the tree.
 * 
 * @param msa The multiple sequence alignment
 * @param tree The phylogenetic tree
 * @returns Map from branch keys to pairwise alignments
 */
export function GetPairwiseAlignmentMap (msa: MSA, tree: Tree): PairwiseAlignmentMap {
  const pairwise = new PairwiseAlignmentMap();
  for (const b of tree) {
      const [i, j] = parseBranch(b);
      const alignment = GetPair(msa, i, j);
      pairwise.set(i, j, alignment);
  }
  return pairwise;
}

/**
 * Parses a Newick tree and MSA from string representations.
 * 
 * This is the core parsing function that handles the conversion from external
 * string formats to the internal History representation. It coordinates the
 * parsing of both tree topology and alignment data.
 * 
 * @param newick Newick-format tree string
 * @param rowMap Map from node names to their alignment strings
 * @param alphabet The sequence alphabet
 * @param gapChar Character representing gaps (default: '-')
 * @returns Object containing the parsed History and MSA
 */
export function parseTreeAndMSA(
  newick: string,
  rowMap: Map<string, string>,
  alphabet: Alphabet,
  gapChar: string = '-',
  decodeChar?: (c: string) => number,
  /** Optional per-column token splitter for multi-char-token alphabets (F2.3
   *  codons).  Passed through to {@link parseMSA}; default one-char-per-column. */
  tokenizeRow?: (row: string) => string[],
): { history: History, msa: MSA } {
  // Parse the Newick tree
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Build NodeNameMap
  const nodeToName = new Map<Node, string>();
  const nameToNode = new Map<string, Node>();
  nodeNames.forEach((name, idx) => {
    nodeToName.set(idx, name);
    nameToNode.set(name, idx);
  });
  const nodeNameMap: NodeNameMap = { nodeToName, nameToNode };
  // Map from Node to row string using nameToNode
  const nodeRows = new Map<Node, string>();
  for (const [name, row] of rowMap.entries()) {
    if (nameToNode.has(name)) {
      nodeRows.set(nameToNode.get(name)!, row);
    }
  }
  // Parse MSA and sequences
  const { msa, seqs } = parseMSA(nodeRows, alphabet, gapChar, decodeChar, tokenizeRow);
  // Build pairwise map for all branches in the tree
  const pairwise = GetPairwiseAlignmentMap(msa, tree);
  const seqLen = MSALengths(msa);
  const allTreeNodes = GetTreeNodes(tree);
  // Every tree node needs a length.  A node absent from every MSA column (e.g. a
  // Fitch-absent ancestor in an FSA warm-start, or an internal node written with
  // an all-gap row) is a legitimate *zero-length* sequence, not a missing entry:
  // record 0 so the likelihood treats its branches as full-gap (the i===0 / j===0
  // branch of logGapProb) instead of reading `undefined` and producing a NaN that
  // crashes deep in the gap-probability hypergeometric.
  for (const n of allTreeNodes) if (!seqLen.has(n)) seqLen.set(n, 0);
  // `seqs` must contain exactly the leaf sequences (isValidHistory invariant, and
  // Felsenstein's observed data).  historyToStockholm writes every tree node as a
  // row: ancestral nodes present in some column become '*'-placeholder rows (which
  // parseMSA drops from seqs), but ancestral nodes absent in *all* columns become
  // all-gap rows that parseMSA decodes to an *empty* sequence and adds to seqs.
  // Drop any such non-leaf entries — ancestral sequences are sampled by MCMC, not
  // observed.  Classify by DEGREE (root-independent, matching isValidHistory and
  // tree.ts:Leaves()): an ancestral node has degree >= 2.  Using degree — not "has
  // children when rooted at max" — KEEPS a degree-1 root that carries a real sequence
  // (a tip that is the root, e.g. `(a)b;` rooted at tip b) instead of silently
  // dropping its observed data, which the old Children-based test did (breaking the
  // historyToStockholm round-trip for a root-that-is-also-a-leaf).
  for (const n of [...seqs.keys()]) if (degree(n, tree) !== 1) seqs.delete(n);
  const history = { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs, seqLen };
  return { history, msa };
}

/**
 * Parses a Stockholm format alignment file.
 * 
 * The Stockholm format combines phylogenetic tree information with
 * multiple sequence alignment data in a single file. This function
 * extracts both components and creates a History object.
 * 
 * @param stockholmFormatString Stockholm format string
 * @param alphabet The sequence alphabet
 * @param gapChar Character representing gaps (default: '-')
 * @returns Object containing the parsed History and MSA
 */
export function parseStockholm(
  stockholmFormatString: string,
  alphabet: Alphabet,
  gapChar: string = '-',
  decodeChar?: (c: string) => number,
  /** Optional per-column token splitter for multi-char-token alphabets (F2.3
   *  codons).  Forwarded through to {@link parseTreeAndMSA}/{@link parseMSA};
   *  default (omitted) is one-char-per-column, so the single-char path stays
   *  byte-identical.  When supplied, `decodeChar` must operate on the emitted
   *  TOKENS (e.g. a `'---'` codon-gap column, a `'TTT'` codon), not raw chars. */
  tokenizeRow?: (row: string) => string[],
): { history: History, msa: MSA } {
  // Extract the tree and alignment parts from the Stockholm file
  // First the tree
  const lines = stockholmFormatString.split(/\r?\n/);
  let newick = '';
  // Parse #=GF NH line for Newick tree
  for (const line of lines) {
    if (/^#=GF\s+NH/.test(line)) {
      newick = line.replace(/^#=GF\s+NH\s+/, '').replace(/;?$/, ';');
      break;
    }
  }
  if (!newick) throw new Error('No #=GF NH line found');
  // Strip any BEAST/FigTree `[&…]` (or plain `[…]`) bracket comments so the
  // topology parses with CLEAN node names — parseNewick's tokeniser would
  // otherwise fold `[&kind=Asia]` into the leaf name.  The stripped metadata
  // is re-parsed by the CLI (leafAnnotationsFromNewickMetadata) as per-leaf
  // annotation input; a bracket-free tree is unchanged (byte-identical).
  newick = stripNewickMetadata(newick);
  // Now parse alignment rows, concatenating multi-line rows
  const rowMap = new Map<string, string>();
  for (const line of lines) {
    if (/^\s*#/ .test(line) || /^\s*$/.test(line) || line.startsWith('//')) continue;
    // Residues = everything non-whitespace after the name, so the tolerant
    // decoder (not this regex) decides what each character means — otherwise
    // an exotic character (e.g. a digit or punctuation) would silently truncate
    // the row instead of being wildcarded (lenient) or rejected (strict).
    const m = line.match(/^(\S+)\s+(\S+)/);
    if (m) {
      const name = m[1];
      const seq = m[2];
      rowMap.set(name, (rowMap.get(name) || '') + seq);
    }
  }
  return parseTreeAndMSA(newick, rowMap, alphabet, gapChar, decodeChar, tokenizeRow);
}

/**
 * Converts a History object to Stockholm format.
 * 
 * This function performs the inverse operation of parseStockholm,
 * converting the internal History representation back to the
 * Stockholm format for output.
 * 
 * @param history The evolutionary history to convert
 * @param alphabet The sequence alphabet
 * @param gapChar Character to use for gaps (default: '-')
 * @param wildChar Character to use for wildcard positions (default: '*')
 * @param extraGF Extra per-record `#=GF <key> <value>` lines (e.g. `#=GF logL`
 *               on each posterior sample).  Kept for backwards compatibility;
 *               equivalent to supplying `annotations.gf`, and BOTH are emitted
 *               (extraGF first) when present.
 * @param annotations Optional per-column / per-node / per-residue Stockholm
 *               markup ({@link StockholmAnnotations}).  `#=GF`/`#=GS` are
 *               emitted in the header (after the tree + `extraGF`); `#=GR`/
 *               `#=GC` after the sequence rows.  Every `#=GC`/`#=GR`
 *               aligned-string is validated to be exactly one character per
 *               MSA column (the width of the sequence rows this function
 *               builds) — a mismatch throws.  Omitted ⇒ byte-identical to the
 *               pre-annotation output.
 * @returns Stockholm format string representation
 */
export function historyToStockholm (
  history: History,
  alphabet: Alphabet,
  gapChar: string = '-',
  wildChar: string = '*',
  extraGF: ReadonlyArray<readonly [string, string]> = [],
  annotations?: StockholmAnnotations
): string {
  // Convert the history to a Stockholm format string
  const lines: string[] = [];
  // Add the header
  lines.push('# STOCKHOLM 1.0');
  const allNodes = GetTreeNodes(history.tree);
  const rootNode = Math.max (...allNodes);
  const nodeNameArray = Array.from({ length: rootNode + 1 }, (_, i) => `Node${i}`);
  for (const [node, name] of history.nodeName.nodeToName.entries()) {
    if (node < nodeNameArray.length) {
      nodeNameArray[node] = name;
    }
  }
  lines.push('#=GF NH ' + treeToNewick(history.tree, history.branchLength, nodeNameArray, rootNode));
  // Extra per-record #=GF annotations (e.g. `#=GF logL <value>` on each posterior
  // sample).  parseStockholm skips all non-NH `#=GF`/`#` lines on input, so these
  // are output-only and round-trip-safe.  Empty (the default) ⇒ byte-identical.
  for (const [key, value] of extraGF) lines.push(`#=GF ${key} ${value}`);
  // Per-file (#=GF) and per-sequence (#=GS) annotation markup goes in the header,
  // after the tree + extraGF.  Per-column (#=GC) / per-residue (#=GR) markup is
  // emitted AFTER the sequence rows (below) so a viewer lines the aligned-strings
  // up with the alignment columns.
  if (annotations && (annotations.gf || annotations.gs)) {
    lines.push(...encodeStockholmAnnotationLines({ gf: annotations.gf, gs: annotations.gs }));
  }
  // Add the MSA
  const msa = BuildMSA(history);
  // Multi-char-token (F2.3 codon) alphabets write whole-token columns, so a gap
  // or wildcard column must span the SAME width as a residue token (a 3-char
  // codon → '---' / '***') or the output rows would be ragged and no longer
  // round-trip through the codon `tokenizeRow` splitter.  Single-char alphabets
  // have tokenWidth 1, so gap/wild are unchanged (byte-identical legacy output).
  const tokenWidth = alphabet.length > 0 ? Math.max(...alphabet.map(t => t.length)) : 1;
  const gapCol = gapChar.length === 1 ? gapChar.repeat(tokenWidth) : gapChar;
  const wildCol = wildChar.length === 1 ? wildChar.repeat(tokenWidth) : wildChar;
  const rows = new Map<Node, string>();
  for (const col of msa) {
    const colStrs = new Map<Node, string>();
    allNodes.forEach(node => colStrs.set(node, gapCol));
    const residues = ColumnResidues(col, history.seqs);
    for (const [node, _pos] of col.entries()) {
      if (residues.has(node)) {
        const sym = residues.get(node)!;
        if (sym < 0 || sym >= alphabet.length) {
          throw new Error(`Invalid symbol index ${sym} for node ${node} in column ${col}`);
        }
        colStrs.set(node, alphabet[sym]);
      } else {
        // If the node is not present in the column, use the wildcard column
        // (width-matched to the token width for multi-char/codon alphabets).
        colStrs.set(node, wildCol);
      }
    }
    for (const [node, c] of colStrs.entries()) {
      const seq = rows.get(node) || '';
      rows.set(node, seq + c);
    }
  }
  for (const [node, row] of rows.entries()) {
    const name = history.nodeName.nodeToName.get(node) || nodeNameArray[node] || `Node${node}`;
    lines.push(`${name} ${row}`);
  }
  // Per-column (#=GC) / per-residue (#=GR) markup follows the sequence rows so a
  // viewer aligns each aligned-string char with its alignment column.  Each
  // string is validated to be exactly `msa.length` characters (one per column).
  if (annotations && (annotations.gc || annotations.gr)) {
    lines.push(...encodeStockholmAnnotationLines({ gc: annotations.gc, gr: annotations.gr }, msa.length));
  }
  // Add the footer
  lines.push('//');
  return lines.join('\n') + '\n';
}

/**
 * F2.10 minimal realign envelope (\secref{minimalrealignenvelope}): an ordered list of
 * INVARIANT anchor columns to PIN (forced-match bottlenecks) with banded freedom between
 * them.  Carried alongside the legacy 2-anchor local box as a DISCRIMINATED form so the
 * existing paths stay byte-identical; only {@link MakePairGuide} / {@link MakeEnvelope} (and
 * the WASM Forward dispatch) branch on it.  The anchor columns are re-resolved PER FRAME
 * (forward + reverse) via the same relay proxy the 2-anchor box uses, so the pin cells differ
 * numerically across frames but the construction is direction-invariant (the DB requirement).
 */
export type MinimalEnvelopeMSACoords = { readonly kind: 'minimal-pins'; readonly pins: MSAColumn[] };

/**
 * Represents coordinates for alignment envelopes in MSA space.
 * Contains start and end MSA columns, a minimal-realign pin list, or null if no envelope is defined.
 */
export type EnvelopeCoordinates = [MSAColumn, MSAColumn] | MinimalEnvelopeMSACoords | null;

/** Pairwise (per-branch) resolution of {@link MinimalEnvelopeMSACoords}: 0-based `(mPos, xPos)`
 *  pin cells in the current frame's DP (the `+1` to the DP match cell is applied by
 *  `minimalRealignBand`). */
export type MinimalEnvelopePairwiseCoords = { readonly kind: 'minimal-pins'; readonly pins: [SeqPos, SeqPos][] };

/**
 * Represents coordinates for pairwise alignment envelopes.
 * Contains arrays of sequence position pairs, a minimal-realign pin list, or null.
 */
export type PairwiseEnvelopeCoordinates = [SeqPos, SeqPos][] | MinimalEnvelopePairwiseCoords | null;

/** True iff `e` is a F2.10 minimal-realign pin set (MSA level), not the legacy 2-anchor box. */
export function isMinimalMSAEnvelope(e: EnvelopeCoordinates): e is MinimalEnvelopeMSACoords {
  return e !== null && !Array.isArray(e) && (e as MinimalEnvelopeMSACoords).kind === 'minimal-pins';
}

/** True iff `e` is a F2.10 minimal-realign pin set (pairwise level), not the legacy 2-anchor box. */
export function isMinimalPairwiseEnvelope(e: PairwiseEnvelopeCoordinates): e is MinimalEnvelopePairwiseCoords {
  return e !== null && !Array.isArray(e) && (e as MinimalEnvelopePairwiseCoords).kind === 'minimal-pins';
}

/**
 * Adds a branch between two nodes, merging their histories.
 * 
 * This function implements the "AddBranch" operation described in the
 * technical documentation. It combines two separate histories by
 * connecting them with a new branch and its associated alignment.
 * 
 * @param m First node
 * @param x Second node  
 * @param hm History containing node m
 * @param hx History containing node x
 * @param tmx Branch length between m and x
 * @param amx Pairwise alignment between m and x
 * @returns New History with the branch added
 */
export function AddBranch(
  m: Node,
  x: Node,
  hm: History,
  hx: History,
  tmx: BranchLength,
  amx: PairwiseAlignment
): History {
  const bmx = makeBranchKey(m,x);
  const amx_canon = m < x ? amx : amx.transpose();
  const tree = new Set([...hm.tree, ...hx.tree, bmx]);
  const branchLength = new Map([...hm.branchLength, ...hx.branchLength, [bmx, tmx]]);
  const seqLen = new Map([...hm.seqLen, ...hx.seqLen]);
  const seqs = new Map([...hm.seqs, ...hx.seqs]);
  const nodeName = { nameToNode: new Map([...hm.nodeName.nameToNode, ...hx.nodeName.nameToNode]),
                     nodeToName: new Map([...hm.nodeName.nodeToName, ...hx.nodeName.nodeToName]) };
  const pairwise = new PairwiseAlignmentMap();
  // Copy entries from both histories
  for (const [branch, alignment] of hm.pairwise) {
    const [i, j] = parseBranch(branch);
    pairwise.set(i, j, alignment);
  }
  for (const [branch, alignment] of hx.pairwise) {
    const [i, j] = parseBranch(branch);
    pairwise.set(i, j, alignment);
  }
  // Add the new branch
  const [i, j] = parseBranch(bmx);
  pairwise.set(i, j, amx_canon);

  return {
    tree,
    branchLength,
    seqLen,
    pairwise,
    seqs,
    nodeName,
    leafAnnotations: unionLeafAnnotations(hm.leafAnnotations, hx.leafAnnotations),
  };
}

/**
 * Removes a branch from a history, splitting it into two separate histories.
 * 
 * This function implements the "DeleteBranch" operation, which is the inverse
 * of AddBranch. It splits a history at a specified branch, returning the
 * two resulting subtree histories along with the branch information.
 * 
 * @param m First node of the branch to delete
 * @param x Second node of the branch to delete
 * @param history The history to modify
 * @returns Tuple containing [history_m, history_x, branch_length, alignment]
 * @throws Error if the branch doesn't exist in the history
 */
export function DeleteBranch(
  m: Node,
  x: Node,
  history: History
): [History, History, BranchLength, PairwiseAlignment] {
  const bmx = makeBranchKey(m, x);

  if (!history.tree.has(bmx)) {
    throw new Error("Branch does not exist in the history");
  }

  const nodesetM = Descendants(m, history.tree, x);
  const nodesetX = Descendants(x, history.tree, m);

  const historyM = MakeSubtree(nodesetM, history);
  const historyX = MakeSubtree(nodesetX, history);

  const lmx = history.branchLength.get(bmx)!;
  const amx = history.pairwise.get(m, x)!;

  return [historyM, historyX, lmx, amx];
}

/**
 * Splits a branch by inserting a new internal node.
 * 
 * This function implements the "SplitBranch" operation, replacing a single
 * branch (l,n) with two branches (l,m) and (m,n) where m is a new internal node.
 * This is commonly used in phylogenetic tree rearrangement operations.
 * 
 * @param l First terminal node
 * @param m New internal node to insert
 * @param n Second terminal node
 * @param history The history to modify
 * @param tlm Branch length from l to m
 * @param tmn Branch length from m to n
 * @param lm Sequence length at node m
 * @param alm Pairwise alignment between l and m
 * @param amn Pairwise alignment between m and n
 * @returns New history with the branch split
 */
export function SplitBranch(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  tlm: BranchLength,
  tmn: BranchLength,
  lm: SeqLen,
  alm: PairwiseAlignment,
  amn: PairwiseAlignment,
  nameForM?: string,
): History {
  const [historyL, historyN, ,] = DeleteBranch(l, n, history);

  // Register the new internal node m in nodeName.  Callers that have the
  // pre-peel name (e.g., AS rewind has access to `splits[i].history_0`
  // which still contains m's original name; PG reuses j's id so j's name
  // applies) should pass it via `nameForM` to keep the round trip
  // MergeBranches → SplitBranch lossless at the nodeName level.  Without
  // this, distinct chain states with identical tree/alignments but
  // post-SplitBranch missing-from-nodeName artifacts get serialized to
  // different diagnostic keys, inflating the apparent state count and
  // skewing detailed-balance reports.  The synthetic fallback ensures
  // every internal node has *some* name; callers without context for the
  // original name still produce a well-formed history.
  const effectiveName = nameForM ?? `Node${m}`;

  const historyM: History = {
    tree: new Set(),
    branchLength: new Map(),
    seqLen: new Map([[m, lm]]),
    pairwise: new PairwiseAlignmentMap(),
    seqs: new Map(),
    nodeName: {
      nameToNode: new Map([[effectiveName, m]]),
      nodeToName: new Map([[m, effectiveName]]),
    },
  };

  const historyLM = AddBranch(l, m, historyL, historyM, tlm, alm);
  const historyLMN = AddBranch(m, n, historyLM, historyN, tmn, amn);

  return historyLMN;
}

/**
 * Merges two adjacent branches by removing their common internal node.
 * 
 * This function implements the "MergeBranches" operation, which is the inverse
 * of SplitBranch. It removes an internal node m and merges branches (l,m) and
 * (m,n) into a single branch (l,n).
 * 
 * @param l First terminal node
 * @param m Internal node to remove
 * @param n Second terminal node
 * @param history The history to modify
 * @returns Tuple containing [merged_history, original_lm_length, removed_node_history]
 */
export function MergeBranches(
  l: Node,
  m: Node,
  n: Node,
  history: History
): [History, BranchLength, History] {
  const [historyLM, historyN, lmn, amn] = DeleteBranch(m, n, history);
  const [historyL, historyM, llm, alm] = DeleteBranch(l, m, historyLM);

  const combinedBranchLength = llm + lmn;
  const combinedAlignment = alm.compose(amn);

  const historyLN = AddBranch(l, n, historyL, historyN, combinedBranchLength, combinedAlignment);

  return [historyLN, llm, historyM];
}

/**
 * Suppress (un-root) every degree-2 node by merging its two incident branches.
 *
 * A bifurcating-Newick parse yields a single degree-2 node — the root — sitting on
 * an unrooted internal edge and splitting it in two; this hides that edge from
 * topology moves (NNI cannot reach it) and lets moves "root-slide" the meaningless
 * node.  For Mode-1 (undated) trees the root is a pure convention (TKF92 is
 * reversible, so the likelihood is root-position-invariant up to the small
 * non-Chapman-Kolmogorov approximation TKF92-on-trees already makes — see the
 * TKF92-vs-GGI discussion), so removing it loses nothing but an arbitrary placement
 * and yields a clean unrooted binary tree (all internal nodes degree-3).
 *
 * Each suppression is `MergeBranches(l, m, n)`: it composes the two pairwise
 * alignments `a_lm ∘ a_mn` and sums the branch lengths `ℓ_lm + ℓ_mn`, removing `m`.
 * Composition correctly demotes residues that were inserted on both `m`-branches to
 * separate indels on the merged `l-n` branch (they were never homologous through `m`).
 * Remaining node ids are preserved (only the degree-2 nodes are deleted), so
 * id-keyed state is undisturbed.  The loop generalises to any number of degree-2
 * nodes (e.g. a chain), though a binary rooted tree has exactly one.
 *
 * Mode-2 (dated) trees keep their meaningful degree-2 root (the MRCA carries an age),
 * so callers must apply this only on the Mode-1 path.
 */
export function suppressDegree2Nodes(history: History): History {
  let cur = history;
  for (;;) {
    let m: Node | null = null;
    const nbrs: Node[] = [];
    for (const node of GetTreeNodes(cur.tree)) {
      const ns: Node[] = [];
      for (const bk of cur.tree) {
        const [u, v] = parseBranch(bk);
        if (u === node) ns.push(v);
        else if (v === node) ns.push(u);
      }
      if (ns.length === 2) { m = node; nbrs.push(ns[0], ns[1]); break; }
    }
    if (m === null) return cur;
    const [merged] = MergeBranches(nbrs[0], m, nbrs[1], cur);
    cur = merged;
  }
}

/**
 * Extracts a subtree history from a larger history.
 * 
 * This function creates a new History object containing only the nodes
 * and branches specified in the given node set. It's used to isolate
 * portions of a larger evolutionary history for independent processing.
 * 
 * @param nodeset Set of nodes to include in the subtree
 * @param history The source history
 * @returns New History object containing only the specified subtree
 */
export function MakeSubtree(nodeset: Set<Node>, history: History): History {
  const subtreeBranches = new Set(
    Array.from(history.tree).map(parseBranch)
    .filter(([parent, child]) => nodeset.has(parent) && nodeset.has(child))
    .map(([parent, child]) => makeBranchKey(parent, child))
  );

  const branchLength = new Map(
    Array.from(history.branchLength).filter(([branch]) => subtreeBranches.has(branch))
  );

  const pairwise = new PairwiseAlignmentMap();
  // Add entries that match the subtree branches
  for (const [branch, alignment] of history.pairwise) {
    if (subtreeBranches.has(branch)) {
      const [i, j] = parseBranch(branch);
      pairwise.set(i, j, alignment);
    }
  }

  const seqLen = new Map(
    Array.from(history.seqLen).filter(([node]) => nodeset.has(node))
  );

  const seqs = new Map(
    Array.from(history.seqs).filter(([node]) => nodeset.has(node))
  );

  const nodeName = {
    nameToNode: new Map(
      Array.from(history.nodeName.nameToNode).filter(([, node]) => nodeset.has(node))
    ),
    nodeToName: new Map(
      Array.from(history.nodeName.nodeToName).filter(([node]) => nodeset.has(node))
    ),
  };

  return {
    tree: subtreeBranches,
    branchLength,
    seqLen,
    pairwise,
    seqs,
    nodeName,
    leafAnnotations: filterLeafAnnotations(history.leafAnnotations, nodeset),
  };
}


/**
 * Creates a guide pairwise alignment between nodes m and x.
 * 
 * This function generates a guide alignment by composing existing alignments
 * in the history and guide MSA. It determines the optimal path through the
 * alignment space based on branch lengths and existing sequence relationships.
 * 
 * @param l First terminal node in the split branch
 * @param m Internal node (midpoint)
 * @param n Second terminal node in the split branch
 * @param x Target node to align with m
 * @param history Current evolutionary history
 * @param guideMSA Guide multiple sequence alignment
 * @param envCoords MSA envelope coordinates for constraining the alignment
 * @returns Tuple containing [guide_alignment, pairwise_envelope_coordinates]
 */
export function MakePairGuide(
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  history: History,
  guideMSA: MSA,
  envCoords: EnvelopeCoordinates,
  /** F2.10 (\makepairguide): the relay endpoint of (l,n) ON THE PATH FROM x — i.e.
   *  `nearFarEndpoints(pre-split tree, x, l, n)[0]`, a direction-invariant topology
   *  property.  The caller computes it (it has the pre-split tree where (l,n) is an edge and
   *  x is present; nearFarEndpoints lives in mcmc.ts, so passing it in also avoids a circular
   *  import).  When ABSENT, falls back to the legacy branch-length pick (`lenLM<lenMN`),
   *  which is direction-VARIANT and lossy — kept only for callers not yet threaded. */
  relayK?: Node,
): [PairwiseAlignment, PairwiseEnvelopeCoordinates] {
  const bLM = makeBranchKey(l, m);
  const bMN = makeBranchKey(m, n);

  const lenLM = history.branchLength.get(bLM)!;
  const lenMN = history.branchLength.get(bMN)!;

  const msa = BuildMSA(history);

  const k = relayK ?? (lenLM < lenMN ? l : n);

  const alphaMX = history.pairwise.get(m, k)!.compose(
    GetPair (guideMSA, k, x)!
  );

  let envCoordsMX: PairwiseEnvelopeCoordinates = null;
  if (isMinimalMSAEnvelope(envCoords)) {
    // F2.10 minimal realign envelope (\secref{minimalrealignenvelope}): resolve each
    // INVARIANT anchor column into its (m,x) pin cell IN THIS FRAME — the x-coordinate is
    // invariant (`a.get(x)`, x is untouched), the m-coordinate is re-resolved via the SAME
    // relay proxy `AlignedPos(msa, k, m, a.get(k))` the 2-anchor local box uses (m is a fresh
    // midpoint duplicating the relay endpoint k's column membership).  Positions are 0-based;
    // `minimalRealignBand` applies the `+1` to land the pin on the DP match cell.  A column
    // that fails to resolve in this frame (no relay/x residue, or AlignedPos undefined) is
    // DROPPED (demoted to the free band); the pin set is pre-filtered so the drop is symmetric
    // across frames (see `crossTopologyPersistentPinColumns`).
    const pins: [SeqPos, SeqPos][] = [];
    for (const a of envCoords.pins) {
      const kPos = a.get(k), xPos = a.get(x);
      if (kPos === undefined || xPos === undefined) continue;
      const mPos = AlignedPos(msa, k, m, kPos);
      if (mPos === null) continue;
      pins.push([mPos, xPos]);
    }
    envCoordsMX = { kind: 'minimal-pins', pins };
  } else if (envCoords !== null && Array.isArray(envCoords) && envCoords.length === 2) {
    const [a1, a2] = envCoords;
    // The local-envelope corners $c_1,c_2$ are the DP cells of the MATCH states at
    // the two anchor columns (LaTeX `\localalignmentenvelope`: the band is "flanked
    // by match states at $c_1$ and $c_2$").  The LaTeX positions are 1-based
    // ($k \in \{1\ldots\len_n\}$, \secref{msa}), so position $k$ IS the DP cell that
    // the match consuming residue $k$ lands on (the DP has the extra zero row/column).
    // Our `MSAColumn` positions are 0-based, so a 0-based anchor seqpos $p$ has its
    // match land at DP cell $p+1$ — hence the `+1` that bridges 0-based seqpos to the
    // 1-based DP cell.  Without it the corner sits one cell BEFORE the match, leaving
    // the anchor's match cell inside the free band where it could un-match.
    const c1 = [AlignedPos(msa, k, m, a1.get(k)!)! + 1, a1.get(x)! + 1] as [SeqPos, SeqPos];
    const c2 = [AlignedPos(msa, k, m, a2.get(k)!)! + 1, a2.get(x)! + 1] as [SeqPos, SeqPos];
    envCoordsMX = [c1, c2];
  }

  return [alphaMX, envCoordsMX];
}

/**
 * Extracts pairwise envelope coordinates from MSA envelope coordinates.
 * 
 * This function converts MSA-level envelope coordinates (which specify columns
 * in the multiple sequence alignment) to pairwise coordinates (which specify
 * positions in two specific sequences).
 * 
 * @param x First node
 * @param y Second node
 * @param envCoords MSA envelope coordinates, or null if no envelope is defined
 * @returns Pairwise envelope coordinates, or null if no envelope can be extracted
 */
export function GetPairwiseEnvelopeCoordinates(
  x: Node,
  y: Node,
  envCoords: EnvelopeCoordinates
): PairwiseEnvelopeCoordinates {
  if (isMinimalMSAEnvelope(envCoords)) {
    // F2.10 minimal-pins envelopes are resolved PER FRAME via the relay proxy in
    // MakePairGuide (the m-coordinate is re-mapped through AlignedPos, unlike this simple
    // 2-anchor helper).  They must never reach this path — the reattach realign threads them
    // through MakePairGuide; a caller landing here would silently lose the pins.
    throw new Error('GetPairwiseEnvelopeCoordinates: minimal-pins envelope must be resolved via MakePairGuide, not the 2-anchor helper.');
  }
  if (envCoords === null || !Array.isArray(envCoords) || envCoords.length !== 2) {
    return null;
  }

  const [c1, c2] = envCoords;
  
  const xPos = c1.get(x);
  const yPos = c1.get(y);
  
  if (xPos === undefined || yPos === undefined) {
    return null;
  }
  
  const xEnd = c2.get(x);
  const yEnd = c2.get(y);

  if (xEnd === undefined || yEnd === undefined) {
    return null;
  }

  // `+1`: convert each 0-based anchor seqpos to the DP cell of its MATCH state (the
  // 1-based DP cell, given the extra zero row/column), so the local-envelope band is
  // flanked by the anchors' matches per the LaTeX `\localalignmentenvelope`.  See the
  // matching note in `MakePairGuide`.
  return [[xPos + 1, yPos + 1], [xEnd + 1, yEnd + 1]];
}

/**
 * Creates an alignment envelope for pairwise sequence alignment.
 * 
 * This function constructs different types of alignment envelopes based on
 * the provided parameters. It can create full envelopes, banded envelopes,
 * or local envelopes depending on the band width and envelope coordinates.
 * 
 * Envelopes are used to constrain the dynamic programming search space during
 * pairwise alignment, improving computational efficiency while maintaining
 * alignment quality.
 * 
 * @param Lx Length of the first sequence
 * @param Ly Length of the second sequence
 * @param hmm The pairwise HMM model
 * @param a Guide pairwise alignment
 * @param K Band width (use Infinity for full envelope)
 * @param envCoords Pairwise envelope coordinates, or null for default behavior
 * @returns AlignmentEnvelope object constraining the alignment search space
 */
export function MakeEnvelope(
  Lx: SeqLen,
  Ly: SeqLen,
  hmm: PairHMM,
  a: PairwiseAlignment,
  K: Integer,  // Band width, set to Infinity for full envelope
  envCoords: PairwiseEnvelopeCoordinates
): AlignmentEnvelope {
  if (isMinimalPairwiseEnvelope(envCoords)) {
    // F2.10 minimal realign envelope (\secref{minimalrealignenvelope}): a DISCONNECTED
    // (start,end,reach) band forcing each pin to stay matched, banded between pins.  Empty
    // pins ⇒ minimalRealignBand falls back to the plain banded/full envelope (never a
    // zero-width box).
    return minimalRealignBand(Lx, Ly, hmm.getNumStates(), hmm.getStateTypeFunction(), a, K, envCoords.pins);
  } else if (envCoords !== null && Array.isArray(envCoords)) {
    const [c1, c2] = envCoords;
    return LocalAlignmentEnvelope(hmm, Lx, Ly, hmm.getNumStates(), hmm.getStateTypeFunction(), a, K, c1[0], c1[1], c2[0], c2[1]);
  } else if (K !== Infinity) {
    return AlignmentBandedEnvelope(Lx, Ly, hmm.getNumStates(), hmm.getStateTypeFunction(), a, K);
  } else {
    return FullEnvelope(Lx, Ly, hmm.getNumStates());
  }
}

/** Serialize a {@link History} to the JSON the Rust engine's `HistoryData` deserializes (via serde) —
 *  `{edges, branch_length, seq_len, seqs, pairwise}`, each keyed by the CANONICAL (lo,hi) branch order.
 *  Used to route a whole-history kernel (e.g. the mixture Holmes-Rubin E-step) into the WASM engine so it
 *  is bit-identical to the engine's own move-time computation.  `serde_json` (float_roundtrip) parses the
 *  branch-length f64s to the same bits TS holds. */
export function serializeHistoryData(h: History): string {
  const edges: number[][] = [];
  const branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk);
    edges.push([lo, hi]);
    branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi);
    pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = [];
  for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = [];
  for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}

/** The JSON shape the Rust engine EMITS for a sampled / final history (`HistoryRecord` in
 *  `rust/src/engine/run.rs`).  It is ALMOST the inverse of {@link serializeHistoryData}'s input, but note:
 *  (a) `pairwise` here is an array of bare `[lo, hi, pairs]` TUPLES (not `{lo,hi,pairs}` objects);
 *  (b) records are sorted (edges / pairwise / seq_len / seqs by node); (c) the Mode-2 fields
 *  (`node_times`/`clock_rates`/`ne`/`root`) appear only for dated runs. */
export interface EngineHistoryRecord {
  edges: [number, number][];
  branch_length: [number, number, number][];
  pairwise: [number, number, [number, number][]][];
  seq_len: [number, number][];
  seqs: [number, number[]][];
  node_times?: [number, number][];
  clock_rates?: [number, number, number][];
  ne?: number;
  root?: number;
}

/** Reconstruct a TS {@link History} from the Rust engine's {@link EngineHistoryRecord} JSON — the REVERSE
 *  of {@link serializeHistoryData} (INC-O0d: lets the DB/SBC statistical harness consume the engine's
 *  `sampled_histories`/`final_history` as real `History` objects for `stateKey`/`topologyKey`/flux, once a
 *  throughput-tier numerics reordering moves the chain off engine==TS bit-identity and the parity backstop
 *  can no longer carry DB).  Node ids are PRESERVED by the engine's cigar stored-id round-trip, so
 *  `nodeName`/`leafAnnotations` from the INITIAL history (same ids) are threaded through unchanged — the
 *  engine emits neither.  The Mode-2 age/rate/Ne/root fields are NOT part of a `History` (they ride in the
 *  runner's `extra`); callers that need them read `rec.node_times`/… directly. */
export function historyFromRecord(
  rec: EngineHistoryRecord,
  nodeName?: NodeNameMap,
  leafAnnotations?: Map<string, Map<Node, unknown>>,
): History {
  const tree: Tree = new Set();
  for (const [lo, hi] of rec.edges) tree.add(makeBranchKey(lo, hi));
  const branchLength: BranchLengthMap = new Map();
  for (const [lo, hi, len] of rec.branch_length) branchLength.set(makeBranchKey(lo, hi), len);
  const seqLen: SeqLenMap = new Map();
  for (const [n, l] of rec.seq_len) seqLen.set(n, l);
  const seqs: NodeSeqMap = new Map();
  for (const [n, s] of rec.seqs) seqs.set(n, s);
  // The engine stores each branch CANONICALLY (lo < hi), pairs oriented lo→hi; `PairwiseAlignmentMap.set`
  // with m < n installs as-is (no transpose).  Lx = seqLen[lo], Ly = seqLen[hi].
  const pairwise = new PairwiseAlignmentMap();
  for (const [lo, hi, pairs] of rec.pairwise) {
    pairwise.set(lo, hi, new PairwiseAlignment(pairs, seqLen.get(lo) ?? 0, seqLen.get(hi) ?? 0));
  }
  const h: History = {
    tree,
    branchLength,
    seqLen,
    seqs,
    pairwise,
    nodeName: nodeName ?? { nodeToName: new Map(), nameToNode: new Map() },
  };
  if (leafAnnotations) h.leafAnnotations = leafAnnotations;
  return h;
}
