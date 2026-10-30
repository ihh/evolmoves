import { PairwiseAlignment, PairwiseAlignmentMap } from "./pairalign";
import { Alphabet, SeqPos, SeqLen, Sequence, NodeSeqMap, SeqLenMap, alphabetTokenWidth, tokenizeFixedWidth } from "./sequence";
import { History } from "./history";
import { Node, Tree, BranchLengthMap, Parent, Children, makeBranchKey, GetTreeNodes } from "./tree";
import { NodeNameMap } from "./msa";

/**
 * Encodes a pairwise alignment as a succinct CIGAR string for a tree branch.
 * The CIGAR string uses 'M' for match, 'I' for insertion, and 'D' for deletion,
 * with prefixed run-length encoding (e.g., '3M2I1D').
 *
 * @param a - PairwiseAlignment object representing the alignment between two nodes
 * @param Lx - Length of the parent sequence
 * @param Ly - Length of the child sequence
 * @param nx - Parent node
 * @param ny - Child node
 * @returns CIGAR string encoding the alignment between nx and ny
 */
export function encodeCigarString (a:PairwiseAlignment, Lx:SeqLen, Ly:SeqLen, nx:Node,ny:Node) : string {
    let cigar = '';
    let lastRunLen = 0;
    let lastOp = '';
    let x = 0;
    let y = 0;
    function endRun() { if (lastRunLen > 0 && lastOp.length > 0) { cigar += lastRunLen.toString() + lastOp; } lastOp = ''; lastRunLen = 0; }
    function addOp(op:string) { if (op === lastOp) { lastRunLen++; } else { endRun(); lastOp = op; lastRunLen = 1; } }
    function gapTo (xpos: SeqPos, ypos: SeqPos) {
        while (y < ypos) { addOp('I'); ++y; }
        while (x < xpos) { addOp('D'); ++x; }
    }
    a.getPairs().forEach( ([ax, ay]) => {
        gapTo(ax, ay);
        addOp('M');
        ++x;
        ++y;
    });
    gapTo(Lx, Ly);
    endRun();
    return cigar;
}

/**
 * Recursively encodes a node and its subtree from a History object as a JSON object in CIGAR tree format.
 *
 * Each node includes its identifier, CIGAR string, branch distance, sequence (if available),
 * and recursively its children.
 *
 * @param history - The History object containing the tree, alignments, and sequences
 * @param rootNode - The root node of the tree
 * @param n - The current node to encode
 * @param alphabet - Optional alphabet for decoding sequence indices to characters (if omitted, sequences are not included)
 * @returns JSON object representing the node and its subtree in CIGAR tree format
 */
const cigarTreeNode = (history: History, rootNode: Node, n: Node, alphabet?: Alphabet): Record<string, any> => {
    let result = {} as Record<string, any>;
    // Original integer Node id.  Lets cigarTreeToHistory reconstruct the exact
    // node numbering (not just a fresh post-order relabelling), which is what
    // makes a snapshot/resume round trip node-identity-preserving — required
    // for bit-exact MCMC resume, since the sampler's node selection is
    // identity-sensitive.  Harmless extra field for visualization consumers.
    result['node'] = n;
    // Add node identifier if available
    if (history.nodeName && history.nodeName.nodeToName.has(n))
        result['id'] = history.nodeName.nodeToName.get(n);
    // Root node: encode as a full insertion of its length
    if (n === rootNode) {
        const L_root = history.seqLen.get(n);
        if (L_root)
            result['cigar'] = L_root.toString() + 'I';
    } else {
        // Non-root: encode branch distance and CIGAR string for parent-child alignment
        const p: Node | null = Parent(n, history.tree, rootNode);
        if (p === null)
            throw new Error(`Node ${n} has no ${rootNode}-ward parent in ${Array.from(history.tree).map(b => b.toString()).join(' ')}`);
        result['distance'] = history.branchLength.get(makeBranchKey(p,n));
        result['cigar'] = encodeCigarString(history.pairwise.get(p,n)!,
                                            history.seqLen.get(p)!, history.seqLen.get(n)!, p, n);
    }
    // Optionally add sequence string if available
    if (history.seqs.has(n) && alphabet)
        result['sequence'] = history.seqs.get(n)!.map((c) => alphabet[c]).join('');
    // Recursively encode children
    const children = Children(n, history.tree, rootNode);  
    if (children.length > 0)
        result['child'] = children.map((c) => cigarTreeNode(history, rootNode, c, alphabet));
    return result;
}

/**
 * Converts an evolutionary history to CIGAR tree format.
 * 
 * This function creates a tree representation where each branch is annotated
 * with a CIGAR string describing the alignment between parent and child nodes.
 * The CIGAR tree format is useful for compact representation of phylogenetic
 * alignments and can be used for visualization or further processing.
 * 
 * The resulting tree structure includes:
 * - Node IDs (if available in the history)
 * - Branch lengths
 * - CIGAR strings for each branch
 * - Sequences (if alphabet is provided)
 * 
 * @param history Evolutionary history to convert
 * @param rootNode Optional root node (defaults to highest-numbered node)
 * @param alphabet Optional alphabet for sequence conversion
 * @returns Tree object in CIGAR format
 * @throws Error if the tree is empty
 */
export function historyToCigarTree(history: History, rootNode?: Node, alphabet?: Alphabet): Record<string, any> {
    let root = rootNode;
    if (typeof root !== 'number') {
        const nodes = Array.from(GetTreeNodes(history.tree));
        if (nodes.length === 0)
            throw new Error('Empty tree');
        root = Math.max (...nodes);
    }
    return cigarTreeNode(history, root, root, alphabet);
}

/**
 * Parses a CIGAR string of the form `"3M2I1D…"` into an explicit list of
 * `(parent-pos, child-pos)` match pairs plus the implied (Lx, Ly) lengths.
 * Convention matches `encodeCigarString`: 'M' consumes one parent and one
 * child position; 'I' consumes one child only; 'D' consumes one parent only.
 *
 * Positions are 0-indexed (matching the existing `PairwiseAlignment`
 * constructor convention).
 */
function decodeCigarString(cigar: string): { pairs: [SeqPos, SeqPos][]; Lx: SeqLen; Ly: SeqLen } {
    const pairs: [SeqPos, SeqPos][] = [];
    let x = 0, y = 0;
    let i = 0;
    while (i < cigar.length) {
        // Read the run length.
        let j = i;
        while (j < cigar.length && cigar.charCodeAt(j) >= 0x30 && cigar.charCodeAt(j) <= 0x39) j++;
        if (j === i) throw new Error(`Malformed CIGAR string '${cigar}' at offset ${i}`);
        const n = parseInt(cigar.slice(i, j), 10);
        const op = cigar[j];
        if (op === 'M')      { for (let k = 0; k < n; k++) { pairs.push([x, y]); x++; y++; } }
        else if (op === 'I') { y += n; }
        else if (op === 'D') { x += n; }
        else throw new Error(`Unknown CIGAR op '${op}' in '${cigar}'`);
        i = j + 1;
    }
    return { pairs, Lx: x, Ly: y };
}

/**
 * Inverse of `historyToCigarTree`: reconstructs a full `History` from a
 * CIGAR-tree JSON object.  Requires sequences to be present (i.e. the
 * source `historyToCigarTree` was called with an `alphabet`), so that the
 * round trip preserves leaf and internal residues.
 *
 * Node numbering: if every node carries its original integer id (the `node`
 * field emitted by `historyToCigarTree`), the original numbering is restored
 * EXACTLY, so the round trip is node-identity-preserving (required for
 * bit-exact MCMC resume — the sampler's node selection is identity-sensitive).
 * If any `node` field is missing (e.g. a hand-authored or legacy cigar tree),
 * it falls back to a fresh depth-first post-order numbering (leaves get lower
 * numbers, internals higher, root largest — the `randomBifurcatingTree`
 * convention), in which case the integers may differ from the original but
 * `nodeName`-keyed access is unaffected.
 *
 * @param tree CIGAR-tree JSON object (as produced by `historyToCigarTree`).
 * @param alphabet Alphabet used to encode the sequences; required for
 *                 sequence decoding.  Must match the alphabet originally
 *                 used.
 * @returns Reconstructed History.
 */
export function cigarTreeToHistory(tree: Record<string, any>, alphabet: Alphabet): History {
    const symToIdx = new Map<string, number>();
    alphabet.forEach((s, i) => symToIdx.set(s, i));

    // If EVERY node carries its original integer id (`node`, emitted by
    // historyToCigarTree), reconstruct with those exact ids so the round trip
    // preserves node identity (bit-exact MCMC resume).  All-or-nothing: mixing
    // stored ids with a fresh counter could collide, so any missing `node`
    // field falls back to fresh post-order numbering for the whole tree.
    const allHaveNodeId = (n: Record<string, any>): boolean =>
        typeof n.node === 'number'
        && (n.child ?? []).every((c: Record<string, any>) => allHaveNodeId(c));
    const useStoredIds = allHaveNodeId(tree);

    // Walk the tree in two passes:
    //   1. Assign Node integers (stored ids when present, else fresh post-order:
    //      children first, root last), collect parent map, branch lengths,
    //      sequences, and cigar strings.
    //   2. Build the History fields from the collected data.
    let nextNode = 0;
    const nodeToName = new Map<Node, string>();
    const nameToNode = new Map<string, Node>();
    const parentOf = new Map<Node, Node>();
    const branchLength: BranchLengthMap = new Map();
    const seqs: NodeSeqMap = new Map();
    const seqLen: SeqLenMap = new Map();
    // For each non-root node: the cigar describing its parent→child alignment,
    // and the branch length to its parent.
    const childCigar = new Map<Node, string>();
    const childDistance = new Map<Node, number>();

    function visit(n: Record<string, any>, isRoot: boolean): Node {
        const childNodes: Node[] = (n.child ?? []).map((c: Record<string, any>) => visit(c, false));
        const me = useStoredIds ? (n.node as Node) : nextNode++;
        if (typeof n.id === 'string') {
            nodeToName.set(me, n.id);
            nameToNode.set(n.id, me);
        }
        if (typeof n.sequence === 'string') {
            // ★ 2026-10-29 — MULTI-CHAR ALPHABETS.  This read the stored sequence ONE CHARACTER AT A
            // TIME (`for (const ch of n.sequence)`), which assumes one character == one alphabet symbol.
            // On a CODON alphabet that throws on the first nucleotide, so `evolmoves mcmc --resume` on a
            // codon fixture died with `Symbol 'T' not in alphabet` — OWNER-INDEPENDENTLY (it reproduced
            // with no plugin flag at all), while the native tier resumed fine.  Task #36's "ONE generic
            // fixed-width column tokenizer" migration missed this file.  Now routed through the shared
            // `alphabetTokenWidth` + `tokenizeFixedWidth`, which are BYTE-NEUTRAL for a single-char
            // alphabet (width 1 ⇒ one token per character, exactly the old loop) and correct for codons.
            // The stored sequence is UNGAPPED (cigartree keeps gaps in the CIGAR, not in `sequence`), so
            // no gap-token handling is needed here.
            const seq: Sequence = [];
            const width = alphabetTokenWidth(alphabet);
            for (const tok of tokenizeFixedWidth(n.sequence, width, { rowLabel: `cigar-tree node ${n.id ?? me}` })) {
                const idx = symToIdx.get(tok);
                if (idx === undefined) throw new Error(`Symbol '${tok}' not in alphabet`);
                seq.push(idx);
            }
            seqs.set(me, seq);
            seqLen.set(me, seq.length);
        }
        for (const c of childNodes) parentOf.set(c, me);
        // The root's `cigar` is just "<L>I" (full insertion of L symbols); we
        // don't keep it because the root has no parent.  For non-root nodes,
        // `cigar` and `distance` describe the parent→child branch.
        if (!isRoot) {
            if (typeof n.cigar !== 'string') {
                throw new Error(`Non-root node ${me} (id ${n.id}) has no CIGAR`);
            }
            childCigar.set(me, n.cigar);
            if (typeof n.distance === 'number') childDistance.set(me, n.distance);
        }
        return me;
    }
    const rootNode = visit(tree, true);
    void rootNode; // root identified by absence in `parentOf`; not separately stored

    // Build the Tree (set of branches) and finalize branchLength + pairwise.
    const treeSet: Tree = new Set();
    const pairwise = new PairwiseAlignmentMap();
    for (const [child, parent] of parentOf) {
        const bk = makeBranchKey(parent, child);
        treeSet.add(bk);
        const dist = childDistance.get(child);
        if (dist !== undefined) branchLength.set(bk, dist);
        const cigar = childCigar.get(child)!;
        const { pairs, Lx, Ly } = decodeCigarString(cigar);
        const lenParent = seqLen.get(parent);
        const lenChild = seqLen.get(child);
        if (lenParent !== undefined && lenParent !== Lx) {
            throw new Error(`CIGAR for child ${child} (id ${nodeToName.get(child)}): parent length ${Lx} from CIGAR ≠ stored ${lenParent}`);
        }
        if (lenChild !== undefined && lenChild !== Ly) {
            throw new Error(`CIGAR for child ${child} (id ${nodeToName.get(child)}): child length ${Ly} from CIGAR ≠ stored ${lenChild}`);
        }
        // If we have no explicit sequence (e.g., the source didn't supply an
        // alphabet), back-fill seqLen from the CIGAR-implied lengths so the
        // downstream kernel can still operate on the topology.
        if (lenParent === undefined) seqLen.set(parent, Lx);
        if (lenChild === undefined)  seqLen.set(child, Ly);
        pairwise.set(parent, child, new PairwiseAlignment(pairs, Lx, Ly));
    }

    const nodeName: NodeNameMap = { nodeToName, nameToNode };
    return { tree: treeSet, branchLength, seqs, seqLen, pairwise, nodeName };
}
