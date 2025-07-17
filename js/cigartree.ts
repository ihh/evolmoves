import { PairwiseAlignment, GetPairwiseAlignment } from "./pairalign";
import { Alphabet, SeqLen } from "./sequence";
import { NodeNameMap } from "./msa";
import { History } from "./history";
import { Node, Parent, Children, canonicalBranch, GetTreeNodes } from "./tree";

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
    function endRun() { if (lastRunLen > 0 && lastOp.length > 0) { cigar += lastRunLen.toString() + lastOp; } lastOp = ''; lastRunLen = 0; }
    function addOp(op:string) { if (op === lastOp) { lastRunLen++; } else { endRun(); lastOp = op; lastRunLen = 1; } }
    let x = 0;
    let y = 0;
    a.getPairs().forEach( ([ax, ay]) => {
        while (y < ay) { addOp('I'); ++y; }
        while (x < ax) { addOp('D'); ++x; }
        addOp('M');
        ++x;
        ++y;
    });
    while (y < Ly) { addOp('I'); ++y; }
    while (x < Lx) { addOp('D'); ++x; }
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
        result['distance'] = history.branchLength.get(canonicalBranch(p,n));
        result['cigar'] = encodeCigarString(GetPairwiseAlignment(history.pairwise,p,n)!,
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
 * Converts a History object to a succinct JSON CIGAR tree representation.
 *
 * The CIGAR tree encodes the tree topology, branch distances, pairwise alignments (as CIGAR strings),
 * and optionally the sequences at each node. The result is a compact, lossless representation
 * of the evolutionary history suitable for downstream analysis or visualization.
 *
 * @param history - The History object to encode
 * @param rootNode - Optional root node (defaults to the largest node index if not provided)
 * @param alphabet - Optional alphabet for decoding sequence indices to characters
 * @returns JSON object representing the CIGAR tree
 */
export function cigarTreeFromHistory(history: History, rootNode?: Node, alphabet?: Alphabet): Record<string, any> {
    let root = rootNode;
    if (typeof root !== 'number') {
        const nodes = Array.from(GetTreeNodes(history.tree));
        if (nodes.length === 0)
            throw new Error('Empty tree');
        root = Math.max (...nodes);
    }
    return cigarTreeNode(history, root, root, alphabet);
}
