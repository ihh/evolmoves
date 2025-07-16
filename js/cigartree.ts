import { PairwiseAlignment, GetPairwiseAlignment } from "./pairalign";
import { Alphabet, SeqPos, SeqLen } from "./sequence";
import { NodeNameMap } from "./msa";
import { History } from "./history";
import { Node, Parent, Children, canonicalBranch, GetTreeNodes } from "./tree";

/**
 * Encodes a pairwise alignment as a CIGAR string.
 * 
 * CIGAR (Compact Idiosyncratic Gapped Alignment Report) is a standard format
 * for representing alignment operations. This function converts a pairwise
 * alignment into a CIGAR string using the following operations:
 * - M: Match/mismatch (aligned positions)
 * - I: Insertion in second sequence relative to first
 * - D: Deletion in second sequence relative to first
 * 
 * @param a Pairwise alignment between two sequences
 * @param Lx Length of the first sequence
 * @param Ly Length of the second sequence
 * @param nx First node (for documentation purposes)
 * @param ny Second node (for documentation purposes)
 * @returns CIGAR string representation of the alignment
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
 * Creates a tree node representation for CIGAR tree format.
 * 
 * This function recursively constructs a tree node object that contains
 * CIGAR strings for each branch, branch lengths, and optionally sequences.
 * It's used internally by cigarTreeFromHistory to build the complete tree.
 * 
 * @param history Evolutionary history containing tree, alignments, and sequences
 * @param rootNode Root node of the tree
 * @param n Current node being processed
 * @param alphabet Optional alphabet for converting sequences to strings
 * @returns Tree node object with CIGAR annotations
 */
const cigarTreeNode = (history: History, rootNode: Node, n: Node, alphabet?: Alphabet): Record<string, any> => {
    let result = {} as Record<string, any>;
    if (history.nodeName && history.nodeName.nodeToName.has(n))
        result['id'] = history.nodeName.nodeToName.get(n);
    if (n === rootNode) {
        const L_root = history.seqLen.get(n);
        if (L_root)
            result['cigar'] = 'I' + L_root.toString();
    } else {
        const p: Node | null = Parent(n, history.tree, rootNode);
        if (p === null)
            throw new Error(`Node ${n} has no ${rootNode}-ward parent in ${Array.from(history.tree).map(b => b.toString()).join(' ')}`);
        result['distance'] = history.branchLength.get(canonicalBranch(p,n));
        result['cigar'] = encodeCigarString(GetPairwiseAlignment(history.pairwise,p,n)!,
                                            history.seqLen.get(p)!, history.seqLen.get(n)!, p, n);
    }
    if (history.seqs.has(n) && alphabet)
        result['sequence'] = history.seqs.get(n)!.map((c) => alphabet[c]).join('');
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
