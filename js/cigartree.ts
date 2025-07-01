import { PairwiseAlignment, GetPairwiseAlignment } from "./pairalign";
import { Alphabet, SeqLen } from "./sequence";
import { NodeNameMap } from "./msa";
import { History } from "./history";
import { Node, Parent, Children, canonicalBranch, GetTreeNodes } from "./tree";

export function encodeCigarString (a:PairwiseAlignment, Lx:SeqLen, Ly:SeqLen, nx:Node,ny:Node) : string {
    let cigar = '';
    let lastRunLen = 0;
    let lastOp = '';
    function endRun() { if (lastRunLen > 0 && lastOp.length > 0) { cigar += lastOp + lastRunLen.toString(); } lastOp = ''; lastRunLen = 0; }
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
