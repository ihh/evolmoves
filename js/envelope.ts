import { SeqPos, SeqLen } from './sequence';
import { StateIndex, AncestorLength, DescendantLength, MostProbableStatePath } from './hmm';
import { PairwiseAlignment } from './pairalign';

export interface Iterator<T> {
    done(): boolean;
    current(): T;
    next(): void;
}

// Implement the following typedefs functions with the given function signatures using the implementation strategies shown
// AlignmentEnvelope: (SeqPos, SeqPos, StateIndex) => boolean;
export type AlignmentEnvelopeVisits = (x: SeqPos, y: SeqPos, state: StateIndex) => boolean;

// AlignmentEnvelopeIterator: Iterator<[SeqPos, SeqPos, StateIndex]>
export interface AlignmentEnvelopeIterator extends Iterator<[SeqPos, SeqPos, StateIndex]> {
    // No additional methods needed; it inherits from Iterator
}

export interface AlignmentEnvelope {
    visits: AlignmentEnvelopeVisits;
    iterator(): AlignmentEnvelopeIterator;
}

// Implement the following (including both visits and iterator methods) for the following envelope types:

// StatePathEnvelope: (StatePath) => AlignmentEnvelope; visits (ancestorPrefixLength,descendantPrefixLength,state) tuples by stepping along the state path.
// CoorDEnvelopeParams: {begin:SeqPos,end:SeqPos}[] (a type for parameterizing CoordEnvelope)
// CoordEnvelope: (CoordEnvelopeParams, nStates:StateIndex) => AlignmentEnvelope; visits (x,y,state) if params[y].begin <= x < params[y].end amd 0<=state<nStates
// FullEnvelope (Lx:SeqLen, Ly:SeqLen, N:StateIndex) => AlignmentEnvelope; loops over all (x,y,state) tuples where 0 <= x < L and 0 <= y < M and 0 <= state < N
// AlignmentBandedEnvelope: (Lx: SeqLen, Ly: SeqLen, N: StateIndex, A: PairwiseAlignment, bandWidth: number) => AlignmentEnvelope; implements Algorithm 4 as described in latex below
// LocalAlignmentEnvelope: (Lx: SeqLen, Ly: SeqLen, N: StateIndex, A: PairwiseAlignment, bandWidth: number, x1: SeqPos, y1: SeqPos, x2: SeqPos, y2: SeqPos) => AlignmentEnvelope; which ises AlignmentBandedEnvelope for x1<= x < x2 and y1 <= y < y2, and reverts to StatePathEnvelope(MostProbableStatePath(A,Lx,Ly)) for the rest of the alignment.

// Pseudocode/latex for implementing AlignmentBandedEnvelope using CoordEnvelope:
// Let $a \in \allpairwise(\len_x,\len_y)$ be a pairwise alignment and let
// $x=f(y)$ be the piecewise linear curve that runs from $(0,0)$ through each point $(x,y)$ in the alignment to $(\len_x+1,\len_y+1)$, so
// \[
// f(y) = \xprev(y) + (y - \yprev(y)) \frac{\xnext(y)-\xprev(y)}{\ynext(y)-\yprev(y)}
// \]
// where
// \begin{eqnarray*}
// (\xprev(y),\yprev(y)) & = & \max \{ (x',y') \in a',y' \leq y \} \\
// (\xnext(y),\ynext(y)) & = & \min \{ (x',y') \in a',y' > y \}
// \end{eqnarray*}
// 
// The $K$-banded envelope around a pairwise alignment $a$ is defined by
// \begin{eqnarray*}
// \lefteqn{\alignband(\len_x,\len_y,a,K) =} & & \\
// & & \envelopefor \left( \left\{ (x,y): |x-f(y)| \leq \frac{K}{2} \right\} \right)
// \end{eqnarray*}
// 
// An efficient implementation is given in \algoref{alignband}.
// 
// \begin{algorithm}
// \caption{$\alignband(\len_x,\len_y,a,K)$}
// \index{\alignband}
// \alglabel{alignband}
// \algrequire{Pairwise alignment $a \in \allpairwise(\len_x,\len_y)$, band width $K$}
// \algensure{$K$-banded alignment envelope}
// \begin{algorithmic}
// \State $f \gets [0]$
// \State $(x,y) \gets (0,0)$
// \State \For{$(\xnext,\ynext) \in a \cup \{(\len_x+1,\len_y+1)\}$ (sorted in increasing order)}
// \State $(\xprev,\yprev) \gets (x,y)$
// \State $x \gets \next$
// \State \While{$y < \ynext$}
// \State $y \gets y+1$
// \State $f \gets f +  [\xprev + (y - \yprev) (\xnext - \xprev) / (\ynext - \yprev)]$
// \EndWhile
// \EndFor
// \State $\xbegin \gets []$
// \State $\xend \gets []$
// \State \For{$y=0$ to $\len_y$}
// \State $i \gets \max(0, \lceil f(y) - K/2 \rceil)$
// \State $j \gets \min(\len_x+1, \lfloor f(y) + K/2 \rfloor + 1)$
// \State $\xbegin \gets \xbegin + [i]$
// \State $\xend \gets \xend + [j]$
// \EndFor
// \\
// \Return $(\xbegin,\xend)$  .... i.e. the CoordEnvelopeParams
// \end{algorithmic}
// \end{algorithm}
