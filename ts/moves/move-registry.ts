/**
 * move-registry.ts — the (growing) registry of move descriptors.  For the foundation increment it holds the
 * hand-authored CORE move descriptors; the ~30 closure operators and the ~70 plugin param-movers migrate in
 * later (the latter mostly via {@link paramSlideDescriptor}-style generation).  The registry is the single
 * source the move matrix / UI grey-out / CLI reject read.  Design record: `doc/proposals/move-descriptor-schema.md`.
 */
import type { MoveDescriptor } from './move-descriptor';

/** Realign a random subtree — the core alignment sampler (`AlignSubtree`, augmented-MH). */
export const alignSubtreeDescriptor: MoveDescriptor = {
    name: 'alignSubtree', cliFlag: '--weight-align', weightKey: 'weightAlign', label: 'Realign subtree',
    tier: 'core',
    summary: 'Resample the alignment of a random subtree by stochastic Forward traceback on the '
           + 'envelope-restricted TKF92 triad HMMs (augmented-MH).',
    samples: ['alignment'], preserves: ['topology', 'branchLength'],   // realigns only; tree + lengths fixed
    kind: 'mh',
    policy: 'sample a random subtree; Forward-sample its internal alignment on the banded pair/triad HMMs',
    cost: { total: 'T·L·B', span: 'L', memory: 'L·B', class: 'moderate' },   // T subtree branches × banded Forward
    gpuKernel: true, batchable: false,
    db: 'db-validated', adapts: false, specRef: '\\secref{alignsubtree}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'],
    compat: [
        { severity: 'illegal', reason: 'realigns the subtree — illegal when the alignment is held fixed',
          when: (c) => c.fixedAlignment },
    ],
    whenToEnable: 'on by default — the primary alignment sampler; essential whenever indels are uncertain',
    fixes: 'alignment (indel-placement) uncertainty, jointly with the tree',
    defaultOn: true, defaultWeight: 1,
};

/** The registry, keyed by move name (matches Operator.name). */
export const moveRegistry: Record<string, MoveDescriptor> = {
    [alignSubtreeDescriptor.name]: alignSubtreeDescriptor,
};
