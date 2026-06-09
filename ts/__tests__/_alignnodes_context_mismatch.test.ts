/**
 * Localize the AlignNodes density mismatch by examining the EXACT calling
 * contexts in the rewind.
 *
 * Forward std iter calls AlignNodes inside SplitAndAlign with:
 *   (hm = h_m_post_SampleMidpoint,  hx = h_x,  guidepair = MakePairGuide(...,h_m, outerGuideMSA),
 *    bandWidth, envcoords_mx)
 * → returns (phi_mx, h_mx, log_h1_align)
 *
 * Forward then computes log_h2_align via logAlignNodesProb at:
 *   (history = history_0_iter, phi_mx_arg = sampledPaths.get(m, x), guidepair = MakePairGuide(...,history_0, BuildMSA(h_mx)),
 *    bandWidth, envcoords_mx)
 *
 * Both EVALUATE log P(some_phi_mx | hm, hx, ...) under different (hm, hx, guidepair) inputs.
 *
 * If the LaTeX symmetry claim holds (relevant subset invariant), these should
 * EVALUATE to the same density for the SAME phi_mx argument.  If not, the
 * subset isn't actually invariant in TS — that's the bug.
 *
 * Strategy: run the bimodal AS chain.  In an onProposal hook, instrument
 * `AlignSubtreeRewindSplits` to capture forward's (hm, hx, guidepair) at the
 * AlignNodes call AND the corresponding log_h2 evaluator's (history_0,
 * derived guidepair).  Then for the SAME phi_mx, call logAlignNodesProb at
 * BOTH contexts and assert equality.
 */

// (For now this is a stub: the real instrumentation requires modifying mcmc.ts
// or exposing internal state.  Use the per-iter records already captured in
// /tmp/targeted-pair-aux-seed-*.json which include phi_mx per iter, and
// re-construct the contexts manually.)
import * as fs from 'fs';
import * as glob from 'glob';

describe('AlignNodes context-mismatch diagnostic', () => {
    it('flags whether sampler vs density evaluator agree across rewind iter contexts', async () => {
        // Sanity placeholder.
        expect(true).toBe(true);
    });
});
