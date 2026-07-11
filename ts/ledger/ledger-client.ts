/**
 * ledger-client.ts — host-agnostic client for the EvolBrew ledger server (doc/archive/ledger-server.md).
 * `fetch`-based, so it runs unchanged in the browser (the web app posts each epoch's block) and in Node 18+
 * (the CLI, tests).  Thin typed wrappers over the server routes; `fetchImpl` is injectable for testing.
 */
import { type SignedBlock, type KeyClaim, type BlockClaim, type PlatformFingerprint, type CodeProvenance, signBlock, blockId } from './block';
import { solveProofOfWork } from './antispam';
import type { LedgerIdentity } from './identity';
import type { RankRow } from './rank';
import type { ManifestInput } from './ledger-handlers';
import { gatherPlatform, kernelProvenance, type GpuAdapterInfo } from './platform';
import { checkLedgerSafeManifest, tierForcingWarning, nonBindingWarning } from './ledger-safe';
import { activePluginProvenance, activePluginIdsFromOptions } from './plugin-provenance';

export interface LedgerResponse<T = Record<string, unknown>> { status: number; body: T; }

type PostBlockBody = { status: 'discovery' | 'confirmation' | 'rejected'; blockId?: string; reason?: string };

export class LedgerClient {
    /** @param warn where the courtesy manifest-role warning / refusal is surfaced (defaults to `console.warn`). */
    constructor(
        private readonly baseUrl: string,
        private readonly fetchImpl: typeof fetch = fetch,
        private readonly warn: (msg: string) => void = (m) => console.warn(m),
    ) {}

    private async post<T>(path: string, body: unknown): Promise<LedgerResponse<T>> {
        const r = await this.fetchImpl(`${this.baseUrl}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
        return { status: r.status, body: (await r.json()) as T };
    }
    private async get<T>(path: string): Promise<LedgerResponse<T>> {
        const r = await this.fetchImpl(`${this.baseUrl}${path}`);
        return { status: r.status, body: (await r.json()) as T };
    }

    submitManifest(input: ManifestInput) { return this.post<{ ok: boolean; dataUrl?: string; boardUrl?: string; reason?: string }>('/manifest', input); }
    postBlock(block: SignedBlock) { return this.post<PostBlockBody>('/block', block); }
    postKeyClaim(claim: KeyClaim) { return this.post<{ ok: boolean; reason?: string }>('/keyclaim', claim); }
    getWork(manifestId: string) { return this.get('/work?manifestId=' + encodeURIComponent(manifestId)); }
    getLeaderboard() { return this.get<{ signerId: string; repCpu: number; repGpu: number }[]>('/leaderboard'); }
    getRankboard() { return this.get<RankRow[]>('/rankboard'); }
    getRank(signer: string) { return this.get<RankRow>('/rank?signer=' + encodeURIComponent(signer)); }
    getData(token: string) { return this.get('/data/' + token); }
    getBoard(token: string) { return this.get('/board/' + token); }

    /** CLIENT-SIDE courtesy pre-flight on `manifestOptions` (a posted manifest declares WHAT the result is,
     *  not HOW to compute it).  Returns a local refusal (status 0, `rejected`) WITHOUT posting when a
     *  deliberately-active TIER-FORCING option is present (an unenforceable / uncheckable backend choice) —
     *  so the volunteer doesn't burn compute on blocks nobody can independently confirm.  A deliberately-active
     *  NON-BINDING field only earns a warning; the block is still posted (returns `null`).  Returns `null` when
     *  there is nothing to act on (no options supplied, or all binding).  See {@link checkLedgerSafeManifest}.
     *  This is purely client-side — the server stays reproducibility-agnostic (concordance is the arbiter). */
    private ledgerSafePreflight(manifestOptions?: Record<string, unknown>): LedgerResponse<PostBlockBody> | null {
        if (!manifestOptions) return null;
        const { ok, tierForcing, nonBinding } = checkLedgerSafeManifest(manifestOptions);
        if (!ok) {                                     // tier-forcing present ⇒ DECLINE to post entirely
            const reason = tierForcingWarning(tierForcing);
            this.warn(reason);
            return { status: 0, body: { status: 'rejected', reason } };
        }
        if (nonBinding.length > 0) this.warn(nonBindingWarning(nonBinding));   // WARN and proceed
        return null;
    }

    /** Sign a block claim with the contributor identity and post it — the per-epoch ledger contribution.
     *  The main thread holds the key (localStorage); the worker only produces the unsigned {@link BlockClaim}.
     *  Pass `attest` to ride a signed provenance attestation alongside the block (blockId is unchanged).
     *  Pass the run's `manifestOptions` to enable the manifest-role pre-flight (see {@link ledgerSafePreflight});
     *  omit it to post unconditionally (the pre-flight is off, back-compatible with existing callers). */
    signAndPostBlock(
        claim: BlockClaim,
        identity: LedgerIdentity,
        attest?: { code: CodeProvenance; platform: PlatformFingerprint },
        manifestOptions?: Record<string, unknown>,
        powBits = 0,
    ) {
        const refusal = this.ledgerSafePreflight(manifestOptions);
        if (refusal) return Promise.resolve(refusal);
        const signed = signBlock(identity, claim, attest);
        // Attach an anti-spam PoW nonce when the server requires one (bound to blockId+signer; rides alongside
        // the block, not in the id or the signature — see `./antispam`).  0 ⇒ off (nothing to solve).
        if (powBits > 0) signed.powNonce = solveProofOfWork(blockId(claim), signed.signer, powBits);
        return this.postBlock(signed);
    }

    /** Convenience: post the block WITH a provenance attestation auto-filled from {@link kernelProvenance} +
     *  {@link gatherPlatform} (pass a WebGPU `adapter.info` as `gpuInfo` when the run used the GPU).  The
     *  attestation is signed but does NOT enter the blockId, so concordance is preserved.  `manifestOptions`
     *  (if supplied) drives the same manifest-role pre-flight as {@link signAndPostBlock} AND populates
     *  `code.plugins` with the BUILT-IN plugins the run turned on (inferred from the manifest via
     *  {@link activePluginIdsFromOptions} → {@link activePluginProvenance}).  `plugins` is left UNSET when no
     *  plugin is active (no empty array — the common case stays clean + the canonicalization stable).  This
     *  composes with `kernelProvenance()` (whose static hash/version/commit/dirty are untouched). */
    signAndPostAttestedBlock(claim: BlockClaim, identity: LedgerIdentity, gpuInfo?: GpuAdapterInfo, manifestOptions?: Record<string, unknown>) {
        const code = kernelProvenance();
        if (manifestOptions) {
            const plugins = activePluginProvenance(activePluginIdsFromOptions(manifestOptions));
            if (plugins.length > 0) code.plugins = plugins;   // omit entirely when empty (stable canonicalization)
        }
        return this.signAndPostBlock(claim, identity, { code, platform: gatherPlatform(gpuInfo) }, manifestOptions);
    }
}
