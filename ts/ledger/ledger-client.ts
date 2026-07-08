/**
 * ledger-client.ts — host-agnostic client for the EvolBrew ledger server (doc/plans/ledger-server.md).
 * `fetch`-based, so it runs unchanged in the browser (the web app posts each epoch's block) and in Node 18+
 * (the CLI, tests).  Thin typed wrappers over the server routes; `fetchImpl` is injectable for testing.
 */
import { type SignedBlock, type KeyClaim, type BlockClaim, type PlatformFingerprint, type CodeProvenance, signBlock } from './block';
import type { LedgerIdentity } from './identity';
import type { ManifestInput } from './ledger-handlers';
import { gatherPlatform, kernelProvenance, type GpuAdapterInfo } from './platform';

export interface LedgerResponse<T = Record<string, unknown>> { status: number; body: T; }

export class LedgerClient {
    constructor(private readonly baseUrl: string, private readonly fetchImpl: typeof fetch = fetch) {}

    private async post<T>(path: string, body: unknown): Promise<LedgerResponse<T>> {
        const r = await this.fetchImpl(`${this.baseUrl}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
        return { status: r.status, body: (await r.json()) as T };
    }
    private async get<T>(path: string): Promise<LedgerResponse<T>> {
        const r = await this.fetchImpl(`${this.baseUrl}${path}`);
        return { status: r.status, body: (await r.json()) as T };
    }

    submitManifest(input: ManifestInput) { return this.post<{ ok: boolean; dataUrl?: string; boardUrl?: string; reason?: string }>('/manifest', input); }
    postBlock(block: SignedBlock) { return this.post<{ status: 'discovery' | 'confirmation' | 'rejected'; blockId?: string; reason?: string }>('/block', block); }
    postKeyClaim(claim: KeyClaim) { return this.post<{ ok: boolean; reason?: string }>('/keyclaim', claim); }
    getWork(manifestId: string) { return this.get('/work?manifestId=' + encodeURIComponent(manifestId)); }
    getLeaderboard() { return this.get<{ signerId: string; repCpu: number; repGpu: number }[]>('/leaderboard'); }
    getData(token: string) { return this.get('/data/' + token); }
    getBoard(token: string) { return this.get('/board/' + token); }

    /** Sign a block claim with the contributor identity and post it — the per-epoch ledger contribution.
     *  The main thread holds the key (localStorage); the worker only produces the unsigned {@link BlockClaim}.
     *  Pass `attest` to ride a signed provenance attestation alongside the block (blockId is unchanged). */
    signAndPostBlock(claim: BlockClaim, identity: LedgerIdentity, attest?: { code: CodeProvenance; platform: PlatformFingerprint }) {
        return this.postBlock(signBlock(identity, claim, attest));
    }

    /** Convenience: post the block WITH a provenance attestation auto-filled from {@link kernelProvenance} +
     *  {@link gatherPlatform} (pass a WebGPU `adapter.info` as `gpuInfo` when the run used the GPU).  The
     *  attestation is signed but does NOT enter the blockId, so concordance is preserved. */
    signAndPostAttestedBlock(claim: BlockClaim, identity: LedgerIdentity, gpuInfo?: GpuAdapterInfo) {
        return this.signAndPostBlock(claim, identity, { code: kernelProvenance(), platform: gatherPlatform(gpuInfo) });
    }
}
