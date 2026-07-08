/**
 * checkLedgerSafeManifest + the client's post pre-flight.
 *
 * A binding-only manifest posts silently.  A manifest carrying a deliberately-active NON-BINDING field
 * warns but still posts.  A manifest carrying a deliberately-active TIER-FORCING option (--gpu) is
 * DECLINED — the client returns a local `rejected` with the offending key named, never touching the
 * network.  A posted manifest declares WHAT the result is, not HOW to compute it.
 */
import { checkLedgerSafeManifest, bindingOptionKeys } from '../ledger/ledger-safe';
import { buildManifestOptions } from '../evolbrew/manifest-builder';
import { LedgerClient } from '../ledger/ledger-client';
import { generateIdentity } from '../ledger/identity';
import type { BlockClaim } from '../ledger/block';

const mkClaim = (): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: 'aa'.repeat(32), prevStateHash: '00'.repeat(32),
    seedIn: '01', steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64',
});

describe('checkLedgerSafeManifest', () => {
    it('a binding-only manifest (defaults + model/seed) is ok with nothing flagged', () => {
        const opts = buildManifestOptions(
            { activePlugins: [], inputPath: '/x.sto', optionValues: { seed: '7', iterations: '5000' } },
            [],
        );
        const res = checkLedgerSafeManifest(opts);
        expect(res).toEqual({ ok: true, tierForcing: [], nonBinding: [] });
    });

    it('an active tier-forcing option (gpu) makes it not-ok, named in tierForcing', () => {
        expect(checkLedgerSafeManifest({ gpu: true, seed: 42 }))
            .toEqual({ ok: false, tierForcing: ['gpu'], nonBinding: [] });
    });

    it('active non-binding fields are ok (still postable) but reported in nonBinding', () => {
        expect(checkLedgerSafeManifest({ verbose: true })).toEqual({ ok: true, tierForcing: [], nonBinding: ['verbose'] });
        expect(checkLedgerSafeManifest({ trace: '/tmp/out.tsv' })).toEqual({ ok: true, tierForcing: [], nonBinding: ['trace'] });
        // a non-default numeric on a non-binding option is reported; a boolean false / default is not
        expect(checkLedgerSafeManifest({ diagnosticInterval: 25 })).toEqual({ ok: true, tierForcing: [], nonBinding: ['diagnosticInterval'] });
    });

    it('options at their default / inactive value are never flagged (manifests carry every option)', () => {
        // The manifest builder emits every mcmc option — booleans as false, others at their default.
        expect(checkLedgerSafeManifest({ gpu: false, quiet: false, verbose: false })).toEqual({ ok: true, tierForcing: [], nonBinding: [] });
        expect(checkLedgerSafeManifest({ diagnosticInterval: 50, chains: 2, thinning: 10 })).toEqual({ ok: true, tierForcing: [], nonBinding: [] });
    });

    it('every binding key at any value is fine; unknown keys are ignored', () => {
        const binding = bindingOptionKeys();
        expect(binding.has('gtr')).toBe(true);
        const res = checkLedgerSafeManifest({ gtr: true, someUnknownKey: true });
        expect(res).toEqual({ ok: true, tierForcing: [], nonBinding: [] });
    });

    it('tier-forcing and non-binding are reported together; tier-forcing drives not-ok', () => {
        const res = checkLedgerSafeManifest({ gpu: true, verbose: true, seed: 42 });
        expect(res.ok).toBe(false);
        expect(res.tierForcing).toEqual(['gpu']);
        expect(res.nonBinding).toEqual(['verbose']);
    });
});

describe('LedgerClient manifest-role pre-flight', () => {
    it('DECLINES to post a tier-forcing manifest: warns, returns rejected, never touches the network', async () => {
        let fetchCalls = 0;
        const fetchImpl = (async () => { fetchCalls++; return new Response('{}'); }) as unknown as typeof fetch;
        const warnings: string[] = [];
        const client = new LedgerClient('http://unused', fetchImpl, (m) => warnings.push(m));

        const res = await client.signAndPostBlock(mkClaim(), generateIdentity(), undefined, { gpu: true });
        expect(res.body.status).toBe('rejected');
        expect(res.body.reason).toMatch(/gpu/);
        expect(res.body.reason).toMatch(/Refusing to post/);
        expect(fetchCalls).toBe(0);               // never posted
        expect(warnings).toHaveLength(1);
        expect(warnings[0]).toMatch(/gpu/);
    });

    it('WARNS but still posts a manifest with an active non-binding field', async () => {
        let fetchCalls = 0;
        const fetchImpl = (async () => {
            fetchCalls++;
            return new Response(JSON.stringify({ status: 'discovery' }), { status: 200 });
        }) as unknown as typeof fetch;
        const warnings: string[] = [];
        const client = new LedgerClient('http://unused', fetchImpl, (m) => warnings.push(m));

        const res = await client.signAndPostBlock(mkClaim(), generateIdentity(), undefined, { verbose: true, seed: 42 });
        expect(res.body.status).toBe('discovery');
        expect(fetchCalls).toBe(1);
        expect(warnings).toHaveLength(1);
        expect(warnings[0]).toMatch(/non-binding/);
        expect(warnings[0]).toMatch(/verbose/);
    });

    it('a binding-only manifest (or no manifestOptions) posts silently', async () => {
        let fetchCalls = 0;
        const fetchImpl = (async () => {
            fetchCalls++;
            return new Response(JSON.stringify({ status: 'discovery' }), { status: 200 });
        }) as unknown as typeof fetch;
        const warnings: string[] = [];
        const client = new LedgerClient('http://unused', fetchImpl, (m) => warnings.push(m));

        // binding-only manifest → posts, no warning
        const safe = await client.signAndPostBlock(mkClaim(), generateIdentity(), undefined, { gtr: true, seed: 42 });
        expect(safe.body.status).toBe('discovery');
        // no manifestOptions → pre-flight off, posts (back-compat with existing callers)
        const nocheck = await client.signAndPostBlock(mkClaim(), generateIdentity());
        expect(nocheck.body.status).toBe('discovery');
        expect(fetchCalls).toBe(2);
        expect(warnings).toHaveLength(0);
    });
});
