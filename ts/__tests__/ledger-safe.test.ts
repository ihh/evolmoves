/**
 * checkLedgerSafeManifest + the client's post pre-flight.
 *
 * A safe (reproducible) manifest passes; a manifest carrying a deliberately-active non-ledger-safe
 * option (e.g. --gpu) is refused with the offending key named — and the client DECLINES to post it
 * (returns a local `rejected`, never throws, never hits the network).
 */
import { checkLedgerSafeManifest, ledgerSafeOptionKeys } from '../ledger/ledger-safe';
import { buildManifestOptions } from '../evolbrew/manifest-builder';
import { LedgerClient } from '../ledger/ledger-client';
import { generateIdentity } from '../ledger/identity';
import type { BlockClaim } from '../ledger/block';

const mkClaim = (): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: 'aa'.repeat(32), prevStateHash: '00'.repeat(32),
    seedIn: '01', steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64',
});

describe('checkLedgerSafeManifest', () => {
    it('a reproducible manifest (defaults + model/seed) passes', () => {
        const opts = buildManifestOptions(
            { activePlugins: [], inputPath: '/x.sto', optionValues: { seed: '7', iterations: '5000' } },
            [],
        );
        const res = checkLedgerSafeManifest(opts);
        expect(res.ok).toBe(true);
        expect(res.offending).toEqual([]);
    });

    it('an actively-set non-safe option is offending, named by key', () => {
        expect(checkLedgerSafeManifest({ gpu: true, seed: 42 })).toEqual({ ok: false, offending: ['gpu'] });
        expect(checkLedgerSafeManifest({ verbose: true })).toEqual({ ok: false, offending: ['verbose'] });
        expect(checkLedgerSafeManifest({ trace: '/tmp/out.tsv' })).toEqual({ ok: false, offending: ['trace'] });
        // a non-default numeric on a diagnostic option offends; a boolean false / default does not
        expect(checkLedgerSafeManifest({ diagnosticInterval: 25 })).toEqual({ ok: false, offending: ['diagnosticInterval'] });
    });

    it('options at their default / inactive value never offend (manifests carry every option)', () => {
        // The manifest builder emits every mcmc option — booleans as false, others at their default.
        expect(checkLedgerSafeManifest({ gpu: false, quiet: false, verbose: false })).toEqual({ ok: true, offending: [] });
        expect(checkLedgerSafeManifest({ diagnosticInterval: 50, chains: 2, thinning: 10 })).toEqual({ ok: true, offending: [] });
    });

    it('every safe key at any value is fine; unknown keys are ignored', () => {
        const safe = ledgerSafeOptionKeys();
        expect(safe.has('gtr')).toBe(true);
        expect(checkLedgerSafeManifest({ gtr: true, someUnknownKey: true }).ok).toBe(true);
    });

    it('reports ALL offending keys together', () => {
        const res = checkLedgerSafeManifest({ gpu: true, verbose: true, seed: 42 });
        expect(res.ok).toBe(false);
        expect(res.offending.sort()).toEqual(['gpu', 'verbose']);
    });
});

describe('LedgerClient ledger-safe pre-flight', () => {
    it('DECLINES to post an unsafe manifest: warns, returns rejected, never touches the network', async () => {
        let fetchCalls = 0;
        const fetchImpl = (async () => { fetchCalls++; return new Response('{}'); }) as unknown as typeof fetch;
        const warnings: string[] = [];
        const client = new LedgerClient('http://unused', fetchImpl, (m) => warnings.push(m));

        const res = await client.signAndPostBlock(mkClaim(), generateIdentity(), undefined, { gpu: true });
        expect(res.body.status).toBe('rejected');
        expect(res.body.reason).toMatch(/gpu/);
        expect(res.body.reason).toMatch(/not ledger-safe/);
        expect(fetchCalls).toBe(0);               // never posted
        expect(warnings).toHaveLength(1);
        expect(warnings[0]).toMatch(/gpu/);
    });

    it('a safe manifest (or no manifestOptions) posts as normal', async () => {
        let fetchCalls = 0;
        const fetchImpl = (async () => {
            fetchCalls++;
            return new Response(JSON.stringify({ status: 'discovery' }), { status: 200 });
        }) as unknown as typeof fetch;
        const client = new LedgerClient('http://unused', fetchImpl, () => {});

        // safe manifest → posts
        const safe = await client.signAndPostBlock(mkClaim(), generateIdentity(), undefined, { gtr: true, seed: 42 });
        expect(safe.body.status).toBe('discovery');
        // no manifestOptions → pre-flight off, posts (back-compat with existing callers)
        const nocheck = await client.signAndPostBlock(mkClaim(), generateIdentity());
        expect(nocheck.body.status).toBe('discovery');
        expect(fetchCalls).toBe(2);
    });
});
