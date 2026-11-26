/**
 * `launch <manifest>` — the native binary reads a TS-written run-manifest, reconstructs the mcmc
 * invocation (overrides vs the N5 options-spec defaults → synthetic argv), and replays it through the
 * SAME mcmc handler, bit-identically to a direct `mcmc` run with those flags.
 *
 * GATE SCOPE: native `launch <m>` == native `mcmc <reconstructed flags>` byte-for-byte — launch's
 * actual responsibility (faithful manifest-read + override-reconstruction + replay).  This also
 * exercises cross-tier manifest reading (the manifest is written by the TS CLI; the native binary
 * parses its full 210-key `options` object + N5 defaults to recover the overrides).
 *
 * NOT asserted here: native launch == *TS* launch byte-for-byte.  That requires native mcmc == TS CLI
 * mcmc, which is the capstone (I4) — the native binary does not yet reproduce the TS input-pipeline
 * preprocessing (Mode-1 degree-2 root suppression / reroot / warm-start), so even a direct base-TKF92
 * run diverges native-vs-TS.  `launch` sits correctly on top of whatever the native mcmc run path does;
 * when I4 lands, native launch == TS launch follows for free.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function native(args: string[]) {
  return spawnSync(NATIVE, ['--reproducible', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function ts(args: string[]) {
  return spawnSync('npx', ['tsx', CLI, ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `launch-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const DNA = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.1,B:0.1)X:0.1,(C:0.1,D:0.1)Y:0.2)R;',
  'A ACGTACGT', 'B ACGTTCGT', 'C ACGAACGT', 'D TCGTACGT', '//', '',
].join('\n');

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('native launch == native mcmc (faithful manifest replay)', () => {
  test('replay of a TS-written manifest == a direct native mcmc run with the reconstructed flags', () => {
    const input = tmp('in', DNA);
    const manifest = tmp('manifest', '');
    const tsOut = tmp('tsout', '');       // the TS run that writes the manifest (output unused here)
    const launchOut = tmp('launchout', ''); // native launch writes here (== manifest.outputs)
    const directOut = tmp('directout', '');
    try {
      // 1. TS mcmc --manifest writes a manifest with WIRED overrides (gtr, gamma, iterations, a non-default seed).
      const w = ts(['mcmc', '-i', input, '--gtr', '--gamma', '4', '-n', '50', '-s', '7', '-o', tsOut, '--manifest', manifest]);
      expect(w.status).toBe(0);
      expect(fs.existsSync(manifest)).toBe(true);
      // Repoint the manifest's output at launchOut so launch doesn't clobber tsOut.
      const m = JSON.parse(fs.readFileSync(manifest, 'utf-8'));
      m.outputs.outputAbsPath = launchOut;
      fs.writeFileSync(manifest, JSON.stringify(m));

      // 2. native launch <manifest>  → launchOut.
      const l = native(['launch', manifest]);
      expect(l.status).toBe(0);

      // 3. native mcmc with the flags launch reconstructs from the overrides (seed 7 is a non-default
      //    override ⇒ emitted; iterations force-emitted; gtr/gamma overrides).  jc69 default model.
      const d = native(['mcmc', '-i', input, '--gtr', '--gamma', '4', '--iterations', '50', '--seed', '7', '-o', directOut]);
      expect(d.status).toBe(0);

      // launch's replay is byte-identical to the direct native run.
      expect(fs.readFileSync(launchOut, 'utf-8')).toBe(fs.readFileSync(directOut, 'utf-8'));
    } finally {
      for (const p of [input, manifest, tsOut, launchOut, directOut]) { try { fs.unlinkSync(p); } catch { /* */ } }
    }
  }, 120000);

  test('missing manifest → exit 1, clean message', () => {
    const r = native(['launch', '/no/such/manifest.json']);
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('manifest');
  }, 60000);

  test('a manifest option that is NOT an mcmc option is REFUSED, with the reference\'s own message', () => {
    // ★ RE-POINTED TWICE, and the second re-pointing is the interesting one.
    //
    // (1) 2026-10-28 (owner-composition sweep): it originally asserted `build_mcmc_argv`'s "not yet
    //     supported" REFUSAL via `traceDashboard`; that flag became DEFINED, so launch legitimately
    //     emits it and the refusal moved downstream to the mcmc handler.  It was re-pointed to assert
    //     the OTHER half — that a key which is not an mcmc option at all (`json`) is **SKIPPED, not
    //     emitted, and the replay proceeds**.
    //
    // (2) ⛔ **2026-11-25: that contract was UNFAITHFUL, and this test was pinning the gap.**  The
    //     reference refuses such a manifest — `ts/cli/evolmoves.ts:444-451`, whose own comment reads
    //     *"#159: reject option keys the `mcmc` command does not register, so a stale / hand-authored
    //     manifest can't silently no-op a misspelled flag"*.  ✔ MEASURED on this test's EXACT manifest:
    //     TS exit 1, native (before the fix) exit 0.  So "skipped and the replay still runs" described
    //     a native-only permissiveness, and a manifest with `sampleIndell` would have run WITHOUT the
    //     sampler while reporting success.
    //
    // ★ What it pins now is strictly stronger than either version: the two tiers refuse the SAME
    //   manifest with the SAME message.  (This test's old fixture also omitted `command` entirely, so
    //   it is refused on that first — which is itself the reference's order, and is asserted below.)
    const input = tmp('in', DNA);
    const mk = (extra: Record<string, unknown>) => tmp('manifest', JSON.stringify({
      manifestVersion: 1,
      command: 'mcmc',
      options: { iterations: '50', seed: '42', ...extra },
      inputs: { inputAbsPath: input, modelAbsPath: null },
      outputs: { outputAbsPath: tmp('o', ''), traceAbsPath: null },
    }));
    // `json` is an option of OTHER subcommands and TS `mcmc` has no `--json` either, so it is
    // unregistered on both tiers — the same key the previous version of this test used.
    const unregistered = mk({ json: true });
    // A one-letter typo on a real sampler flag: the shape #159 exists for.
    const misspelled = mk({ sampleIndell: true });
    // The CONTROL: the same manifest with the key CORRECTLY spelled must still replay.
    const correct = mk({ sampleIndel: true });
    try {
      for (const m of [unregistered, misspelled]) {
        const n = native(['launch', m]);
        expect(n.status).toBe(1);
        expect(n.stderr ?? '').toContain('not registered on the `mcmc` command');
        // ★ Cross-tier: the reference refuses it too, for the same reason.  Pinned on BOTH tiers in
        //   the same test so that if TS ever relaxed this, the gate breaks rather than the native
        //   silently becoming the stricter one.
        const t = ts(['launch', m]);
        expect(t.status).not.toBe(0);
        expect(t.stderr ?? '').toContain('not registered on the `mcmc` command');
      }
      // ⛔ NON-VACUITY: a registered key must NOT be refused, or the assertions above would pass with
      //    the check rejecting everything.
      const ok = native(['launch', correct]);
      expect(ok.stderr ?? '').not.toContain('not registered on the `mcmc` command');
      expect(ok.status).toBe(0);
    } finally {
      try { fs.unlinkSync(input); } catch { /* */ }
      for (const m of [unregistered, misspelled, correct]) {
        try { fs.unlinkSync(m); } catch { /* */ }
      }
    }
  }, 180000);

  test('the manifest ENVELOPE is refused the way the reference refuses it, message for message', () => {
    // ★ NEW 2026-11-25.  The native `launch` had NONE of the reference's six `readManifest`
    // validations, so four manifest shapes it refuses by name ran natively with exit 0 — and the worst
    // of them reached the CHECKPOINT WRITER: ✔ MEASURED, a manifest declaring
    // `command: "consensus-tree"` and carrying `options.checkpoint` ran an MCMC and wrote a 15.6 kB
    // resumable snapshot, stderr empty.  (`launch` re-dispatches through the mcmc handler and
    // `manifest_option_flags` does not exclude `checkpoint`/`resume`, both of which are
    // `command: "mcmc"` spec entries.)
    //
    // Each case asserts the NATIVE message and the REFERENCE message are the same string, which is
    // what makes this a faithfulness gate rather than a refusal-exists gate.
    const input = tmp('in', DNA);
    const base = {
      manifestVersion: 1,
      command: 'mcmc',
      options: { iterations: '5', seed: '42' },
      inputs: { inputAbsPath: input, modelAbsPath: null },
      outputs: { outputAbsPath: tmp('o', ''), traceAbsPath: null },
    };
    const cases: Array<[string, unknown, string]> = [
      ['a FUTURE manifestVersion', { ...base, manifestVersion: 999 }, 'manifestVersion=999, expected 1'],
      ['an ABSENT manifestVersion', (() => { const m: Record<string, unknown> = { ...base }; delete m.manifestVersion; return m; })(), 'manifestVersion=undefined, expected 1'],
      // ★ the one that reached the snapshot writer
      ['a DIFFERENT command', { ...base, command: 'consensus-tree' }, "command='consensus-tree', only 'mcmc' supported"],
      ['an ABSENT command', (() => { const m: Record<string, unknown> = { ...base }; delete m.command; return m; })(), "command='undefined'"],
      // `options` as an ARRAY: natively this RAN with every option silently ignored.
      ['options as an array', { ...base, options: [] }, "required field 'options' must be an object"],
    ];
    const files: string[] = [input];
    try {
      for (const [label, body, needle] of cases) {
        const m = tmp('manifest', JSON.stringify(body));
        files.push(m);
        const n = native(['launch', m]);
        expect(n.status).toBe(1);
        expect(n.stderr ?? '').toContain(needle);
        const t = ts(['launch', m]);
        expect(t.status).not.toBe(0);
        // The same needle on BOTH tiers — the messages were ported verbatim precisely so this
        // assertion can be the same string for each.
        if (!(t.stderr ?? '').includes(needle)) {
          throw new Error(`${label}: the reference's message does not contain ${JSON.stringify(needle)}:\n${t.stderr}`);
        }
      }
      // ⛔ NON-VACUITY: the unperturbed envelope must still launch.
      const okm = tmp('manifest', JSON.stringify(base));
      files.push(okm);
      expect(native(['launch', okm]).status).toBe(0);
    } finally {
      for (const f of files) { try { fs.unlinkSync(f); } catch { /* */ } }
    }
  }, 300000);
});
