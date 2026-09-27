/** CLI-only early policy: information requests need no compute backend. This
 * import precedes the compute graph so detmath does not eagerly probe WASM.
 * Parse with Commander's own option grammar: a required value such as `-o --help`
 * is a filename, not a help request. No actions or compute imports run here. */
import { Command, CommanderError } from 'commander';
import { OPTION_SPECS } from '../options-spec';
import { setBackend } from '../backend-policy';

const entry = process.argv[1] ?? '';
if (/[\\/]evolmoves\.(ts|js|mjs|cjs)$/.test(entry) || entry.endsWith('evolmoves')) {
    const probe = new Command().exitOverride().configureOutput({ writeOut: () => {}, writeErr: () => {} });
    probe.version('informational-probe');
    for (const name of new Set(OPTION_SPECS.map((s) => s.command))) {
        const cmd = probe.command(name);
        for (const spec of OPTION_SPECS.filter((s) => s.command === name)) cmd.option(spec.cliFlag);
    }
    probe.command('launch').argument('<manifest>');
    probe.command('import').argument('<xml>').option('-o, --out <dir>').option('-q, --quiet');
    try { probe.parse(process.argv); }
    catch (e) {
        if (e instanceof CommanderError && ['commander.helpDisplayed', 'commander.help', 'commander.version'].includes(e.code)) {
            setBackend('ts');
        }
        // The real parser below reports invalid invocations with its full help and validations.
    }
}
