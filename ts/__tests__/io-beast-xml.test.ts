/**
 * Tests for the BEAST XML reader (`ts/io/beast-xml.ts`) AND the BEAST2 →
 * EvolMoves converter (`ts/io/beast-import.ts`).
 *
 * The reader round-trips both the BEAST1 tutorial shape (<taxa>,
 * <alignment>, <newick>, top-level model fragments) AND the BEAST2 shape
 * (<data>/<sequence value=>, <trait traitname="date">, <distribution
 * spec="…">).  The converter maps a parsed XML onto an EvolMoves invocation
 * (alignment FASTA + dates/trait TSVs + CLI flags); it is validated against
 * the example library in `doc/examples/beast/`.
 */
import { describe, it, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { parseBeastXML, specLeaf, parseTraitSetValue } from '../io/beast-xml';
import { beastToEvolMoves, cliString, rowsToFasta, toStockholm, BeastConversion } from '../io/beast-import';
import { parseDateOrNumber } from '../io/decimal-year';

const EXAMPLE_DIR = path.join(__dirname, '..', '..', 'doc', 'examples', 'beast');

/** Load an example XML, convert it, return the conversion. */
function convertExample(name: string): BeastConversion {
    const xml = fs.readFileSync(path.join(EXAMPLE_DIR, name), 'utf8');
    return beastToEvolMoves(parseBeastXML(xml));
}

/** The set of long flags in a conversion (ignoring order + values). */
function flagSet(conv: BeastConversion): Set<string> {
    return new Set(conv.flags.map(f => f.flag));
}

/** The value of a specific flag (or undefined). */
function flagValue(conv: BeastConversion, flag: string): string | undefined {
    return conv.flags.find(f => f.flag === flag)?.value;
}

const PRIMATES_LIKE = `<?xml version="1.0"?>
<beast>
  <!-- A truncated BEAST primates tutorial. -->
  <taxa id="taxa">
    <taxon id="Human"/>
    <taxon id="Chimp"/>
    <taxon id="Gorilla">
      <date value="0.0"/>
    </taxon>
  </taxa>
  <alignment id="alignment" dataType="nucleotide">
    <sequence>
      <taxon idref="Human"/>
      ACGTACGT
    </sequence>
    <sequence>
      <taxon idref="Chimp"/>
      ACGTACGA
    </sequence>
    <sequence>
      <taxon idref="Gorilla"/>
      ACGAACGT
    </sequence>
  </alignment>
  <newick id="startingTree">((Human:0.05,Chimp:0.05):0.02,Gorilla:0.07);</newick>
  <HKYModel id="hky">
    <kappa>
      <parameter id="hky.kappa" value="2.0"/>
    </kappa>
    <frequencies>
      <frequencyModel dataType="nucleotide">
        <parameter id="hky.freqs" value="0.25 0.25 0.25 0.25"/>
      </frequencyModel>
    </frequencies>
  </HKYModel>
</beast>`;

describe('parseBeastXML', () => {
    it('reads taxa, alignment, starting tree, and HKY model from a primates-like fragment', async () => {
        const out = parseBeastXML(PRIMATES_LIKE);
        // Taxa
        expect(out.taxa.map(t => t.id)).toEqual(['Human', 'Chimp', 'Gorilla']);
        expect(out.taxa[2].date).toBeCloseTo(0.0);
        // Alignment
        expect(out.alignments.length).toBe(1);
        const aln = out.alignments[0];
        expect(aln.dataType).toBe('nucleotide');
        expect(aln.rows.get('Human')).toBe('ACGTACGT');
        expect(aln.rows.get('Chimp')).toBe('ACGTACGA');
        expect(aln.rows.get('Gorilla')).toBe('ACGAACGT');
        // Tree
        expect(out.newickTrees.length).toBe(1);
        expect(out.newickTrees[0]).toContain('Human');
        expect(out.newickTrees[0]).toContain('Gorilla');
        // Model
        expect(out.models.length).toBe(1);
        const m = out.models[0];
        expect(m.kind).toBe('hky');
        // Parameters under nested elements are namespaced as "<parentTag>/<id>".
        // Both shapes ('hky.kappa' directly + 'kappa/hky.kappa' via nesting) are
        // captured; the test checks the kappa value lands somewhere.
        const allKappa = Array.from(m.params.values()).flat();
        expect(allKappa).toContain(2.0);
        // Frequencies should also appear.
        const freqs = Array.from(m.params.entries())
            .find(([k]) => k.includes('freqs'));
        expect(freqs).toBeDefined();
        expect(freqs![1]).toEqual([0.25, 0.25, 0.25, 0.25]);
    });

    it('strips XML comments and processing instructions', async () => {
        const src = `<?xml version="1.0"?>
<beast>
  <!-- comment with <fake tag> and 1 < 2 -->
  <taxa id="x">
    <taxon id="A"/>
  </taxa>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.taxa.map(t => t.id)).toEqual(['A']);
    });

    it('decodes the standard XML entities in attribute values', async () => {
        const src = `<beast>
  <taxa id="x">
    <taxon id="A&amp;B"/>
  </taxa>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.taxa[0].id).toBe('A&B');
    });

    it('reads per-taxon <attr name= value=/> annotations (F1.6)', async () => {
        const src = `<beast>
  <taxa id="x">
    <taxon id="A">
      <date value="2003.5"/>
      <attr name="location" value="US"/>
      <attr name="host" value="bat"/>
    </taxon>
    <taxon id="B"/>
  </taxa>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.taxa[0].date).toBeCloseTo(2003.5);
        expect(out.taxa[0].attrs.get('location')).toBe('US');
        expect(out.taxa[0].attrs.get('host')).toBe('bat');
        // A taxon with no <attr> children still has an (empty) attrs map.
        expect(out.taxa[1].attrs.size).toBe(0);
    });
});

// ============================================================================
// BEAST2-shape parsing (the converter's input path)
// ============================================================================

describe('parseBeastXML — BEAST2 shape', () => {
    it('reads <data>/<sequence taxon= value=> alignments and declares taxa implicitly', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide">
    <sequence taxon="A" value="ACGTACGT"/>
    <sequence taxon="B" value="ACGTAAGT"/>
  </data>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.alignments.length).toBe(1);
        expect(out.alignments[0].rows.get('A')).toBe('ACGTACGT');
        expect(out.alignments[0].rows.get('B')).toBe('ACGTAAGT');
        // BEAST2 declares taxa implicitly via the sequences (no <taxa> block).
        expect(out.taxa.map(t => t.id).sort()).toEqual(['A', 'B']);
        // A <data idref=...> reference (no sequences) must NOT create an alignment.
    });

    it('does not create an alignment from a <data idref=...> reference', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide">
    <sequence taxon="A" value="ACGT"/>
  </data>
  <run><distribution data="@aln"><data idref="aln"/></distribution></run>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.alignments.length).toBe(1);
    });

    it('reads a <trait traitname="date"> TraitSet into per-taxon dates', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide">
    <sequence taxon="X" value="ACGT"/>
    <sequence taxon="Y" value="ACGA"/>
  </data>
  <trait id="dt" traitname="date" value="X=2011.5,Y=2012.0"/>
</beast>`;
        const out = parseBeastXML(src);
        const byId = new Map(out.taxa.map(t => [t.id, t] as const));
        expect(byId.get('X')!.date).toBeCloseTo(2011.5);
        expect(byId.get('Y')!.date).toBeCloseTo(2012.0);
    });

    // Issue #42 — calendar dates must be converted, never truncated to the integer year.
    describe('calendar / directional tip dates (issue #42)', () => {
        const traitXml = (attrs: string, value: string) => `<beast version="2.6">
  <data id="aln" dataType="nucleotide">
    <sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/>
  </data>
  <tree id="Tree" spec="Tree"><trait id="dateTrait" spec="TraitSet" ${attrs} value="${value}"/></tree>
</beast>`;
        const dates = (src: string) => new Map(parseBeastXML(src).taxa.map(t => [t.id, t.date] as const));

        it('ISO TraitSet dates use the --dates calendar conversion (not parseFloat truncation)', () => {
            const d = dates(traitXml('traitname="date"', 'A=2011-05-03,B=2012-06'));
            expect(d.get('A')).toBeCloseTo(parseDateOrNumber('2011-05-03'), 12);
            expect(d.get('A')).toBeGreaterThan(2011.3);            // not 2011
            expect(d.get('B')).toBeCloseTo(parseDateOrNumber('2012-06'), 12);
        });
        it('the issue repro writes non-integer decimal years to dates.tsv', () => {
            const conv = beastToEvolMoves(parseBeastXML(traitXml('traitname="date"',
                'A=2011-05-03,B=2012-06-15')));
            expect(conv.datesTSV).not.toMatch(/^A\t2011$/m);
            expect(conv.datesTSV).toContain(`A\t${parseDateOrNumber('2011-05-03')}`);
        });
        it('honours a TraitSet dateFormat', () => {
            const d = dates(traitXml('traitname="date" dateFormat="dd/MM/yyyy"', 'A=03/05/2011,B=15/06/2012'));
            expect(d.get('A')).toBeCloseTo(parseDateOrNumber('2011-05-03'), 12);
            expect(d.get('B')).toBeCloseTo(parseDateOrNumber('2012-06-15'), 12);
            const n = dates(traitXml('traitname="date" dateFormat="d MMM yyyy"', 'A=3 May 2011,B=15 Jun 2012'));
            expect(n.get('A')).toBeCloseTo(parseDateOrNumber('2011-05-03'), 12);
        });
        it('numeric dates with a (BEAUti-default) dateFormat stay numeric', () => {
            const d = dates(traitXml('traitname="date" dateFormat="dd/M/yyyy"', 'A=2011.5,B=2012'));
            expect(d.get('A')).toBe(2011.5);
            expect(d.get('B')).toBe(2012);
        });
        it('date-backward ages are negated (relative ages preserved), with a warning', () => {
            const src = traitXml('traitname="date-backward"', 'A=0,B=2.5');
            const d = dates(src);
            expect(d.get('A')).toBeCloseTo(0, 12);
            expect(d.get('B')).toBe(-2.5);                          // older tip ⇒ earlier date
            const conv = beastToEvolMoves(parseBeastXML(src));
            expect(conv.warnings.join('\n')).toMatch(/BACKWARD/);
        });
        it('BEAST1 <date units direction> is honoured', () => {
            const src = `<beast><taxa id="taxa">
  <taxon id="A"><date value="12" direction="backwards" units="months"/></taxon>
  <taxon id="B"><date value="0" direction="backwards" units="years"/></taxon>
</taxa></beast>`;
            const d = dates(src);
            expect(d.get('A')).toBeCloseTo(-1, 12);
            expect(d.get('B')).toBeCloseTo(0, 12);
        });
        it('unparseable / contradictory dates throw instead of truncating', () => {
            expect(() => parseBeastXML(traitXml('traitname="date"', 'A=2011-13-03,B=2012'))).toThrow(/cannot parse date/);
            expect(() => parseBeastXML(traitXml('traitname="date"', 'A=May 2011,B=2012'))).toThrow(/cannot parse date/);
            expect(() => parseBeastXML(traitXml('traitname="date-backward"', 'A=2011-05-03,B=1'))).toThrow(/backward/);
            expect(() => parseBeastXML(traitXml('traitname="date" dateFormat="dd/MM/yyyy"', 'A=3.5.2011,B=2012-01-01'))).toThrow(/does not match dateFormat/);
            expect(() => parseBeastXML(traitXml('traitname="date" units="weeks"', 'A=1,B=2'))).toThrow(/units/);
        });
    });

    it('reads a non-date <trait> TraitSet into per-taxon attrs', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide"><sequence taxon="X" value="ACGT"/></data>
  <trait id="loc" traitname="location" value="X=UK"/>
</beast>`;
        const out = parseBeastXML(src);
        expect(out.taxa[0].attrs.get('location')).toBe('UK');
    });

    it('specLeaf extracts the final dotted class name, lower-cased', () => {
        expect(specLeaf('beast.evolution.substitutionmodel.GTR')).toBe('gtr');
        expect(specLeaf('YuleModel')).toBe('yulemodel');
        expect(specLeaf(undefined)).toBe('');
    });

    it('parseTraitSetValue splits A=x,B=y into a map', () => {
        const m = parseTraitSetValue('A=1.0, B=2.0 , C=3.0,');
        expect(m.get('A')).toBe('1.0');
        expect(m.get('B')).toBe('2.0');
        expect(m.get('C')).toBe('3.0');
        expect(m.size).toBe(3);
    });
});

// ============================================================================
// Converter — example library (doc/examples/beast/*.xml)
// ============================================================================

describe('beastToEvolMoves — example library', () => {
    it('(a) constant coalescent + strict clock + HKY → --time-tree --gtr', () => {
        const conv = convertExample('a-constant-coalescent-hky.xml');
        expect(flagSet(conv).has('--time-tree')).toBe(true);
        expect(flagSet(conv).has('--gtr')).toBe(true);         // HKY → GTR superset
        expect(conv.datesTSV).toBeUndefined();                 // contemporaneous
        expect(conv.dataType).toBe('nucleotide');
        expect(conv.taxa).toEqual(['Human', 'Chimp', 'Gorilla', 'Orang']);
    });

    it('(b) exponential-growth coalescent → --growth-coalescent-exp + --dates', () => {
        const conv = convertExample('b-exponential-growth-coalescent.xml');
        expect(flagSet(conv).has('--growth-coalescent-exp')).toBe(true);
        expect(flagSet(conv).has('--gtr')).toBe(true);
        expect(flagSet(conv).has('--dates')).toBe(true);
        // Dates round-trip from the TraitSet.
        expect(conv.datesTSV).toContain('seqA\t2015');
        expect(conv.datesTSV).toContain('seqD\t2018');
    });

    it('(c) BDSKY serial epi → --bdsky --bdsky-intervals 3 + --dates', () => {
        const conv = convertExample('c-bdsky-serial-epi.xml');
        expect(flagSet(conv).has('--bdsky')).toBe(true);
        expect(flagValue(conv, '--bdsky-intervals')).toBe('3');   // reproductiveNumber dimension
        expect(flagSet(conv).has('--dates')).toBe(true);
        expect(conv.datesTSV).toContain('iso1\t2020.1');
    });

    it('(d) Yule + relaxed clock → --yule (UCLN via --time-tree)', () => {
        const conv = convertExample('d-yule-relaxed-clock.xml');
        expect(flagSet(conv).has('--yule')).toBe(true);
        expect(flagSet(conv).has('--gtr')).toBe(true);
        // UCLN relaxed clock is the Mode-2 default; --yule already implies --time-tree.
        expect(conv.warnings.join(' ')).toMatch(/UCRelaxedClock|UCLN/i);
    });

    it('(e) GTR+Γ+I → --gtr --gamma 4 --invariable', () => {
        const conv = convertExample('e-gtr-gamma-invariant.xml');
        expect(flagSet(conv).has('--gtr')).toBe(true);
        expect(flagValue(conv, '--gamma')).toBe('4');
        expect(flagSet(conv).has('--invariable')).toBe(true);
    });

    it('(f) codon GY94 dN/dS → --sample-gy-omega', () => {
        const conv = convertExample('f-codon-gy94-dnds.xml');
        expect(conv.dataType).toBe('codon');
        expect(flagSet(conv).has('--sample-gy-omega')).toBe(true);
        // GY94 owns the substitution factor, so --gtr must NOT be emitted.
        expect(flagSet(conv).has('--gtr')).toBe(false);
    });

    it('(g) dated-tip constant coalescent → --time-tree + --dates', () => {
        const conv = convertExample('g-dated-tip-coalescent.xml');
        expect(flagSet(conv).has('--time-tree')).toBe(true);
        expect(flagSet(conv).has('--dates')).toBe(true);
        expect(conv.datesTSV).toContain('s2001\t2001');
    });

    it('(h) Mascot structured coalescent → --masco --masco-deme-data', () => {
        const conv = convertExample('h-mascot-structured-coalescent.xml');
        expect(flagSet(conv).has('--masco')).toBe(true);
        expect(flagSet(conv).has('--masco-deme-data')).toBe(true);
        expect(conv.traitName).toBe('location');
        expect(conv.traitTSV).toContain('tipUK1\tUK');
        expect(conv.traitTSV).toContain('tipUSA1\tUSA');
    });

    it('(i) calibrated Yule (MRCAPrior, lognormal, offset 6) → --yule --calibrate', () => {
        const conv = convertExample('i-calibrated-yule-mrca.xml');
        expect(flagSet(conv).has('--yule')).toBe(true);
        const cal = flagValue(conv, '--calibrate');
        expect(cal).toBeDefined();
        expect(cal).toContain('Human,Chimp,Gorilla');
        expect(cal).toContain('lognormal:1.5,0.4');
        expect(cal).toContain(':6');   // offset (hard minimum age)
    });

    it('(j) constant coalescent + STRICT clock → --strict-clock (NOT the default UCLN relaxed clock)', () => {
        const conv = convertExample('j-strict-clock-gtr.xml');
        expect(flagSet(conv).has('--strict-clock')).toBe(true);
        expect(flagSet(conv).has('--time-tree')).toBe(true);
        expect(flagSet(conv).has('--gtr')).toBe(true);
        // The warning names the model and the exact match (no longer the misleading "--time-tree suffices").
        expect(conv.warnings.join(' ')).toMatch(/StrictClockModel → --strict-clock/);
    });

    it('(k) codon branch-SITE model → --branch-site-omega with the RESOLVED foreground clade', () => {
        const conv = convertExample('k-branch-site-omega.xml');
        expect(conv.dataType).toBe('codon');
        expect(flagSet(conv).has('--branch-site-omega')).toBe(true);
        // Foreground clade resolved from the nested taxonset to actual leaf names.
        expect(flagValue(conv, '--branch-site-omega')).toBe('geneA,geneB');
        // Branch-SITE owns the substitution factor ⇒ the M0 --sample-gy-omega is dropped.
        expect(flagSet(conv).has('--sample-gy-omega')).toBe(false);
        // NOT the two-ratio branch model.
        expect(flagSet(conv).has('--branch-omega')).toBe(false);
    });

    it('(l) codon TWO-RATIO branch model → --branch-omega (foreground resolved by @id reference)', () => {
        const conv = convertExample('l-branch-omega-tworatio.xml');
        expect(flagSet(conv).has('--branch-omega')).toBe(true);
        expect(flagValue(conv, '--branch-omega')).toBe('geneA,geneB');
        // The per-site branch-SITE model must NOT be chosen for a plain two-ratio spec.
        expect(flagSet(conv).has('--branch-site-omega')).toBe(false);
        expect(flagSet(conv).has('--sample-gy-omega')).toBe(false);
    });

    it('every example produces a fixed-alignment warning (EvolMoves co-samples the MSA, BEAST does not)', () => {
        for (const name of fs.readdirSync(EXAMPLE_DIR).filter(f => f.endsWith('.xml'))) {
            const conv = convertExample(name);
            expect(conv.warnings.some(w => /co-samples|fixed-alignment/i.test(w))).toBe(true);
        }
    });

    it('every example round-trips its alignment to non-empty FASTA', () => {
        for (const name of fs.readdirSync(EXAMPLE_DIR).filter(f => f.endsWith('.xml'))) {
            const conv = convertExample(name);
            expect(conv.alignmentFasta.length).toBeGreaterThan(0);
            // FASTA header count == taxon count.
            const headers = conv.alignmentFasta.split('\n').filter(l => l.startsWith('>'));
            expect(headers.length).toBe(conv.taxa.length);
        }
    });
});

// ============================================================================
// Converter — unsupported-construct handling (never silently drop)
// ============================================================================

describe('beastToEvolMoves — unsupported constructs', () => {
    it('maps BDMM / multi-type birth-death to --bdmm (now shipped)', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide"><sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/></data>
  <tree id="Tree"/>
  <run><distribution spec="bdmmprime.distribution.BirthDeathMigrationDistribution" tree="@Tree"/>
       <distribution spec="TreeLikelihood" data="@aln" tree="@Tree"><siteModel spec="SiteModel"><substModel spec="GTR"/></siteModel></distribution></run>
</beast>`;
        const conv = beastToEvolMoves(parseBeastXML(src));
        expect(flagSet(conv).has('--bdmm')).toBe(true);   // multi-type birth-death, now shipped
        // and it warns that per-leaf types come from --bdmm-deme-data.
        expect(conv.warnings.some(w => /--bdmm-deme-data/.test(w))).toBe(true);
    });

    it('flags a Bayesian Skyline (non-parametric) population as unsupported', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide"><sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/></data>
  <tree id="Tree"/>
  <run><distribution spec="BayesianSkyline" tree="@Tree"/>
       <distribution spec="TreeLikelihood" data="@aln" tree="@Tree"><siteModel spec="SiteModel"><substModel spec="JC69"/></siteModel></distribution></run>
</beast>`;
        const conv = beastToEvolMoves(parseBeastXML(src));
        expect(conv.unsupported.some(u => /skyline/i.test(u.construct))).toBe(true);
        expect(flagSet(conv).has('--time-tree')).toBe(true);   // constant-Ne fallback
    });

    it('flags an uncorrelated-exponential relaxed clock (UCED) as unsupported', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide"><sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/></data>
  <tree id="Tree"/>
  <run><distribution spec="YuleModel" tree="@Tree"/>
       <distribution spec="TreeLikelihood" data="@aln" tree="@Tree">
         <siteModel spec="SiteModel"><substModel spec="GTR"/></siteModel>
         <branchRateModel spec="beast.evolution.branchratemodel.UCRelaxedClockModelExponential" tree="@Tree"/>
       </distribution></run>
</beast>`;
        const conv = beastToEvolMoves(parseBeastXML(src));
        expect(conv.unsupported.some(u => /exponential relaxed|UCED/i.test(u.construct))).toBe(true);
    });
});

// ============================================================================
// Converter — output helpers
// ============================================================================

describe('beast-import output helpers', () => {
    it('rowsToFasta renders taxon→sequence as FASTA', () => {
        const rows = new Map([['A', 'ACGT'], ['B', 'ACGA']]);
        expect(rowsToFasta(rows)).toBe('>A\nACGT\n>B\nACGA\n');
    });

    it('toStockholm embeds rows + a #=GF NH tree', () => {
        const rows = new Map([['A', 'AC-GT'], ['B', 'ACAGT']]);
        const stk = toStockholm(rows, '((A:0.1,B:0.2):0.05)');
        expect(stk).toContain('# STOCKHOLM 1.0');
        expect(stk).toContain('#=GF NH ((A:0.1,B:0.2):0.05);');
        expect(stk).toContain('A\tAC-GT');
        expect(stk).toContain('//');
    });

    it('cliString assembles an evolmoves mcmc command from the flags', () => {
        const conv = convertExample('e-gtr-gamma-invariant.xml');
        const cli = cliString(conv, { input: 'in.sto', model: 'm.json', output: 'out.sto' });
        expect(cli.startsWith('evolmoves mcmc -i in.sto -m m.json -o out.sto')).toBe(true);
        expect(cli).toContain('--gtr');
        expect(cli).toContain('--gamma 4');
        expect(cli).toContain('--invariable');
    });
});
