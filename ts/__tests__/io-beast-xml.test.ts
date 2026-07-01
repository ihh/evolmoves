/**
 * Tests for the minimal BEAST XML reader (`ts/io/beast-xml.ts`).
 *
 * The reader's contract is to round-trip the BEAST tutorial primates
 * example shape: <taxa>, <alignment>, optional <newick>, and the
 * top-level substitution-model fragments.
 */
import { describe, it, expect } from '@jest/globals';
import { parseBeastXML } from '../io/beast-xml';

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
