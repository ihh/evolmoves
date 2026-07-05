import {
  StockholmAnnotations,
  encodeStockholmAnnotationLines,
  decodeStockholmAnnotations,
} from '../io/stockholm-annotations';
import { BuildMSA, historyToStockholm, parseStockholm, parseTreeAndMSA, History } from '../history';
import { leafAnnotationsFromStockholmGS } from '../leaf-annotations';
import { Alphabet } from '../sequence';
import { Node } from '../tree';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];

/** A 4-column protein alignment: `historyToStockholm` builds a 4-wide MSA. */
function fourColumnHistory(): History {
  const { history } = parseTreeAndMSA(
    '(a:0.1,b:0.3)c;',
    new Map([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**']]),
    proteinAlphabet,
  );
  return history;
}

describe('stockholm-annotations codec', () => {
  describe('encode → decode round-trip per grain', () => {
    it('#=GF (per-file) round-trips', () => {
      const ann: StockholmAnnotations = { gf: new Map([['logL', '-42.5'], ['ID', 'PF00001']]) };
      const lines = encodeStockholmAnnotationLines(ann);
      expect(lines).toEqual(['#=GF logL -42.5', '#=GF ID PF00001']);
      const decoded = decodeStockholmAnnotations(lines.join('\n'));
      expect(decoded.gf).toEqual(ann.gf);
      expect(decoded.gc).toBeUndefined();
      expect(decoded.gs).toBeUndefined();
      expect(decoded.gr).toBeUndefined();
    });

    it('#=GF preserves multi-word (free-text) values', () => {
      const ann: StockholmAnnotations = { gf: new Map([['DE', 'a long free-text description']]) };
      const decoded = decodeStockholmAnnotations(encodeStockholmAnnotationLines(ann).join('\n'));
      expect(decoded.gf!.get('DE')).toBe('a long free-text description');
    });

    it('#=GC (per-column) round-trips', () => {
      const ann: StockholmAnnotations = { gc: new Map([['SS_cons', '.<>.'], ['RF', 'xxxx']]) };
      const lines = encodeStockholmAnnotationLines(ann, 4);
      expect(lines).toEqual(['#=GC SS_cons .<>.', '#=GC RF xxxx']);
      const decoded = decodeStockholmAnnotations(lines.join('\n'));
      expect(decoded.gc).toEqual(ann.gc);
    });

    it('#=GS (per-sequence / per-node) round-trips', () => {
      const ann: StockholmAnnotations = {
        gs: new Map([
          ['a', new Map([['DE', 'taxon a'], ['AC', 'Q123']])],
          ['b', new Map([['DE', 'taxon b']])],
        ]),
      };
      const lines = encodeStockholmAnnotationLines(ann);
      expect(lines).toEqual([
        '#=GS a DE taxon a',
        '#=GS a AC Q123',
        '#=GS b DE taxon b',
      ]);
      const decoded = decodeStockholmAnnotations(lines.join('\n'));
      expect(decoded.gs).toEqual(ann.gs);
    });

    it('#=GR (per-residue = per-(node,column)) round-trips', () => {
      const ann: StockholmAnnotations = {
        gr: new Map([
          ['a', new Map([['PP', '9876'], ['SS', 'HHHH']])],
          ['b', new Map([['PP', '5432']])],
        ]),
      };
      const lines = encodeStockholmAnnotationLines(ann, 4);
      expect(lines).toEqual([
        '#=GR a PP 9876',
        '#=GR a SS HHHH',
        '#=GR b PP 5432',
      ]);
      const decoded = decodeStockholmAnnotations(lines.join('\n'));
      expect(decoded.gr).toEqual(ann.gr);
    });

    it('all four grains together round-trip', () => {
      const ann: StockholmAnnotations = {
        gf: new Map([['logL', '-1.0']]),
        gc: new Map([['SS_cons', '<..>']]),
        gs: new Map([['a', new Map([['DE', 'desc a']])]]),
        gr: new Map([['a', new Map([['PP', '9999']])]]),
      };
      const decoded = decodeStockholmAnnotations(encodeStockholmAnnotationLines(ann, 4).join('\n'));
      expect(decoded.gf).toEqual(ann.gf);
      expect(decoded.gc).toEqual(ann.gc);
      expect(decoded.gs).toEqual(ann.gs);
      expect(decoded.gr).toEqual(ann.gr);
    });

    it('empty bundle encodes to zero lines and decodes to an empty bundle', () => {
      expect(encodeStockholmAnnotationLines({})).toEqual([]);
      expect(decodeStockholmAnnotations('')).toEqual({});
    });
  });

  describe('#=GC / #=GR aligned-string width validation', () => {
    it('accepts strings of exactly columnCount characters', () => {
      expect(() => encodeStockholmAnnotationLines({ gc: new Map([['x', 'abcd']]) }, 4)).not.toThrow();
      expect(() => encodeStockholmAnnotationLines({ gr: new Map([['a', new Map([['x', 'abcd']])]]) }, 4)).not.toThrow();
    });

    it('throws on a #=GC width mismatch', () => {
      expect(() => encodeStockholmAnnotationLines({ gc: new Map([['x', 'abc']]) }, 4))
        .toThrow(/width 3 but the alignment has 4 column/);
    });

    it('throws on a #=GR width mismatch', () => {
      expect(() => encodeStockholmAnnotationLines({ gr: new Map([['a', new Map([['x', 'abcde']])]]) }, 4))
        .toThrow(/width 5 but the alignment has 4 column/);
    });

    it('skips width validation when columnCount is omitted', () => {
      expect(() => encodeStockholmAnnotationLines({ gc: new Map([['x', 'abc']]) })).not.toThrow();
    });
  });

  describe('token / value validation', () => {
    it('rejects a whitespace-bearing feature name', () => {
      expect(() => encodeStockholmAnnotationLines({ gf: new Map([['bad name', 'v']]) }))
        .toThrow(/whitespace-free token/);
    });

    it('rejects a whitespace-bearing #=GC aligned-string', () => {
      expect(() => encodeStockholmAnnotationLines({ gc: new Map([['x', 'ab cd']]) }))
        .toThrow(/whitespace-free token/);
    });

    it('rejects a newline in a #=GF value', () => {
      expect(() => encodeStockholmAnnotationLines({ gf: new Map([['x', 'line1\nline2']]) }))
        .toThrow(/must not contain a newline/);
    });
  });

  describe('reserved NH tree feature', () => {
    it('encode rejects a gf entry keyed NH', () => {
      expect(() => encodeStockholmAnnotationLines({ gf: new Map([['NH', '(a,b);']]) }))
        .toThrow(/reserved for the Newick tree/);
    });

    it('decode does NOT capture the #=GF NH tree line as an annotation', () => {
      const text = '#=GF NH (a:0.1,b:0.3)c;\n#=GF logL -3.0\n';
      const decoded = decodeStockholmAnnotations(text);
      expect(decoded.gf!.has('NH')).toBe(false);
      expect(decoded.gf!.get('logL')).toBe('-3.0');
    });
  });

  describe('repeated-key concatenation (interleaved / wrapped blocks)', () => {
    it('concatenates repeated #=GC column-string fragments in file order', () => {
      const text = '#=GC SS_cons <<..\n#=GC SS_cons ..>>\n';
      expect(decodeStockholmAnnotations(text).gc!.get('SS_cons')).toBe('<<....>>');
    });

    it('space-joins repeated #=GF free-text fragments in file order', () => {
      const text = '#=GF CC first part\n#=GF CC second part\n';
      expect(decodeStockholmAnnotations(text).gf!.get('CC')).toBe('first part second part');
    });
  });
});

describe('historyToStockholm annotation wiring', () => {
  it('emits #=GC / #=GR lines with width == MSA column count, and they round-trip', () => {
    const history = fourColumnHistory();
    const width = BuildMSA(history).length;
    expect(width).toBe(4);
    const ann: StockholmAnnotations = {
      gc: new Map([['SS_cons', '.<>.']]),
      gr: new Map([['a', new Map([['PP', '9876']])]]),
    };
    const out = historyToStockholm(history, proteinAlphabet, '-', '*', [], ann);
    expect(out).toContain('\n#=GC SS_cons .<>.\n');
    expect(out).toContain('\n#=GR a PP 9876\n');
    // The #=GC / #=GR aligned-strings match the sequence-row width (4 columns).
    for (const line of out.split('\n')) {
      const m = line.match(/^#=G[CR]\s+(?:\S+\s+)?\S+\s+(\S+)$/);
      if (m) expect(m[1].length).toBe(width);
    }
    // Round-trip the emitted markup back out.
    const decoded = decodeStockholmAnnotations(out);
    expect(decoded.gc!.get('SS_cons')).toBe('.<>.');
    expect(decoded.gr!.get('a')!.get('PP')).toBe('9876');
  });

  it('emits header #=GF / #=GS lines from annotations', () => {
    const history = fourColumnHistory();
    const ann: StockholmAnnotations = {
      gf: new Map([['AC', 'PF9']]),
      gs: new Map([['a', new Map([['DE', 'taxon a']])]]),
    };
    const out = historyToStockholm(history, proteinAlphabet, '-', '*', [], ann);
    expect(out).toContain('\n#=GF AC PF9\n');
    expect(out).toContain('\n#=GS a DE taxon a\n');
    const decoded = decodeStockholmAnnotations(out);
    expect(decoded.gf!.get('AC')).toBe('PF9');
    expect(decoded.gs!.get('a')!.get('DE')).toBe('taxon a');
  });

  it('throws when a #=GC / #=GR aligned-string does not match the MSA width', () => {
    const history = fourColumnHistory();
    const ann: StockholmAnnotations = { gc: new Map([['SS_cons', '.<>']]) }; // width 3, MSA is 4
    expect(() => historyToStockholm(history, proteinAlphabet, '-', '*', [], ann))
      .toThrow(/one character per column/);
  });

  it('still emits legacy extraGF #=GF lines (the GF path)', () => {
    const history = fourColumnHistory();
    const out = historyToStockholm(history, proteinAlphabet, '-', '*', [['logL', '-42.5']]);
    expect(out).toContain('\n#=GF logL -42.5\n');
  });

  it('is byte-identical to the no-annotation output when annotations are omitted or empty', () => {
    const history = fourColumnHistory();
    const base = historyToStockholm(history, proteinAlphabet);
    expect(historyToStockholm(history, proteinAlphabet, '-', '*', [], undefined)).toBe(base);
    expect(historyToStockholm(history, proteinAlphabet, '-', '*', [], {})).toBe(base);
  });
});

describe('parseStockholm ignores annotation markup on input', () => {
  it('does not throw and still parses the tree when all four grains are present', () => {
    const text = [
      '# STOCKHOLM 1.0',
      '#=GF NH (a:0.1,b:0.3)c;',
      '#=GF logL -3.0',
      '#=GS a DE taxon a',
      'a acds',
      'b a-ds',
      'c *-**',
      '#=GR a PP 9876',
      '#=GC SS_cons .<>.',
      '//',
    ].join('\n');
    const { history } = parseStockholm(text, proteinAlphabet);
    // Tree parsed: leaves a, b are present and internal c exists.
    expect(history.nodeName.nameToNode.get('a')).toBeDefined();
    expect(history.nodeName.nameToNode.get('b')).toBeDefined();
    expect(history.nodeName.nameToNode.get('c')).toBeDefined();
    // The annotation rows were NOT mistaken for sequence rows.
    expect(history.nodeName.nameToNode.has('#=GR')).toBe(false);
    expect(history.nodeName.nameToNode.has('#=GC')).toBe(false);
  });
});

describe('leafAnnotationsFromStockholmGS is unchanged by this codec', () => {
  it('decodes #=GS into the F1.6 per-leaf map as before', () => {
    const text = [
      '#=GF NH (a:0.1,b:0.3)c;',
      '#=GS a location North America',
      '#=GS b location Europe',
      'a acds',
      'b a-ds',
    ].join('\n');
    const nameToNode = new Map<string, Node>([['a', 0], ['b', 1], ['c', 2]]);
    const leafNodes = new Set<Node>([0, 1]);
    const out = leafAnnotationsFromStockholmGS(text, nameToNode, leafNodes);
    expect(out.get('location')!.get(0)).toBe('North America');
    expect(out.get('location')!.get(1)).toBe('Europe');
  });
});
