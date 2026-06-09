import * as fs from 'fs';
import * as path from 'path';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';

describe('PairwiseAlignment', () => {
  let testData: any;

  beforeAll(() => {
    const testFile = path.join(__dirname, '__data__/pairalign_test_data.json');
    testData = JSON.parse(fs.readFileSync(testFile, 'utf8'));
  });

  test('Valid alignments should initialize correctly', async () => {
    const { alignment, Lx, Ly } = testData.valid_case;
    const pa = new PairwiseAlignment(alignment, Lx, Ly);
    expect(pa.size()).toBe(alignment.length);
  });

  test('get_nth should return correct pair', async () => {
    const { alignment, Lx, Ly } = testData.valid_case;
    const pa = new PairwiseAlignment(alignment, Lx, Ly);
    expect(pa.get_nth(1)).toEqual(alignment[0]);
  });

  test('get_y_for_x and get_x_for_y should work correctly', async () => {
    const { alignment, Lx, Ly } = testData.valid_case;
    const pa = new PairwiseAlignment(alignment, Lx, Ly);
    alignment.forEach(([x, y]: [number, number]) => {
      expect(pa.get_y_for_x(x)).toBe(y);
      expect(pa.get_x_for_y(y)).toBe(x);
    });
  });

  test('Insert should maintain order and uniqueness', async () => {
    const { alignment, Lx, Ly } = testData.insert_case;
    const pa = new PairwiseAlignment(alignment, Lx, Ly);
    expect(() => pa.insert([2, 3])).not.toThrow();
    expect(() => pa.insert([2, 4])).toThrow(); // Invalid insert (y clash)
    expect(() => pa.insert([6, 2])).toThrow(); // Invalid insert (order violation)
  });

  test('Transpose should swap x and y values', async () => {
    const { alignment, Lx, Ly } = testData.valid_case;
    const pa = new PairwiseAlignment(alignment, Lx, Ly);
    const transposed = pa.transpose();
    expect(transposed).toEqual(new PairwiseAlignment(alignment.map(([x, y]: [number, number]) => [y, x]), Ly, Lx));
  });

  test('Composition should align transitive pairs correctly', async () => {
    const { xy_alignment, yz_alignment, xz_alignment, Lx, Ly, Lz } = testData.composition_case;
    const xy = new PairwiseAlignment(xy_alignment, Lx, Ly);
    const yz = new PairwiseAlignment(yz_alignment, Ly, Lz);
    const xz = xy.compose(yz);
    expect(xz).toEqual(new PairwiseAlignment(xz_alignment, Lx, Lz)); // Expected result
  });
});

describe('PairwiseAlignmentMap', () => {
  test('get() returns correct orientation', async () => {
    const pa = new PairwiseAlignment([[1, 2], [2, 3]], 3, 3);
    const map = new PairwiseAlignmentMap();
    map.set(1, 2, pa);
    // m < n: should return as is
    expect(map.get(1, 2)).toEqual(pa);
    // m > n: should return transpose
    const trans = pa.transpose();
    expect(map.get(2, 1)).toEqual(trans);
  });

  test('get() returns undefined for missing branch', async () => {
    const map = new PairwiseAlignmentMap();
    expect(map.get(1, 2)).toBeUndefined();
  });
});
