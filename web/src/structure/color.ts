/**
 * color.ts — PURE per-residue colour for the 3-D structure, using the SAME confidence ramp
 * ({@link supportColor}) the MSA support track uses, so the alignment column and the painted residue read
 * identically.  The NGL colormaker (in StructureViewer) calls {@link residueColorInt} for each atom's
 * residue number; residues the alignment does not cover get `defaultColorInt` (a neutral grey).
 */
import { supportColor, rgbToInt } from '../panels/msa-palette';

/** Neutral grey (0xA0A0A0) for structure residues with no mapped per-site value (uncovered / gapped). */
export const UNMAPPED_RESIDUE_COLOR = 0xa0a0a0;

/** The 0xRRGGBB colour for a structure residue number, from the residue→value map + the shared ramp. */
export function residueColorInt(
    byResidue: Map<number, number>,
    resno: number,
    defaultColorInt = UNMAPPED_RESIDUE_COLOR,
): number {
    const v = byResidue.get(resno);
    if (v === undefined || !Number.isFinite(v)) return defaultColorInt;
    return rgbToInt(supportColor(v));
}
