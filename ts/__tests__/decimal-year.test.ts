/**
 * F3.5 — calendar-date ↔ decimal-year parsing (`ts/io/decimal-year.ts`).
 *
 * `--dates` / `--date-uncertainty` accept a bare decimal year (byte-identical to the historical
 * numeric-only behaviour) OR a `YYYY-MM-DD` / `YYYY-MM` / `YYYY` calendar string converted to a
 * decimal year under the convention `year + (dayOfYear−1)/daysInYear` (Jan 1 → year.0, leap-aware).
 */
import { describe, it, expect } from '@jest/globals';
import {
    parseSamplingDate,
    calendarToDecimalYear,
    parseDateOrNumber,
    instantDecimalYear,
    daysInYear,
    isLeapYear,
    dayOfYear,
} from '../io/decimal-year';

const ok = (r: { value: number } | { error: string }): number => {
    if ('error' in r) throw new Error(`unexpected error: ${r.error}`);
    return r.value;
};

describe('calendar helpers', () => {
    it('leap-year table', () => {
        expect(isLeapYear(2020)).toBe(true);   // divisible by 4, not 100
        expect(isLeapYear(2021)).toBe(false);
        expect(isLeapYear(1900)).toBe(false);  // divisible by 100, not 400
        expect(isLeapYear(2000)).toBe(true);   // divisible by 400
        expect(daysInYear(2020)).toBe(366);
        expect(daysInYear(2021)).toBe(365);
    });
    it('day-of-year (Jan 1 = 1; July 1 leap vs non-leap)', () => {
        expect(dayOfYear(2020, 1, 1)).toBe(1);
        expect(dayOfYear(2020, 7, 1)).toBe(183);   // leap: 31+29+31+30+31+30 = 182, +1
        expect(dayOfYear(2021, 7, 1)).toBe(182);   // non-leap: 31+28+31+30+31+30 = 181, +1
        expect(dayOfYear(2021, 12, 31)).toBe(365);
    });
});

describe('parseSamplingDate — calendar YYYY-MM-DD', () => {
    it('Jan 1 maps to the exact year start', () => {
        expect(ok(parseSamplingDate('2020-01-01'))).toBe(2020.0);
        expect(ok(parseSamplingDate('2021-01-01'))).toBe(2021.0);
    });
    it('mid-year maps to the fractional position (leap-aware)', () => {
        // 2020-07-01: day 183, (183−1)/366 = 182/366.
        expect(ok(parseSamplingDate('2020-07-01'))).toBeCloseTo(2020 + 182 / 366, 10);
        expect(ok(parseSamplingDate('2020-07-01'))).toBeCloseTo(2020.49727, 4);
        // 2021-07-01: day 182, (182−1)/365 = 181/365.
        expect(ok(parseSamplingDate('2021-07-01'))).toBeCloseTo(2021 + 181 / 365, 10);
        expect(ok(parseSamplingDate('2021-07-01'))).toBeCloseTo(2021.49589, 4);
    });
    it('matches instantDecimalYear directly', () => {
        expect(ok(parseSamplingDate('2019-03-15'))).toBe(instantDecimalYear(2019, 3, 15));
        expect(ok(parseSamplingDate('2020-12-31'))).toBe(instantDecimalYear(2020, 12, 31));
    });
    it('accepts 1- or 2-digit month/day', () => {
        expect(ok(parseSamplingDate('2020-3-5'))).toBe(instantDecimalYear(2020, 3, 5));
    });
});

describe('parseSamplingDate — coarse calendar midpoints (YYYY-MM, and calendarToDecimalYear YYYY)', () => {
    it('YYYY-MM is the midpoint of the month', () => {
        // July 2020: start = 2020 + 182/366, next = 2020 + 213/366; midpoint of the two.
        const start = 2020 + 182 / 366;
        const next = 2020 + 213 / 366;
        expect(ok(parseSamplingDate('2020-07'))).toBeCloseTo((start + next) / 2, 10);
    });
    it('December midpoint rolls into the next year', () => {
        const start = 2021 + 334 / 365;   // Dec 1 2021 (day 335) → (335−1)/365
        const next = 2022;                 // Jan 1 2022
        expect(ok(parseSamplingDate('2021-12'))).toBeCloseTo((start + next) / 2, 10);
    });
    it('a bare YYYY via parseSamplingDate is the DECIMAL year (byte-identical), not the midpoint', () => {
        expect(ok(parseSamplingDate('2020'))).toBe(2020.0);
    });
    it('calendarToDecimalYear treats a bare YYYY as the year midpoint', () => {
        expect(ok(calendarToDecimalYear('2020'))).toBe(2020.5);
        expect(ok(calendarToDecimalYear('2021'))).toBe(2021.5);
    });
});

describe('parseSamplingDate — decimal-year byte-identity', () => {
    it('a pure decimal year is unchanged (== parseFloat)', () => {
        for (const s of ['2003.5', '2007', '1999.123456', '0', '-5.25', '2020.0', '.5', '1e3']) {
            expect(ok(parseSamplingDate(s))).toBe(parseFloat(s));
        }
    });
    it('trims surrounding whitespace like the old numeric path', () => {
        expect(ok(parseSamplingDate('  2003.5 '))).toBe(2003.5);
    });
});

describe('parseSamplingDate — malformed', () => {
    it('rejects nonsense / out-of-range calendar components', () => {
        for (const bad of ['hello', '2020-13-01', '2020-02-30', '2021-02-29', '2020/07/01', '2020-00', '', '   ']) {
            const r = parseSamplingDate(bad);
            expect('error' in r).toBe(true);
        }
    });
    it('2020-02-29 IS valid (leap), 2021-02-29 is NOT', () => {
        expect(ok(parseSamplingDate('2020-02-29'))).toBe(instantDecimalYear(2020, 2, 29));
        expect('error' in parseSamplingDate('2021-02-29')).toBe(true);
    });
});

describe('parseDateOrNumber (the --date-uncertainty bound helper)', () => {
    it('returns the decimal year for a calendar bound and the number for a duration', () => {
        expect(parseDateOrNumber('2021-01-01')).toBe(2021.0);
        expect(parseDateOrNumber('0.5')).toBe(0.5);
        expect(parseDateOrNumber('2003.5')).toBe(2003.5);
    });
    it('returns NaN on malformed input (for Number.isFinite validation upstream)', () => {
        expect(Number.isNaN(parseDateOrNumber('nope'))).toBe(true);
        expect(Number.isNaN(parseDateOrNumber('2020-13'))).toBe(true);
    });
});
