/**
 * F3.5 — calendar-date ↔ decimal-year parsing for tip dates.
 *
 * `--dates` / `--date-uncertainty` historically accepted a bare NUMERIC decimal year only
 * (e.g. `2003.5`).  This module additionally accepts the common CALENDAR date strings
 * `YYYY-MM-DD`, `YYYY-MM`, `YYYY`, converting each to a decimal year, while keeping a bare
 * decimal-year value BYTE-IDENTICAL to the historical `parseFloat` behaviour (a bare number
 * stays a number; see {@link parseSamplingDate}).
 *
 * Convention (chosen so `YYYY-01-01` maps to `<year>.0` exactly):
 *
 *     decimal(y, m, d) = y + (dayOfYear(y,m,d) − 1) / daysInYear(y)
 *
 * i.e. Jan 1 00:00 is the START of the year (`2020-01-01 → 2020.0`), and a within-year date
 * maps to its fractional position, LEAP-AWARE (2020 has 366 days, 2021 has 365).  Coarser
 * calendar forms map to the MIDPOINT of the interval they denote:
 *   - `YYYY-MM`  → the middle of that month (halfway between the 1st of the month and the 1st
 *                  of the following month);
 *   - `YYYY`     → the middle of that year (`<year> + 0.5`).
 *
 * Worked values under this convention:
 *   2020-01-01 → 2020.0            (start of the year, exact)
 *   2020-07-01 → 2020 + 182/366 ≈ 2020.49727   (leap year)
 *   2021-07-01 → 2021 + 181/365 ≈ 2021.49589   (non-leap year)
 *   2020-07    → midpoint of July 2020 ≈ 2020.53962
 *   2020       → 2020.5
 *
 * DISAMBIGUATION of a bare 4-digit token: {@link parseSamplingDate} tests the DECIMAL-YEAR
 * pattern FIRST, so a hyphen-free `2020` is read as the decimal year `2020.0` (byte-identical
 * to the old numeric-only path), NOT as the year-granularity midpoint.  To get the YYYY
 * midpoint interpretation, call {@link calendarToDecimalYear} (or write `2020-01`..`2020-12`).
 * This module has NO imports (browser-safe) and uses only elementary arithmetic (no
 * transcendentals), so it is bundle- and det-math-neutral.
 */

/** True iff `year` is a Gregorian leap year. */
export function isLeapYear(year: number): boolean {
    return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}

/** Number of days in `year` (365 or 366). */
export function daysInYear(year: number): number {
    return isLeapYear(year) ? 366 : 365;
}

/** Number of days in month `m` (1–12) of `year`. */
export function daysInMonth(year: number, m: number): number {
    const table = [31, isLeapYear(year) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    return table[m - 1];
}

/** 1-based day-of-year for `(year, m, d)` (Jan 1 → 1).  Assumes valid m/d. */
export function dayOfYear(year: number, m: number, d: number): number {
    let doy = d;
    for (let mm = 1; mm < m; mm++) doy += daysInMonth(year, mm);
    return doy;
}

/** The decimal year of the START instant of day `(year, m, d)`:
 *  `year + (dayOfYear − 1) / daysInYear` (so `year-01-01 → year.0`). */
export function instantDecimalYear(year: number, m: number, d: number): number {
    return year + (dayOfYear(year, m, d) - 1) / daysInYear(year);
}

/**
 * Convert validated calendar components to a decimal year (see the module header for the
 * convention).  `month`/`day` undefined ⇒ the coarser (year / month) MIDPOINT.
 * Returns `{ value }` or `{ error }` (out-of-range month/day).
 */
function calendarComponentsToDecimal(
    year: number, month?: number, day?: number,
): { value: number } | { error: string } {
    if (month !== undefined && (month < 1 || month > 12)) {
        return { error: `month ${month} out of range 1–12` };
    }
    if (day !== undefined) {
        const dim = daysInMonth(year, month!);
        if (day < 1 || day > dim) return { error: `day ${day} out of range 1–${dim} for ${year}-${month}` };
        return { value: instantDecimalYear(year, month!, day) };
    }
    if (month !== undefined) {
        // Midpoint of the month = halfway between the 1st of this month and the 1st of the next.
        const start = instantDecimalYear(year, month, 1);
        const nextStart = month === 12 ? year + 1 : instantDecimalYear(year, month + 1, 1);
        return { value: (start + nextStart) / 2 };
    }
    // Midpoint of the year.
    return { value: year + 0.5 };
}

const CALENDAR_RE = /^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?$/;
// A JS finite-number literal (optional sign, decimal point, exponent) — the decimal-year form.
const DECIMAL_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

/**
 * Parse a calendar date string `YYYY[-MM[-DD]]` to a decimal year.  ALWAYS interprets the input
 * as a calendar date (so a bare `YYYY` becomes the year MIDPOINT `year + 0.5`); use
 * {@link parseSamplingDate} for the tip-date path where a bare number must stay a decimal year.
 * Returns `{ value }` or `{ error }`.
 */
export function calendarToDecimalYear(raw: string): { value: number } | { error: string } {
    const s = raw.trim();
    const m = CALENDAR_RE.exec(s);
    if (m === null) return { error: `'${raw}' is not a YYYY[-MM[-DD]] calendar date` };
    const year = parseInt(m[1], 10);
    const month = m[2] !== undefined ? parseInt(m[2], 10) : undefined;
    const day = m[3] !== undefined ? parseInt(m[3], 10) : undefined;
    return calendarComponentsToDecimal(year, month, day);
}

/**
 * Parse ONE tip-date field to a decimal year.  A bare decimal-year value (e.g. `2003.5`, or the
 * integer `2020` → `2020.0`) is returned via `parseFloat` unchanged (BYTE-IDENTICAL to the
 * historical numeric-only behaviour); otherwise a `YYYY-MM-DD` / `YYYY-MM` calendar string is
 * converted to a decimal year (leap-aware; see the module header).  A hyphen-free 4-digit token
 * is the decimal year, never the YYYY midpoint (disambiguation note in the header).  Returns
 * `{ value }` or `{ error }` for a malformed field (the caller decides fatal vs. collected).
 */
export function parseSamplingDate(raw: string): { value: number } | { error: string } {
    const s = raw.trim();
    if (s === '') return { error: 'empty date' };
    // Bare decimal year first ⇒ a plain number (incl. a 4-digit integer) is byte-identical.
    if (DECIMAL_RE.test(s)) {
        const n = parseFloat(s);
        if (Number.isNaN(n)) return { error: `'${raw}' is not a number` };
        return { value: n };
    }
    if (CALENDAR_RE.test(s)) return calendarToDecimalYear(s);
    return { error: `'${raw}' is neither a decimal year nor a YYYY[-MM[-DD]] calendar date` };
}

/**
 * Convenience for callers that validate via `Number.isFinite` (e.g. the `--date-uncertainty`
 * bound parser): {@link parseSamplingDate} but returning the decimal year, or `NaN` on any error.
 */
export function parseDateOrNumber(raw: string): number {
    const r = parseSamplingDate(raw);
    return 'value' in r ? r.value : NaN;
}
