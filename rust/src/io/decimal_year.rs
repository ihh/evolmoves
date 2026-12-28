//! Calendar-date ↔ decimal-year parsing for tip dates — native I/O layer (rust-port §I5 / task #71).
//!
//! A FAITHFUL port of `ts/io/decimal-year.ts`: `parse_sampling_date` accepts a bare decimal year
//! (`2003.5`, `2020`) BYTE-IDENTICALLY to JS `parseFloat`, or a `YYYY[-MM[-DD]]` calendar string
//! converted leap-aware via `decimal(y,m,d) = y + (dayOfYear−1)/daysInYear` (coarser forms → interval
//! midpoint).  The decimal form is tested FIRST, so a hyphen-free `2020` is the decimal year `2020.0`,
//! not the YYYY midpoint.  All arithmetic is elementary IEEE (no transcendentals) ⇒ bit-identical.
//!
//! The two TS regexes are hand-rolled (no `regex` dependency): `DECIMAL_RE`
//! `^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$` and `CALENDAR_RE` `^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?$`.

/// `Ok(value)` or `Err(message)` — mirrors the TS `{ value } | { error }`.
pub type DateResult = Result<f64, String>;

/// True iff `year` is a Gregorian leap year.
pub fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Number of days in `year` (365 or 366).
pub fn days_in_year(year: i64) -> i64 {
    if is_leap_year(year) { 366 } else { 365 }
}

/// Number of days in month `m` (1–12) of `year`.
pub fn days_in_month(year: i64, m: i64) -> i64 {
    let feb = if is_leap_year(year) { 29 } else { 28 };
    let table = [31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    table[(m - 1) as usize]
}

/// 1-based day-of-year for `(year, m, d)` (Jan 1 → 1).  Assumes valid m/d.
pub fn day_of_year(year: i64, m: i64, d: i64) -> i64 {
    let mut doy = d;
    let mut mm = 1;
    while mm < m {
        doy += days_in_month(year, mm);
        mm += 1;
    }
    doy
}

/// Decimal year of the START instant of day `(year, m, d)`: `year + (dayOfYear−1)/daysInYear`.
pub fn instant_decimal_year(year: i64, m: i64, d: i64) -> f64 {
    year as f64 + (day_of_year(year, m, d) - 1) as f64 / days_in_year(year) as f64
}

/// Port of `calendarComponentsToDecimal`.  `month`/`day` None ⇒ coarser (year / month) midpoint.
fn calendar_components_to_decimal(year: i64, month: Option<i64>, day: Option<i64>) -> DateResult {
    if let Some(mo) = month {
        if !(1..=12).contains(&mo) {
            return Err(format!("month {} out of range 1–12", mo));
        }
    }
    if let Some(dy) = day {
        let mo = month.unwrap();
        let dim = days_in_month(year, mo);
        if dy < 1 || dy > dim {
            return Err(format!("day {} out of range 1–{} for {}-{}", dy, dim, year, mo));
        }
        return Ok(instant_decimal_year(year, mo, dy));
    }
    if let Some(mo) = month {
        // Midpoint of the month = halfway between the 1st of this month and the 1st of the next.
        let start = instant_decimal_year(year, mo, 1);
        let next_start = if mo == 12 { (year + 1) as f64 } else { instant_decimal_year(year, mo + 1, 1) };
        return Ok((start + next_start) / 2.0);
    }
    // Midpoint of the year.
    Ok(year as f64 + 0.5)
}

/// Hand-rolled `CALENDAR_RE`: returns (year, month?, day?) if `s` is `YYYY[-MM[-DD]]` (exact digit
/// counts: 4, then 1–2, then 1–2), else None.
fn match_calendar(s: &str) -> Option<(i64, Option<i64>, Option<i64>)> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let all_digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    if parts[0].len() != 4 || !all_digits(parts[0]) {
        return None;
    }
    let year: i64 = parts[0].parse().ok()?;
    let month = if parts.len() >= 2 {
        if parts[1].len() < 1 || parts[1].len() > 2 || !all_digits(parts[1]) {
            return None;
        }
        Some(parts[1].parse::<i64>().ok()?)
    } else {
        None
    };
    let day = if parts.len() == 3 {
        if parts[2].len() < 1 || parts[2].len() > 2 || !all_digits(parts[2]) {
            return None;
        }
        Some(parts[2].parse::<i64>().ok()?)
    } else {
        None
    };
    Some((year, month, day))
}

/// Hand-rolled `DECIMAL_RE`: true iff `s` is a JS-float literal
/// `^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$`.
pub(crate) fn matches_decimal(s: &str) -> bool {
    let b = s.as_bytes();
    let n = b.len();
    if n == 0 {
        return false;
    }
    let mut i = 0usize;
    if b[i] == b'+' || b[i] == b'-' {
        i += 1;
    }
    // mantissa: (\d+\.?\d*) | (\.\d+)
    if i < n && b[i] == b'.' {
        i += 1;
        let d0 = i;
        while i < n && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == d0 {
            return false; // \.\d+ needs ≥1 digit
        }
    } else {
        let d0 = i;
        while i < n && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == d0 {
            return false; // \d+ needs ≥1 digit
        }
        if i < n && b[i] == b'.' {
            i += 1;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
        }
    }
    // optional exponent [eE][+-]?\d+
    if i < n && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < n && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let e0 = i;
        while i < n && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == e0 {
            return false; // exponent needs ≥1 digit
        }
    }
    i == n
}

/// Port of `calendarToDecimalYear`: ALWAYS a calendar date (bare `YYYY` → year midpoint).
pub fn calendar_to_decimal_year(raw: &str) -> DateResult {
    let s = raw.trim();
    match match_calendar(s) {
        Some((y, m, d)) => calendar_components_to_decimal(y, m, d),
        None => Err(format!("'{}' is not a YYYY[-MM[-DD]] calendar date", raw)),
    }
}

/// Port of `parseSamplingDate`: bare decimal year first (byte-identical to `parseFloat`), else a
/// `YYYY-MM-DD`/`YYYY-MM` calendar string.
pub fn parse_sampling_date(raw: &str) -> DateResult {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty date".to_string());
    }
    if matches_decimal(s) {
        // A DECIMAL_RE match is a complete float literal ⇒ Rust `parse::<f64>` == JS `parseFloat`.
        return match s.parse::<f64>() {
            Ok(n) if !n.is_nan() => Ok(n),
            _ => Err(format!("'{}' is not a number", raw)),
        };
    }
    if match_calendar(s).is_some() {
        return calendar_to_decimal_year(s);
    }
    Err(format!("'{}' is neither a decimal year nor a YYYY[-MM[-DD]] calendar date", raw))
}

/// Port of `parseDateOrNumber`: the decimal year or NaN on any error.
pub fn parse_date_or_number(raw: &str) -> f64 {
    parse_sampling_date(raw).unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worked_values_match_the_header() {
        assert_eq!(parse_sampling_date("2020-01-01").unwrap(), 2020.0);
        assert_eq!(parse_sampling_date("2020").unwrap(), 2020.0); // bare 4-digit ⇒ decimal year
        assert_eq!(parse_sampling_date("2003.5").unwrap(), 2003.5);
        // 2020-07-01 (leap): 2020 + 182/366
        assert_eq!(parse_sampling_date("2020-07-01").unwrap(), 2020.0 + 182.0 / 366.0);
        // 2021-07-01 (non-leap): 2021 + 181/365
        assert_eq!(parse_sampling_date("2021-07-01").unwrap(), 2021.0 + 181.0 / 365.0);
        // bare YYYY via calendarToDecimalYear ⇒ midpoint
        assert_eq!(calendar_to_decimal_year("2020").unwrap(), 2020.5);
    }

    #[test]
    fn errors() {
        assert!(parse_sampling_date("").is_err());
        assert!(parse_sampling_date("2020-13-01").is_err()); // month OOR
        assert!(parse_sampling_date("2020-02-30").is_err()); // day OOR (Feb)
        assert!(parse_sampling_date("notadate").is_err());
        assert!(parse_date_or_number("xyz").is_nan());
    }
}
