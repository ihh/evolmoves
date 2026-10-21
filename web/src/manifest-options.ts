/** Normalize the date path from the selection without changing the form state. */
export function normalizeDateOption(values: Record<string, string | boolean | undefined>): Record<string, string | boolean | undefined> {
    const options = { ...values };
    const dates = String(values.dates ?? '').trim();
    if (dates) options.dates = dates;
    else delete options.dates;
    return options;
}
