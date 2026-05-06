/**
 * Evaluator for Machine Boss's symbolic weight-expression DSL.
 *
 * Boss emits machines whose transition weights are JSON expressions
 * built from a small set of operators and named definitions. To check
 * those weights against evolmoves' numerical transition matrices we
 * need to plug in parameter values and reduce to a scalar.
 *
 * Operators observed in the TKF92 fixtures:
 *   - "*", "+":   variadic, applied to an array of operands
 *   - "-", "/":   binary
 *   - "not":      unary, returns 1 - x
 *   - "exp":      unary, returns e^x
 *   - "geomsum":  unary, returns 1 / (1 - x)  (sum of geometric series)
 *
 * Atoms are either numeric literals or strings naming params or defs.
 * Defs may refer to other defs and to params; resolution is recursive
 * with memoization, so cycles would loop forever (the TKF92 def graph
 * is acyclic so this is fine in practice).
 */

export type BossExpr =
    | number
    | string
    | { [op: string]: BossExpr | BossExpr[] };

export interface BossDefs {
    [name: string]: BossExpr;
}

export interface BossEvalContext {
    params: Record<string, number>;
    defs: BossDefs;
    cache: Map<string, number>;
}

export function makeContext(
    params: Record<string, number>,
    defs: BossDefs,
): BossEvalContext {
    return { params, defs, cache: new Map() };
}

export function evalBoss(expr: BossExpr, ctx: BossEvalContext): number {
    if (typeof expr === 'number') return expr;
    if (typeof expr === 'string') return resolveName(expr, ctx);
    // Object: must be a single-key operator.
    const keys = Object.keys(expr);
    if (keys.length !== 1) {
        throw new Error(
            `expected single-key operator, got: ${JSON.stringify(expr)}`,
        );
    }
    const op = keys[0];
    const arg = (expr as Record<string, BossExpr | BossExpr[]>)[op];

    switch (op) {
        case '*': {
            const xs = (arg as BossExpr[]).map(e => evalBoss(e, ctx));
            return xs.reduce((a, b) => a * b, 1);
        }
        case '+': {
            const xs = (arg as BossExpr[]).map(e => evalBoss(e, ctx));
            return xs.reduce((a, b) => a + b, 0);
        }
        case '-': {
            const xs = arg as BossExpr[];
            if (xs.length !== 2) throw new Error(`'-' needs 2 operands`);
            return evalBoss(xs[0], ctx) - evalBoss(xs[1], ctx);
        }
        case '/': {
            const xs = arg as BossExpr[];
            if (xs.length !== 2) throw new Error(`'/' needs 2 operands`);
            return evalBoss(xs[0], ctx) / evalBoss(xs[1], ctx);
        }
        case 'not':
            return 1 - evalBoss(arg as BossExpr, ctx);
        case 'exp':
            return Math.exp(evalBoss(arg as BossExpr, ctx));
        case 'geomsum':
            return 1 / (1 - evalBoss(arg as BossExpr, ctx));
        default:
            throw new Error(`unknown boss operator '${op}'`);
    }
}

function resolveName(name: string, ctx: BossEvalContext): number {
    const cached = ctx.cache.get(name);
    if (cached !== undefined) return cached;
    if (Object.prototype.hasOwnProperty.call(ctx.params, name)) {
        const v = ctx.params[name];
        ctx.cache.set(name, v);
        return v;
    }
    if (Object.prototype.hasOwnProperty.call(ctx.defs, name)) {
        const v = evalBoss(ctx.defs[name], ctx);
        ctx.cache.set(name, v);
        return v;
    }
    throw new Error(`unbound name '${name}' (params or defs)`);
}

/** Convenience: evaluate a named expression in a given param/defs world. */
export function evalNamed(
    name: string,
    params: Record<string, number>,
    defs: BossDefs,
): number {
    return evalBoss({ '+': [name, 0] } as BossExpr,
                    makeContext(params, defs));
}
