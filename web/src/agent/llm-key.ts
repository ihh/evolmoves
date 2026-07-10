/**
 * llm-key — the browser-local store for the user's PASTED LLM-provider API key (Host B, the in-browser
 * agent; `doc/archive/evolbrew-agentic-interface.md` §10).  The key lives ONLY in this browser's
 * `localStorage` and is sent ONLY to its provider's endpoint (never logged, never put in a URL) — the
 * SAME client-side trust model as the contributor Ed25519 key (`../ledger/contributor-key`), and this
 * module deliberately mirrors that module's discipline (reveal-gated in the UI, confirmation-gated
 * erase, no network).
 *
 * The chosen PROVIDER is stored alongside the key (default `anthropic`), so the agent loop knows which
 * client to build (`./llm-client`).
 */

/** The LLM providers the client can target.  Only `anthropic` is implemented in v1; the enum leaves
 *  room for `openai` etc. to slot in later (see `makeLlmClient`). */
export type LlmProvider = 'anthropic' | 'openai';

/** The default provider when none has been chosen yet. */
export const DEFAULT_LLM_PROVIDER: LlmProvider = 'anthropic';

/** The providers a user may currently select (only those with a working client). */
export const SUPPORTED_LLM_PROVIDERS: LlmProvider[] = ['anthropic'];

const LS_KEY = 'evolbrew.llm-key.v1';
const LS_PROVIDER = 'evolbrew.llm-provider.v1';

/** Access `localStorage` defensively — it throws in private mode / SSR; treat unavailable as absent. */
function safeLocalStorage(): Storage | null {
    try { return typeof localStorage !== 'undefined' ? localStorage : null; } catch { return null; }
}

/** The result of validating / storing a key: `{ok:true}` or `{ok:false, reason}` (never throws). */
export interface KeyValidation { ok: boolean; reason?: string }

/**
 * Validate a pasted key WITHOUT storing it: it must be non-empty after trimming.  Intentionally
 * permissive about the exact shape (providers evolve their key formats), but it rejects the obvious
 * mistake — an empty / whitespace-only paste — with a clear reason.  The key is NEVER logged.
 */
export function validateLlmKey(key: string): KeyValidation {
    const trimmed = (key ?? '').trim();
    if (trimmed === '') return { ok: false, reason: 'Paste your API key first (it cannot be empty).' };
    return { ok: true };
}

/**
 * Store the pasted API key (trimmed) in this browser's `localStorage` after {@link validateLlmKey}.
 * Returns `{ok:false, reason}` for a malformed key WITHOUT touching the stored value; on success the
 * trimmed key is persisted.  Never logs the key; falls through silently if storage is unavailable.
 */
export function setLlmKey(key: string): KeyValidation {
    const v = validateLlmKey(key);
    if (!v.ok) return v;
    try { safeLocalStorage()?.setItem(LS_KEY, key.trim()); } catch { /* quota / private mode — not fatal */ }
    return { ok: true };
}

/** The stored API key, or `null` when none is set.  (Handle as a secret — never log or put in a URL.) */
export function getLlmKey(): string | null {
    return safeLocalStorage()?.getItem(LS_KEY) ?? null;
}

/** Whether a non-empty API key is stored in this browser. */
export function hasLlmKey(): boolean {
    const k = getLlmKey();
    return k !== null && k.trim() !== '';
}

/** Erase the stored API key from this browser (the confirmation-gated "forget my key" action). */
export function clearLlmKey(): void {
    try { safeLocalStorage()?.removeItem(LS_KEY); } catch { /* private mode — nothing to clear */ }
}

/** The chosen LLM provider (defaults to {@link DEFAULT_LLM_PROVIDER} when unset or corrupt). */
export function getLlmProvider(): LlmProvider {
    const stored = safeLocalStorage()?.getItem(LS_PROVIDER);
    return stored === 'anthropic' || stored === 'openai' ? stored : DEFAULT_LLM_PROVIDER;
}

/** Persist the chosen LLM provider. */
export function setLlmProvider(provider: LlmProvider): void {
    try { safeLocalStorage()?.setItem(LS_PROVIDER, provider); } catch { /* private mode — stays default */ }
}
