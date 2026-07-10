/// <reference types="vite/client" />

/** Short git SHA of the build, injected by vite `define` (see vite.config.ts). */
declare const __BUILD_SHA__: string;

/** Build-time environment (Vite `import.meta.env`) — augments vite/client's ImportMetaEnv. */
interface ImportMetaEnv {
    /** Crowdsourcing-ledger API base URL; defaults to the live gateway when unset (see web/src/ledger/config.ts). */
    readonly VITE_LEDGER_API?: string;
}
