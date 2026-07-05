import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { NotFound } from './NotFound';
import { EvolmovesLogo } from './EvolmovesLogo';
import './styles.css';
import './logo-keyframes.generated.css';   // physics-generated critter animations (see scripts/gen-logo-keyframes.ts)

// Tiny router: the config builder lives at the base path; any other path is a 404 (the SPA server
// falls back to index.html, so unknown URLs land here and get the spooky-cauldron fail page).
const base = import.meta.env.BASE_URL;
const path = window.location.pathname;
const isHome = path === base || path === `${base}index.html` || path === '' || path === '/';
// Temporary preview hooks for the in-progress evolmoves.org logo:
//   <base>?logo=evolmoves           — one logo at ~header size
//   <base>?logo=evolmoves-choices   — five candidate trees with their seeds, for picking a favourite
const search = window.location.search;
const isLogoChoices = /[?&]logo=evolmoves-choices\b/.test(search);
const isLogoPreview = /[?&]logo=evolmoves\b/.test(search);
const CHOICE_SEEDS: Array<number | string> = [2, 7, 14, 23, 41];

createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
        {isLogoChoices
            ? <div style={{ display: 'flex', flexWrap: 'wrap', gap: 28, justifyContent: 'center', padding: 24 }}>
                {CHOICE_SEEDS.map((s) => (
                    <figure key={s} style={{ width: 200, margin: 0, textAlign: 'center' }}>
                        <EvolmovesLogo seed={s} />
                        <figcaption style={{ fontFamily: 'ui-monospace, monospace', fontSize: 13, marginTop: 10, color: '#555' }}>seed {s}</figcaption>
                    </figure>
                ))}
              </div>
            : isLogoPreview
                ? <div style={{ width: 200, margin: '32px auto', padding: 16 }}><EvolmovesLogo /></div>
                : isHome ? <App /> : <NotFound />}
    </React.StrictMode>,
);
