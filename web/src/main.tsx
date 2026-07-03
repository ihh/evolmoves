import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { NotFound } from './NotFound';
import { EvolmovesLogo } from './EvolmovesLogo';
import './styles.css';

// Tiny router: the config builder lives at the base path; any other path is a 404 (the SPA server
// falls back to index.html, so unknown URLs land here and get the spooky-cauldron fail page).
const base = import.meta.env.BASE_URL;
const path = window.location.pathname;
const isHome = path === base || path === `${base}index.html` || path === '' || path === '/';
// Temporary preview hook for the in-progress evolmoves.org logo: <base>?logo=evolmoves
const isLogoPreview = /[?&]logo=evolmoves\b/.test(window.location.search);

createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
        {isLogoPreview
            ? <div style={{ maxWidth: 520, margin: '32px auto', padding: 16 }}><EvolmovesLogo /></div>
            : isHome ? <App /> : <NotFound />}
    </React.StrictMode>,
);
