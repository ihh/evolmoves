import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { NotFound } from './NotFound';
import './styles.css';

// Tiny router: the config builder lives at the base path; any other path is a 404 (the SPA server
// falls back to index.html, so unknown URLs land here and get the spooky-cauldron fail page).
const base = import.meta.env.BASE_URL;
const path = window.location.pathname;
const isHome = path === base || path === `${base}index.html` || path === '' || path === '/';

createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
        {isHome ? <App /> : <NotFound />}
    </React.StrictMode>,
);
