/**
 * Self-contained HTML trace / diagnostics dashboard for a completed (or resumed)
 * MCMC run — the F4.6 deferral "trace-dashboard HTML (task #26)".
 *
 * A pure, browser-safe string builder: given the run's trace data it returns ONE
 * standalone `.html` document with inline CSS + inline JS + the trace embedded as a
 * JSON blob.  There is NO external CDN / network reference (matching the project's
 * reproducibility posture) and NO charting dependency — the plots are drawn with a
 * few dozen lines of vanilla `<canvas>` JS.  The file renders offline by opening it.
 *
 * The CLI (`evolmoves mcmc --trace-dashboard <file.html>`) assembles a
 * {@link TraceDashboardData} from the returned `MCMCResult` (+ the auto-burn-in cut)
 * and writes `renderTraceDashboardHTML(data)`.  This module imports NO node builtins,
 * so the browser results view can reuse the same renderer.
 *
 * DB-neutral: this is a post-run READOUT.  It reads only the trace the runner already
 * produced; the per-parameter scalar traces need `MCMCConfig.recordSampledExtras`,
 * which the CLI gates behind the `--trace-dashboard` flag (pure additive storage —
 * the kernel is byte-identical when the flag is off).
 */

/** A single sampled scalar's trace (one value per thinned, post-fixed-burn-in record). */
export interface ParamSeries {
    /** Display name, e.g. `indel.rates[0]` or `codon.omega[0]`. */
    name: string;
    /** Values parallel to `logLikelihoodThinned` (may contain NaN for missing). */
    values: number[];
}

/** Per-move-type acceptance tally. */
export interface MoveAccept {
    name: string;
    accepted: number;
    proposed: number;
}

/** ESS / convergence summary (post-burn-in). */
export interface EssSummary {
    /** lugsail ESS of the post-burn-in log-likelihood trace. */
    essLL: number;
    /** alignment-trace ESS (NaN if not computed / too few records). */
    essAlignment: number;
    /** topology (RF-distance) trace ESS (NaN if frozen / not computed). */
    essTopology: number;
    /** Vats–Knudson R̂ of the post-burn-in log-likelihood trace (NaN if too few). */
    rHatLL: number;
    /** Number of post-burn-in log-likelihood records the ESS was computed over. */
    postBurnIn: number;
}

/** Everything the dashboard renders.  Assembled by the CLI from an `MCMCResult`. */
export interface TraceDashboardData {
    /** Optional run title (input / model names). */
    title?: string;
    /** RNG seed (for provenance in the header). */
    seed?: number;
    /** ACTUAL iterations run. */
    iterations: number;
    /** Thinning stride (iterations per recorded sample). */
    thinning: number;
    /** Fixed `--burn-in` iterations discarded before thinning began. */
    fixedBurnIn: number;
    /** Auto-burn-in record cut (index into the thinned arrays; 0 ⇒ none). */
    abCut: number;
    /** Iteration number at which the post-cut chain begins (fixed + auto burn-in). */
    abCutIter: number;
    /** Why the chain stopped. */
    stoppedReason?: string;
    /** True when this trace is the cold (T=1) rung of a replica-exchange run. */
    replicaCold?: boolean;
    /** Per-iteration log-likelihood for the whole run (length = `iterations`). */
    logLikelihoods: number[];
    /** Per-iteration log-prior (empty when no prior terms configured). */
    logPriors: number[];
    /** Iteration number of each thinned, post-fixed-burn-in record. */
    thinnedIter: number[];
    /** Log-likelihood at each thinned record (parallel to `thinnedIter`). */
    logLikelihoodThinned: number[];
    /** Log-prior at each thinned record (empty when no prior terms). */
    logPriorThinned: number[];
    /** Sampled scalar-parameter traces (thinned, parallel to `thinnedIter`). */
    params: ParamSeries[];
    /** Per-move-type acceptance tallies. */
    moves: MoveAccept[];
    /** ESS / convergence summary (undefined when too few records). */
    ess?: EssSummary;
    /** ISO-ish timestamp string for the header (caller-supplied; the module is pure). */
    generatedAt?: string;
}

/**
 * Extract per-parameter scalar traces from the thinned `sampledExtras`.  Only
 * `RealArray` slots (the sampled scalar parameters — indel rates, GTR
 * exchangeabilities/frequencies, ω, +Γ α, +I p_inv, tree-prior params) become
 * series; structural per-branch `RealMap`/`IntegerArray`/`StringMap` slots
 * (`tree.*`, class assignments) are skipped.  Multi-component arrays fan out to
 * `slot[0]`, `slot[1]`, …; caps bound the dashboard size for wide arrays (e.g.
 * protein GTR has 189 exchangeabilities).
 */
export function extractScalarParamSeries(
    sampledExtras: Array<Map<string, { kind: string; value: unknown }>> | undefined,
    opts?: { maxComponentsPerSlot?: number; maxSeries?: number },
): ParamSeries[] {
    if (!sampledExtras || sampledExtras.length === 0) return [];
    const maxComp = opts?.maxComponentsPerSlot ?? 8;
    const maxSeries = opts?.maxSeries ?? 32;
    const N = sampledExtras.length;

    // Collect the slot keys that are RealArray in the FIRST record, in insertion
    // order (deterministic), and their component counts (from the first record).
    const slotKeys: string[] = [];
    const slotLen = new Map<string, number>();
    for (const [key, slot] of sampledExtras[0]) {
        if (slot.kind !== 'RealArray') continue;
        const v = slot.value;
        if (!Array.isArray(v) || v.length === 0) continue;
        slotKeys.push(key);
        slotLen.set(key, v.length);
    }

    const series: ParamSeries[] = [];
    for (const key of slotKeys) {
        const len = slotLen.get(key)!;
        const nComp = Math.min(len, maxComp);
        for (let c = 0; c < nComp; c++) {
            if (series.length >= maxSeries) return series;
            const name = len === 1 ? key : `${key}[${c}]`;
            const values: number[] = new Array(N);
            for (let i = 0; i < N; i++) {
                const slot = sampledExtras[i].get(key);
                const arr = slot && slot.kind === 'RealArray' ? (slot.value as unknown) : undefined;
                values[i] = Array.isArray(arr) && typeof arr[c] === 'number' ? (arr[c] as number) : NaN;
            }
            // Skip a series that is entirely non-finite (nothing to show); a constant
            // finite series is kept (a fixed parameter is informative context).
            if (values.every((x) => !Number.isFinite(x))) continue;
            series.push({ name, values });
        }
    }
    return series;
}

/** HTML-escape a JSON string for safe embedding inside a `<script>` element. */
function escapeForScript(json: string): string {
    // Only `<` (→ `</script>`, `<!--`) and U+2028/U+2029 can break the parse.
    return json
        .replace(/</g, '\\u003c')
        .replace(/\u2028/g, '\\u2028')
        .replace(/\u2029/g, '\\u2029');
}

/** Escape text for HTML body/attribute contexts. */
function esc(s: string): string {
    return s
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

/**
 * Render the full self-contained HTML dashboard document for a completed run.
 * The returned string is a complete `<!DOCTYPE html>` document with inline
 * CSS + JS + the trace data embedded as a JSON blob; no external references.
 */
export function renderTraceDashboardHTML(data: TraceDashboardData): string {
    const json = escapeForScript(JSON.stringify(data));
    const title = data.title ? `EvolMoves trace — ${esc(data.title)}` : 'EvolMoves MCMC trace dashboard';
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<style>
${DASHBOARD_CSS}
</style>
</head>
<body>
<header>
  <h1>EvolMoves MCMC trace dashboard</h1>
  <div id="meta" class="meta"></div>
</header>
<main>
  <section id="tiles-section">
    <h2>Convergence</h2>
    <div id="tiles" class="tiles"></div>
  </section>
  <section>
    <h2>Log-likelihood &amp; log-posterior</h2>
    <p class="hint">Per-iteration trace. The dashed line marks the burn-in cut (fixed <code>--burn-in</code> plus auto-detected); samples left of it are discarded from diagnostics.</p>
    <div class="chart-card"><canvas id="chart-target"></canvas></div>
    <div id="legend-target" class="legend"></div>
  </section>
  <section id="params-section">
    <h2>Sampled parameters</h2>
    <p class="hint">Each panel shows the thinned post-burn-in trace (thin line) and its running mean (bold line).</p>
    <div id="params" class="params-grid"></div>
  </section>
  <section>
    <h2>Acceptance rates by move type</h2>
    <div id="accept" class="accept"></div>
  </section>
</main>
<script type="application/json" id="trace-data">
${json}
</script>
<script>
${DASHBOARD_JS}
</script>
</body>
</html>
`;
}

const DASHBOARD_CSS = `:root{color-scheme:light dark;
  --bg:#0f1419;--panel:#1a2129;--fg:#e6edf3;--muted:#8b98a5;--grid:#2a3440;
  --ll:#4aa3df;--lp:#e0803c;--mean:#f2c94c;--accent:#7ee787;--bar:#4aa3df;--bar2:#3a4553;}
@media (prefers-color-scheme:light){:root{
  --bg:#f6f8fa;--panel:#ffffff;--fg:#1f2328;--muted:#57606a;--grid:#d0d7de;
  --ll:#0969da;--lp:#bc4c00;--mean:#9a6700;--accent:#1a7f37;--bar:#0969da;--bar2:#d0d7de;}}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  background:var(--bg);color:var(--fg);line-height:1.45}
header{padding:20px 24px 12px;border-bottom:1px solid var(--grid)}
h1{margin:0 0 6px;font-size:20px;font-weight:650}
h2{font-size:15px;font-weight:600;margin:0 0 10px;color:var(--fg)}
.meta{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:6px 18px}
.meta b{color:var(--fg);font-weight:600}
main{padding:20px 24px 48px;max-width:1200px;margin:0 auto}
section{margin-bottom:32px}
.hint{color:var(--muted);font-size:12.5px;margin:0 0 12px}
code{background:var(--panel);padding:1px 5px;border-radius:4px;font-size:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--muted);font-size:12px;margin-bottom:4px}
.tile .v{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.tile .sub{color:var(--muted);font-size:11.5px;margin-top:3px}
.chart-card{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:10px}
canvas{width:100%;display:block}
.legend{display:flex;gap:16px;margin-top:8px;font-size:12.5px;color:var(--muted);flex-wrap:wrap}
.legend .sw{display:inline-block;width:12px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.params-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.param{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:10px 12px}
.param .name{font-size:12.5px;font-weight:600;margin-bottom:6px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.param .stat{color:var(--muted);font-size:11.5px;margin-top:4px;font-variant-numeric:tabular-nums}
.accept{display:flex;flex-direction:column;gap:7px;max-width:760px}
.accept .row{display:grid;grid-template-columns:230px 1fr 120px;align-items:center;gap:12px;font-size:12.5px}
.accept .lbl{color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.accept .track{background:var(--bar2);border-radius:5px;height:16px;overflow:hidden}
.accept .fill{background:var(--bar);height:100%;border-radius:5px}
.accept .num{color:var(--muted);font-variant-numeric:tabular-nums;text-align:right}
.empty{color:var(--muted);font-size:13px;font-style:italic}`;

// The embedded renderer: reads the JSON blob and draws canvas line charts +
// acceptance bars + stat tiles.  Vanilla, dependency-free.
const DASHBOARD_JS = String.raw`(function(){
  var data = JSON.parse(document.getElementById('trace-data').textContent);
  var css = getComputedStyle(document.documentElement);
  function c(name){return css.getPropertyValue(name).trim();}
  function fmt(x,d){ if(x===null||x===undefined||!isFinite(x)) return 'n/a'; return Number(x).toLocaleString(undefined,{maximumFractionDigits:d===undefined?2:d}); }
  function finite(a){ return a.filter(function(x){return isFinite(x);}); }

  // ---- header meta ----
  var meta=[];
  if(data.title) meta.push('<span><b>Run:</b> '+data.title+'</span>');
  meta.push('<span><b>Iterations:</b> '+fmt(data.iterations,0)+'</span>');
  meta.push('<span><b>Thinning:</b> '+fmt(data.thinning,0)+'</span>');
  meta.push('<span><b>Burn-in cut:</b> iter '+fmt(data.abCutIter,0)+' ('+fmt(data.abCut,0)+' records)</span>');
  if(data.stoppedReason) meta.push('<span><b>Stopped:</b> '+data.stoppedReason+'</span>');
  if(data.replicaCold) meta.push('<span><b>Source:</b> replica cold (T=1) rung</span>');
  if(data.seed!==undefined&&data.seed!==null) meta.push('<span><b>Seed:</b> '+data.seed+'</span>');
  if(data.generatedAt) meta.push('<span><b>Generated:</b> '+data.generatedAt+'</span>');
  document.getElementById('meta').innerHTML=meta.join('');

  // ---- tiles ----
  var tiles=[];
  function tile(k,v,sub){ tiles.push('<div class="tile"><div class="k">'+k+'</div><div class="v">'+v+'</div>'+(sub?'<div class="sub">'+sub+'</div>':'')+'</div>'); }
  var e=data.ess;
  tile('Post-burn-in samples', e?fmt(e.postBurnIn,0):fmt(data.logLikelihoodThinned.length-data.abCut,0), 'used for diagnostics');
  if(e){
    tile('ESS (log-likelihood)', fmt(e.essLL,0), 'lugsail');
    tile('ESS (alignment)', isFinite(e.essAlignment)?fmt(e.essAlignment,0):'n/a', 'homology trace');
    tile('ESS (topology)', isFinite(e.essTopology)?fmt(e.essTopology,0):'n/a', 'tree RF trace');
    tile('R-hat (log-L)', isFinite(e.rHatLL)?fmt(e.rHatLL,3):'n/a', 'Vats-Knudson');
  }
  var lastLL=finite(data.logLikelihoods);
  tile('Final log-likelihood', lastLL.length?fmt(lastLL[lastLL.length-1],3):'n/a','');
  document.getElementById('tiles').innerHTML=tiles.join('');

  // ---- generic line chart ----
  function setupCanvas(cv,h){
    var dpr=window.devicePixelRatio||1;
    var w=cv.clientWidth||cv.parentNode.clientWidth||600;
    cv.width=Math.round(w*dpr); cv.height=Math.round(h*dpr);
    cv.style.height=h+'px';
    var ctx=cv.getContext('2d'); ctx.scale(dpr,dpr);
    return {ctx:ctx,w:w,h:h};
  }
  // series: [{xs, ys, color, width}]; vlines: [{x}]
  function lineChart(cv, series, height, opts){
    opts=opts||{};
    var s=setupCanvas(cv,height), ctx=s.ctx, W=s.w, H=s.h;
    var padL=54,padR=10,padT=10,padB=22;
    var plotW=W-padL-padR, plotH=H-padT-padB;
    var xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
    series.forEach(function(se){
      for(var i=0;i<se.xs.length;i++){ var x=se.xs[i],y=se.ys[i];
        if(!isFinite(y))continue;
        if(x<xmin)xmin=x; if(x>xmax)xmax=x; if(y<ymin)ymin=y; if(y>ymax)ymax=y; }
    });
    if(!isFinite(xmin)){ ctx.fillStyle=c('--muted'); ctx.font='12px sans-serif'; ctx.fillText('no data',padL,padT+plotH/2); return; }
    if(xmax===xmin)xmax=xmin+1;
    if(ymax===ymin){ymax=ymin+1;ymin-=1;}
    var yr=ymax-ymin; ymin-=yr*0.06; ymax+=yr*0.06;
    function X(x){return padL+(x-xmin)/(xmax-xmin)*plotW;}
    function Y(y){return padT+(1-(y-ymin)/(ymax-ymin))*plotH;}
    // grid + y labels
    ctx.strokeStyle=c('--grid'); ctx.fillStyle=c('--muted'); ctx.font='10px sans-serif'; ctx.lineWidth=1;
    ctx.textAlign='right'; ctx.textBaseline='middle';
    for(var g=0;g<=4;g++){ var yy=ymin+(ymax-ymin)*g/4; var py=Y(yy);
      ctx.beginPath();ctx.moveTo(padL,py);ctx.lineTo(W-padR,py);ctx.stroke();
      ctx.fillText(fmt(yy, Math.abs(yy)>=100?0:2), padL-6, py); }
    // x labels
    ctx.textAlign='center'; ctx.textBaseline='top';
    for(var gx=0;gx<=4;gx++){ var xx=xmin+(xmax-xmin)*gx/4;
      ctx.fillText(fmt(xx,0), X(xx), H-padB+5); }
    // vlines (burn-in marker)
    (opts.vlines||[]).forEach(function(vl){ if(vl.x<xmin||vl.x>xmax)return;
      ctx.strokeStyle=c('--accent'); ctx.setLineDash([4,4]); ctx.lineWidth=1.2;
      ctx.beginPath();ctx.moveTo(X(vl.x),padT);ctx.lineTo(X(vl.x),H-padB);ctx.stroke();
      ctx.setLineDash([]); });
    // series
    series.forEach(function(se){
      ctx.strokeStyle=se.color; ctx.lineWidth=se.width||1.25; ctx.beginPath();
      var pen=false;
      for(var i=0;i<se.xs.length;i++){ var y=se.ys[i];
        if(!isFinite(y)){pen=false;continue;}
        var px=X(se.xs[i]),py=Y(y);
        if(!pen){ctx.moveTo(px,py);pen=true;}else ctx.lineTo(px,py);
      }
      ctx.stroke();
    });
  }

  // ---- target chart (logL + logPosterior) ----
  var iters=[]; for(var i=0;i<data.logLikelihoods.length;i++) iters.push(i+1);
  var series=[{xs:iters, ys:data.logLikelihoods, color:c('--ll'), width:1.1}];
  var legend='<span><span class="sw" style="background:'+c('--ll')+'"></span>log-likelihood</span>';
  if(data.logPriors && data.logPriors.length===data.logLikelihoods.length){
    var post=data.logLikelihoods.map(function(ll,ix){var lp=data.logPriors[ix];return isFinite(lp)?ll+lp:NaN;});
    if(finite(post).length){
      series.push({xs:iters, ys:post, color:c('--lp'), width:1.1});
      legend+='<span><span class="sw" style="background:'+c('--lp')+'"></span>log-posterior (log-L + log-prior)</span>';
    }
  }
  legend+='<span><span class="sw" style="background:'+c('--accent')+'"></span>burn-in cut (iter '+fmt(data.abCutIter,0)+')</span>';
  lineChart(document.getElementById('chart-target'), series, 240, {vlines:[{x:data.abCutIter}]});
  document.getElementById('legend-target').innerHTML=legend;

  // ---- per-parameter panels ----
  var pg=document.getElementById('params');
  if(!data.params || data.params.length===0){
    document.getElementById('params-section').innerHTML='<h2>Sampled parameters</h2><p class="empty">No sampled scalar parameters were recorded for this run.</p>';
  } else {
    var xs=data.thinnedIter;
    data.params.forEach(function(p){
      var card=document.createElement('div'); card.className='param';
      var name=document.createElement('div'); name.className='name'; name.textContent=p.name; card.appendChild(name);
      var cv=document.createElement('canvas'); card.appendChild(cv);
      var stat=document.createElement('div'); stat.className='stat'; card.appendChild(stat);
      pg.appendChild(card);
      // running mean from abCut onward
      var mean=new Array(p.values.length).fill(NaN);
      var sum=0,n=0;
      for(var i=0;i<p.values.length;i++){
        if(i>=data.abCut && isFinite(p.values[i])){ sum+=p.values[i]; n++; mean[i]=sum/n; }
      }
      lineChart(cv, [
        {xs:xs, ys:p.values, color:c('--ll'), width:0.9},
        {xs:xs, ys:mean, color:c('--mean'), width:2}
      ], 150, {vlines:[{x:data.abCutIter}]});
      var postv=[]; for(var j=data.abCut;j<p.values.length;j++){ if(isFinite(p.values[j]))postv.push(p.values[j]); }
      var m = postv.length? postv.reduce(function(a,b){return a+b;},0)/postv.length : NaN;
      var sd = postv.length>1? Math.sqrt(postv.reduce(function(a,b){return a+(b-m)*(b-m);},0)/(postv.length-1)) : NaN;
      stat.textContent='post-burn-in mean '+fmt(m,4)+(isFinite(sd)?'  ± '+fmt(sd,4):'')+'  (n='+postv.length+')';
    });
  }

  // ---- acceptance bars ----
  var ac=document.getElementById('accept');
  if(!data.moves || data.moves.length===0){
    ac.innerHTML='<p class="empty">No move acceptance data.</p>';
  } else {
    var rows=data.moves.filter(function(m){return m.proposed>0;})
      .map(function(m){
        var rate=m.proposed>0?100*m.accepted/m.proposed:0;
        return '<div class="row"><div class="lbl" title="'+m.name+'">'+m.name+'</div>'+
          '<div class="track"><div class="fill" style="width:'+rate.toFixed(1)+'%"></div></div>'+
          '<div class="num">'+rate.toFixed(1)+'%  ('+fmt(m.accepted,0)+'/'+fmt(m.proposed,0)+')</div></div>';
      });
    ac.innerHTML = rows.length? rows.join('') : '<p class="empty">No moves were proposed.</p>';
  }

  // redraw on resize (canvas is resolution-dependent)
  var t; window.addEventListener('resize', function(){ clearTimeout(t); t=setTimeout(function(){ location.reload(); },250); });
})();`;
