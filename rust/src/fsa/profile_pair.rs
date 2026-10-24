//! Profile-capable pairwise TKF92 alignment for warm-start variant 3 (profile-NJ).
//! Faithful port of `ts/fsa/profile_pair.ts` — profile FB (expected counts for the Newton t_ML
//! step) + profile Viterbi (the column path).  A "profile column" is a log-CLV over the alphabet;
//! match emission generalises the sequence pair HMM: `emitM(cX,cY)=Σ_a π_a e^{cX[a]}(Σ_b P_ab e^{cY[b]})`.
//!
//! Byte-identity: every `logSumExp`/`lse2` routes through the proven-matching `pair_fb::{lse_arr,lse_2}`
//! (fsa_parity-gated == TS `mathutil.logSumExp`/`lse2`); exp/log via `crate::numerics::detm::DetMath` (fdlibm ==
//! TS `Util.exp`/`Util.log`).  The FB/Viterbi cell order, the W-emission `-40` threshold, and the
//! Viterbi `v > bv` first-max tie-break reproduce the TS loops exactly.

use crate::numerics::detm::DetMath;
use crate::fsa::pair_fb::{lse_2, lse_arr, PairHMMParams};
use crate::numerics::math::Real;

const NEG: Real = Real::NEG_INFINITY;
const S: usize = 0;
const M: usize = 1;
const I: usize = 2;
const D: usize = 3;
const E: usize = 4;

/// A profile column = log-CLV over the alphabet.
pub(crate) type ProfileCol = Vec<Real>;

/// One ordered alignment column: residue index (if any) of X / Y.
#[derive(Clone, Copy)]
pub(crate) struct ProfilePairCol {
    pub a: Option<usize>,
    pub b: Option<usize>,
}

/// `out[a] = log Σ_b P_ab e^{clv[b]}` — Felsenstein message of a child CLV over a branch (log_p is
/// the branch's log-substitution matrix).  Port of `profile_nj.ts pull` / the emissions `msgY`.
pub(crate) fn pull(clv: &[Real], log_p: &[Vec<Real>], a_size: usize) -> ProfileCol {
    let mut out = vec![0.0; a_size];
    for a in 0..a_size {
        let row = &log_p[a];
        let mut t = vec![0.0; a_size];
        for b in 0..a_size {
            t[b] = row[b] + clv[b];
        }
        out[a] = lse_arr(&t);
    }
    out
}

struct Emissions {
    log_emit_m: Vec<Vec<Real>>, // [i][j]
    log_emit_i: Vec<Real>,      // [j]
    log_emit_d: Vec<Real>,      // [i]
    log_pi: Vec<Real>,
    log_p: Vec<Vec<Real>>,
}

fn emissions(x: &[ProfileCol], y: &[ProfileCol], params: &PairHMMParams) -> Emissions {
    let a_size = params.pi.len();
    let log_pi: Vec<Real> = params.pi.iter().map(|&p| p.dln()).collect();
    let log_p: Vec<Vec<Real>> = (0..a_size)
        .map(|a| (0..a_size).map(|b| { let v = params.p[(a, b)]; if v > 0.0 { v.dln() } else { NEG } }).collect())
        .collect();
    // msgY[j][a] = log Σ_b P_ab e^{cY[j][b]}
    let msg_y: Vec<Vec<Real>> = y
        .iter()
        .map(|cy| {
            let mut out = vec![0.0; a_size];
            for a in 0..a_size {
                let mut t = vec![0.0; a_size];
                for b in 0..a_size {
                    t[b] = log_p[a][b] + cy[b];
                }
                out[a] = lse_arr(&t);
            }
            out
        })
        .collect();
    let log_emit_d: Vec<Real> = x
        .iter()
        .map(|cx| {
            let mut t = vec![0.0; a_size];
            for a in 0..a_size {
                t[a] = log_pi[a] + cx[a];
            }
            lse_arr(&t)
        })
        .collect();
    let log_emit_i: Vec<Real> = y
        .iter()
        .map(|cy| {
            let mut t = vec![0.0; a_size];
            for b in 0..a_size {
                t[b] = log_pi[b] + cy[b];
            }
            lse_arr(&t)
        })
        .collect();
    let log_emit_m: Vec<Vec<Real>> = x
        .iter()
        .map(|cx| {
            msg_y
                .iter()
                .map(|my| {
                    let mut t = vec![0.0; a_size];
                    for a in 0..a_size {
                        t[a] = log_pi[a] + cx[a] + my[a];
                    }
                    lse_arr(&t)
                })
                .collect()
        })
        .collect();
    Emissions { log_emit_m, log_emit_i, log_emit_d, log_pi, log_p }
}

pub(crate) struct ProfileFBResult {
    pub n: [[Real; 5]; 5],
    pub w: Vec<Vec<Real>>,
}

/// Forward–Backward on the profile pair HMM → expected transition counts N (5×5) + emission counts
/// W (A×A, [ancestor][descendant]).  Port of `pairFBProfile`.
pub(crate) fn pair_fb_profile(x: &[ProfileCol], y: &[ProfileCol], params: &PairHMMParams) -> ProfileFBResult {
    let lx = x.len();
    let ly = y.len();
    let a_size = params.pi.len();
    let em = emissions(x, y, params);
    let log_chi: [[Real; 5]; 5] = {
        let mut lc = [[NEG; 5]; 5];
        for t in 0..5 {
            for u in 0..5 {
                lc[t][u] = if params.chi[t][u] > 0.0 { params.chi[t][u].dln() } else { NEG };
            }
        }
        lc
    };
    // idx into a flat (Lx+1)*(Ly+1)*5 forward/backward buffer.
    let w1 = ly + 1;
    let idx = |i: usize, j: usize, s: usize| (i * w1 + j) * 5 + s;
    let mut f = vec![NEG; (lx + 1) * (ly + 1) * 5];
    f[idx(0, 0, S)] = 0.0;
    for i in 0..=lx {
        for j in 0..=ly {
            if i == 0 && j == 0 {
                continue;
            }
            if i >= 1 && j >= 1 {
                let mut inc = [0.0; 5];
                for t in 0..5 {
                    inc[t] = f[idx(i - 1, j - 1, t)] + log_chi[t][M];
                }
                f[idx(i, j, M)] = lse_arr(&inc) + em.log_emit_m[i - 1][j - 1];
            }
            if j >= 1 {
                let mut inc = [0.0; 5];
                for t in 0..5 {
                    inc[t] = f[idx(i, j - 1, t)] + log_chi[t][I];
                }
                f[idx(i, j, I)] = lse_arr(&inc) + em.log_emit_i[j - 1];
            }
            if i >= 1 {
                let mut inc = [0.0; 5];
                for t in 0..5 {
                    inc[t] = f[idx(i - 1, j, t)] + log_chi[t][D];
                }
                f[idx(i, j, D)] = lse_arr(&inc) + em.log_emit_d[i - 1];
            }
        }
    }
    let log_z = {
        let mut inc = [0.0; 5];
        for t in 0..5 {
            inc[t] = f[idx(lx, ly, t)] + log_chi[t][E];
        }
        lse_arr(&inc)
    };

    let mut b = vec![NEG; (lx + 1) * (ly + 1) * 5];
    for t in 0..5 {
        b[idx(lx, ly, t)] = log_chi[t][E];
    }
    // i from Lx..=0, j from Ly..=0 (reverse).
    for i in (0..=lx).rev() {
        for j in (0..=ly).rev() {
            if i == lx && j == ly {
                continue;
            }
            for t in 0..5 {
                let mut opts: Vec<Real> = Vec::with_capacity(3);
                if i + 1 <= lx && j + 1 <= ly {
                    opts.push(log_chi[t][M] + em.log_emit_m[i][j] + b[idx(i + 1, j + 1, M)]);
                }
                if j + 1 <= ly {
                    opts.push(log_chi[t][I] + em.log_emit_i[j] + b[idx(i, j + 1, I)]);
                }
                if i + 1 <= lx {
                    opts.push(log_chi[t][D] + em.log_emit_d[i] + b[idx(i + 1, j, D)]);
                }
                b[idx(i, j, t)] = if opts.is_empty() { NEG } else { lse_arr(&opts) };
            }
        }
    }

    // Expected transition counts via lse_2 accumulation in Nlog, then exp.
    let mut n_log = [[NEG; 5]; 5];
    let mut acc = |n_log: &mut [[Real; 5]; 5], from: usize, to: usize, lp: Real| {
        n_log[from][to] = lse_2(n_log[from][to], lp);
    };
    for i in 0..=lx {
        for j in 0..=ly {
            for t in 0..5 {
                if f[idx(i, j, t)] == NEG {
                    continue;
                }
                if i + 1 <= lx && j + 1 <= ly {
                    acc(&mut n_log, t, M, f[idx(i, j, t)] + log_chi[t][M] + em.log_emit_m[i][j] + b[idx(i + 1, j + 1, M)] - log_z);
                }
                if j + 1 <= ly {
                    acc(&mut n_log, t, I, f[idx(i, j, t)] + log_chi[t][I] + em.log_emit_i[j] + b[idx(i, j + 1, I)] - log_z);
                }
                if i + 1 <= lx {
                    acc(&mut n_log, t, D, f[idx(i, j, t)] + log_chi[t][D] + em.log_emit_d[i] + b[idx(i + 1, j, D)] - log_z);
                }
            }
        }
    }
    for t in 0..5 {
        acc(&mut n_log, t, E, f[idx(lx, ly, t)] + log_chi[t][E] - log_z);
    }
    let mut n = [[0.0; 5]; 5];
    for a in 0..5 {
        for b2 in 0..5 {
            n[a][b2] = if n_log[a][b2] == NEG { 0.0 } else { n_log[a][b2].dexp() };
        }
    }

    // Emission counts W[a][b] = Σ_{match cells} P(match here)·P(anc=a,desc=b | cell).
    let mut w = vec![vec![0.0; a_size]; a_size];
    for i in 1..=lx {
        for j in 1..=ly {
            let post = f[idx(i, j, M)] + b[idx(i, j, M)] - log_z; // log P(M at i,j)
            if post == NEG || !post.is_finite() {
                continue;
            }
            let cx = &x[i - 1];
            let cy = &y[j - 1];
            let emm = em.log_emit_m[i - 1][j - 1];
            for a in 0..a_size {
                let mb = em.log_pi[a] + cx[a];
                if mb == NEG {
                    continue;
                }
                for b2 in 0..a_size {
                    let lp = post + mb + em.log_p[a][b2] + cy[b2] - emm;
                    if lp > -40.0 {
                        w[a][b2] += lp.dexp();
                    }
                }
            }
        }
    }
    ProfileFBResult { n, w }
}

/// Viterbi on the profile pair HMM → ordered alignment columns.  Port of `pairViterbiProfile`
/// (the `logJoint` is not consumed by profile-NJ, so it is dropped).
pub(crate) fn pair_viterbi_profile(x: &[ProfileCol], y: &[ProfileCol], params: &PairHMMParams) -> Vec<ProfilePairCol> {
    let lx = x.len();
    let ly = y.len();
    let em = emissions(x, y, params);
    let log_chi: [[Real; 5]; 5] = {
        let mut lc = [[NEG; 5]; 5];
        for t in 0..5 {
            for u in 0..5 {
                lc[t][u] = if params.chi[t][u] > 0.0 { params.chi[t][u].dln() } else { NEG };
            }
        }
        lc
    };
    let w1 = ly + 1;
    let idx = |i: usize, j: usize, s: usize| (i * w1 + j) * 5 + s;
    let mut v = vec![NEG; (lx + 1) * (ly + 1) * 5];
    let mut bp = vec![-1i64; (lx + 1) * (ly + 1) * 5];
    v[idx(0, 0, S)] = 0.0;
    for i in 0..=lx {
        for j in 0..=ly {
            if i == 0 && j == 0 {
                continue;
            }
            if i >= 1 && j >= 1 {
                let (mut bt, mut bv) = (-1i64, NEG);
                for t in 0..5 {
                    let val = v[idx(i - 1, j - 1, t)] + log_chi[t][M];
                    if val > bv {
                        bv = val;
                        bt = t as i64;
                    }
                }
                v[idx(i, j, M)] = bv + em.log_emit_m[i - 1][j - 1];
                bp[idx(i, j, M)] = bt;
            }
            if j >= 1 {
                let (mut bt, mut bv) = (-1i64, NEG);
                for t in 0..5 {
                    let val = v[idx(i, j - 1, t)] + log_chi[t][I];
                    if val > bv {
                        bv = val;
                        bt = t as i64;
                    }
                }
                v[idx(i, j, I)] = bv + em.log_emit_i[j - 1];
                bp[idx(i, j, I)] = bt;
            }
            if i >= 1 {
                let (mut bt, mut bv) = (-1i64, NEG);
                for t in 0..5 {
                    let val = v[idx(i - 1, j, t)] + log_chi[t][D];
                    if val > bv {
                        bv = val;
                        bt = t as i64;
                    }
                }
                v[idx(i, j, D)] = bv + em.log_emit_d[i - 1];
                bp[idx(i, j, D)] = bt;
            }
        }
    }
    let (mut end_state, mut log_joint) = (-1i64, NEG);
    for t in 0..5 {
        let val = v[idx(lx, ly, t)] + log_chi[t][E];
        if val > log_joint {
            log_joint = val;
            end_state = t as i64;
        }
    }
    let mut cols: Vec<ProfilePairCol> = Vec::new();
    let (mut i, mut j, mut s) = (lx, ly, end_state);
    while !(i == 0 && j == 0 && s == S as i64) {
        if s == M as i64 {
            cols.push(ProfilePairCol { a: Some(i - 1), b: Some(j - 1) });
            let t = bp[idx(i, j, M)];
            i -= 1;
            j -= 1;
            s = t;
        } else if s == I as i64 {
            cols.push(ProfilePairCol { a: None, b: Some(j - 1) });
            let t = bp[idx(i, j, I)];
            j -= 1;
            s = t;
        } else if s == D as i64 {
            cols.push(ProfilePairCol { a: Some(i - 1), b: None });
            let t = bp[idx(i, j, D)];
            i -= 1;
            s = t;
        } else {
            break;
        }
    }
    cols.reverse();
    cols
}
