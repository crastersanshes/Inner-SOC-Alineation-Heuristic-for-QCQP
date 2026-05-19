#!/usr/bin/env python3
"""
viz_st_e18.py
=============
Comparación geométrica  main  vs  feature/IndividualConeAlineation  para st_e18.

Problema:
    min   x1 + x2
    s.t.  -x1² - x2² <= -1   (e1, NO CONVEXA → genera corte SOC)
           x1² + x2²  <=  4   (e2, convexa → permanece en inner model)
          -x1 + x2    <=  1   (e3, lineal)
           x1 - x2    <=  1   (e4, lineal)
          -2 <= x1, x2 <= 2   (cotas)

Óptimo global (Gurobi NonConvex=2): x1=x2=-√2, f=-2√2 ≈ -2.828

Diferencia central:
  main    → ancla del corte SOC = s_current  (el iterado actual)
  feature → ancla del corte SOC = s_ref_i   (proyección de ∇f sobre ran(H_neg_i))
             + verificación angular SREFVerification (TOL_SREF = 0.9)

Dato real del solver:
  Punto inicial (modelo auxiliar): x0 = (1.118, 1.118), f(x0) = 2.236
  main    → converge a f = 1.000 en 5 iteraciones  (mínimo local)
  feature → converge a f = 1.414 en 1 iteración    (mínimo local peor)
  Óptimo global perdido por ambos (problema de punto inicial en cuadrante positivo)

Uso:
    python viz_st_e18.py
    python viz_st_e18.py --out mi_figura.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize as sp_minimize

# ══════════════════════════════════════════════════════════════════
# 1.  DATOS DEL PROBLEMA  st_e18
# ══════════════════════════════════════════════════════════════════

# ── matrices homogeneizadas de e1 (s = [1, x1, x2]) ─────────────
# e1: -x1²-x2² ≤ -1  →  Q=diag(-1,-1), c=1
# H = [[1,0,0],[0,-1,0],[0,0,-1]]
H_e1     = np.diag([1., -1., -1.])
H_pos_e1 = np.diag([1.,  0.,  0.])   # parte positiva de H
H_neg_e1 = np.diag([0.,  1.,  1.])   # parte negativa de H

# Autovectores negativos de H_e1: e1=[0,1,0] y e2=[0,0,1]
P_neg_e1 = np.array([[0., 0.],
                     [1., 0.],
                     [0., 1.]])       # columnas: base de ran(H_neg)

# ── función objetivo: f = x1 + x2  (lineal, NO no-convexa) ───────
# H_obj (3×3 homogeneizada):  H(0,1:) = b/2 = (0.5, 0.5)
H_obj = np.array([[0., .5, .5],
                  [.5, 0., 0.],
                  [.5, 0., 0.]])

TOL_ZERO = 1e-9
TOL_FEAS = 1e-6
TOL_SREF = 0.9   # umbral coseno SREFVerification

XLIM = (-2.15, 2.15)
YLIM = (-2.15, 2.15)
RES  = 400

# ══════════════════════════════════════════════════════════════════
# 2.  UTILIDADES GEOMÉTRICAS
# ══════════════════════════════════════════════════════════════════

def grad_obj(s):
    """∇f en espacio homogeneizado: 2·H_obj·s = [x1+x2, 1, 1]."""
    return 2.0 * H_obj @ s


def c_vec_from_anchor(anchor):
    """
    Orientador del corte SOC:   H_neg·anchor / ‖anchor‖_{H_neg}
    Es el computeGradient() del C++.
    """
    val = float(anchor @ H_neg_e1 @ anchor)
    den = np.sqrt(max(0., val))
    if den < TOL_ZERO:
        return None
    return (H_neg_e1 @ anchor) / den


def soc_cut_value(x1, x2, ci):
    """
    Evalúa  c_i^T s  −  sqrt(s^T H_pos s)  en (x1, x2).
    ≥ 0  ↔  punto dentro del corte SOC.
    Para st_e18:  sqrt(s^T H_pos s) = sqrt(1) = 1  (componente t=1).
    """
    L = ci[0] + ci[1]*x1 + ci[2]*x2
    return L - 1.0   # L >= 1  es el corte


def soc_grid(X1, X2, ci):
    return ci[0] + ci[1]*X1 + ci[2]*X2 - 1.0


def solve_inner(ci, x_warm=(1.0, 1.0)):
    """
    Resuelve  min x1+x2   s.t. SOC cut, e2, e3, e4, cotas.
    Devuelve (x1*, x2*) o None.
    """
    if ci is None:
        return None

    obj_f  = lambda x: x[0] + x[1]
    jac_f  = lambda x: np.array([1., 1.])
    con_soc = {'type': 'ineq',
               'fun': lambda x: ci[0] + ci[1]*x[0] + ci[2]*x[1] - 1.0}
    con_e2  = {'type': 'ineq',
               'fun': lambda x: 4.0 - x[0]**2 - x[1]**2}
    con_e3  = {'type': 'ineq',
               'fun': lambda x: 1.0 - (-x[0] + x[1])}
    con_e4  = {'type': 'ineq',
               'fun': lambda x: 1.0 - (x[0] - x[1])}
    bounds  = [(-2., 2.), (-2., 2.)]

    best = None
    starts = [x_warm, (.5,.5), (-.5,-.5), (1.,0.), (0.,1.),
              (-1., 0.), (0.,-1.), (1.118,1.118), (1.,-1.), (-1.,1.)]
    for x0 in starts:
        r = sp_minimize(obj_f, x0, jac=jac_f, method='SLSQP',
                        bounds=bounds,
                        constraints=[con_soc, con_e2, con_e3, con_e4],
                        options={'ftol':1e-10, 'maxiter':500})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best.x if best is not None else None


# ══════════════════════════════════════════════════════════════════
# 3.  LÓGICA DE CADA BRANCH
# ══════════════════════════════════════════════════════════════════

def _bisect_anchor(s_ref, s_cur, H_pos, H_neg):
    """
    Bisección en [s_cur, s_ref] para encontrar el máximo α factible.
    Factible = el cono SOC anclado en la candidata cubre s_cur.
    """
    sHneg = max(0., float(s_cur @ H_neg @ s_cur))
    sHpos = max(0., float(s_cur @ H_pos @ s_cur))
    Ci    = np.sqrt(sHpos)
    Hns   = H_neg @ s_cur

    def feasible(v):
        if sHpos > sHneg + TOL_FEAS:
            return True
        den = np.sqrt(max(0., float(v @ H_neg @ v)))
        return den >= TOL_ZERO and float(Hns @ v) / den >= Ci

    if feasible(s_ref):
        return s_ref.copy()

    lo, hi  = 0., 1.
    s_probe = s_cur.copy()
    for _ in range(20):
        mid  = (lo + hi) / 2.
        cand = mid*s_ref + (1. - mid)*s_cur
        n    = np.linalg.norm(cand)
        if n < TOL_ZERO:
            break
        cand /= n
        if feasible(cand):
            lo, s_probe = mid, cand.copy()
        else:
            hi = mid
    return s_probe


def sref_ok(s_cur, s_probe):
    """SREFVerification: True si el ángulo supera el umbral."""
    d = np.linalg.norm(s_probe) * np.linalg.norm(s_cur)
    if d < TOL_ZERO:
        return False
    return float(s_probe @ s_cur) / d < TOL_SREF


# ── main branch ──────────────────────────────────────────────────
def anchor_main(s_cur):
    """Ancla = s_current.  No hay alineación con ∇f."""
    return s_cur.copy(), s_cur.copy(), False


# ── feature branch ───────────────────────────────────────────────
def anchor_feature(s_cur):
    """
    computeIndividualRef para e1:
      s_ref_raw = P_neg · (P_neg^T · ∇f(s_cur))
      s_ref     = s_ref_raw / ‖s_ref_raw‖

    Para esta instancia (objetivo lineal f=x1+x2):
      ∇f = [x1+x2, 1, 1]
      P_neg^T · ∇f = [1, 1]   (constante)
      P_neg · [1,1] = [0, 1, 1]
      s_ref = [0, 1/√2, 1/√2]  ← CONSTANTE, apunta al cuadrante (+,+)

    Después SREFVerification con TOL_SREF=0.9.
    """
    g   = grad_obj(s_cur)
    raw = P_neg_e1 @ (P_neg_e1.T @ g)
    nrm = np.linalg.norm(raw)
    if nrm < TOL_ZERO:
        return s_cur.copy(), s_cur.copy(), False
    s_ref = raw / nrm

    anchor = _bisect_anchor(s_ref, s_cur, H_pos_e1, H_neg_e1)
    ok     = sref_ok(s_cur, anchor)
    if not ok:
        anchor = s_cur.copy()
    return anchor, s_ref.copy(), ok


# ══════════════════════════════════════════════════════════════════
# 4.  LOOP DE SIMULACIÓN
# ══════════════════════════════════════════════════════════════════

X0 = np.array([1., 1.118034, 1.118034])   # punto inicial = modelo auxiliar

def run(branch, max_iter=8):
    s    = X0.copy()
    hist = []
    for k in range(max_iter):
        if branch == 'main':
            anch, s_ref_a, aligned = anchor_main(s)
        else:
            anch, s_ref_a, aligned = anchor_feature(s)

        ci     = c_vec_from_anchor(anch)
        x_next = solve_inner(ci, x_warm=(s[1], s[2]))

        hist.append(dict(k=k, s_cur=s.copy(),
                         anchor=anch.copy(),
                         s_ref_a=s_ref_a.copy(),
                         ci=ci, aligned=aligned,
                         x_next=x_next))

        if x_next is None:
            break
        s_next = np.array([1., x_next[0], x_next[1]])
        if np.linalg.norm(s_next - s) < 1e-5:
            break
        s = s_next
    return hist


# ══════════════════════════════════════════════════════════════════
# 5.  GRAFICACIÓN
# ══════════════════════════════════════════════════════════════════

BRANCH_COLOR = {'main': '#1565C0', 'feature': '#6A1B9A'}
BRANCH_LABEL = {
    'main':    'main — ancla = $s_{cur}$',
    'feature': 'feature — ancla = $s_{ref}$ (proyección $\\nabla f$ sobre $\\mathrm{ran}(H_i^-)$)'
}

# grillas reutilizables
_xi = np.linspace(*XLIM, RES)
_yi = np.linspace(*YLIM, RES)
X1G, X2G = np.meshgrid(_xi, _yi)

# Región factible original
_FEAS = ((X1G**2 + X2G**2 >= 1.0 - 1e-6) &
         (X1G**2 + X2G**2 <= 4.0 + 1e-6) &
         (-X1G + X2G       <= 1.0 + 1e-6) &
         (X1G  - X2G       <= 1.0 + 1e-6) &
         (X1G >= -2.) & (X1G <= 2.) &
         (X2G >= -2.) & (X2G <= 2.))


def draw_iter_panel(ax, entry, branch, show_legend):
    ci     = entry['ci']
    s_cur  = entry['s_cur']
    anch   = entry['anchor']
    s_ref_a= entry['s_ref_a']
    x_next = entry['x_next']
    k      = entry['k']
    aligned= entry['aligned']
    bcolor = BRANCH_COLOR[branch]

    x1c, x2c = s_cur[1], s_cur[2]

    # ── región factible original ─────────────────────────────────
    ax.contourf(X1G, X2G, _FEAS.astype(float),
                levels=[.5, 1.5], colors=['#BBDEFB'], alpha=.35)
    # Frontera círculo interior (e1 activa)
    theta = np.linspace(0, 2*np.pi, 500)
    ax.plot(np.cos(theta), np.sin(theta),
            color='#1565C0', lw=1.5, ls='--', alpha=.6, label='$x_1^2+x_2^2=1$ (e1)')
    # Frontera círculo exterior (e2 activa)
    ax.plot(2*np.cos(theta), 2*np.sin(theta),
            color='#0D47A1', lw=1.5, ls=':', alpha=.6, label='$x_1^2+x_2^2=4$ (e2)')

    # ── curvas de nivel del objetivo f = x1+x2 ───────────────────
    f_vals = X1G + X2G
    ax.contour(X1G, X2G, f_vals,
               levels=np.linspace(-2.9, 2.9, 18),
               colors=['#9E9E9E'], linewidths=.6, alpha=.55)

    # ── región SOC cut (lado factible: L >= 1) ───────────────────
    if ci is not None:
        soc = soc_grid(X1G, X2G, ci)
        ax.contourf(X1G, X2G, soc,
                    levels=[0., soc.max()+.1],
                    colors=['#FFF59D'], alpha=.45)
        ax.contour(X1G, X2G, soc,
                   levels=[0.], colors=['#F57F17'], linewidths=2.0,
                   linestyles=['-'])

    # ── s_current ────────────────────────────────────────────────
    ax.plot(x1c, x2c, 'o', color='red', ms=10, zorder=6,
            label='$s_{cur}$')
    ax.annotate(f'$s_{{cur}}$\n({x1c:.2f},{x2c:.2f})',
                xy=(x1c, x2c), xytext=(x1c+.12, x2c+.12),
                fontsize=7.5, color='red')

    # ── flecha dirección ancla ────────────────────────────────────
    anch2d  = np.array([anch[1], anch[2]])
    n_a     = np.linalg.norm(anch2d)
    if n_a > TOL_ZERO:
        d = anch2d / n_a * .40
        ax.annotate('', xy=(x1c+d[0], x2c+d[1]), xytext=(x1c, x2c),
                    arrowprops=dict(arrowstyle='->', color=bcolor, lw=2.4))
        lbl = 'ancla=$s_{cur}$' if branch=='main' else 'ancla=$s_{ref}$'
        ax.text(x1c+d[0]+.05, x2c+d[1]+.04,
                lbl, fontsize=7.5, color=bcolor)

    # ── dirección analítica s_ref* (solo feature, punteada) ──────
    if branch == 'feature':
        r2d  = np.array([s_ref_a[1], s_ref_a[2]])
        n_r  = np.linalg.norm(r2d)
        if n_r > TOL_ZERO and not np.allclose(r2d/n_r, anch2d/n_a if n_a>TOL_ZERO else r2d, atol=1e-3):
            d2 = r2d/n_r * .32
            ax.annotate('', xy=(x1c+d2[0], x2c+d2[1]), xytext=(x1c, x2c),
                        arrowprops=dict(arrowstyle='->', color='#AB47BC',
                                        lw=1.5, linestyle='dashed'))
            ax.text(x1c+d2[0]+.04, x2c+d2[1]+.04,
                    '$s_{ref}^*$', fontsize=7.5, color='#AB47BC')

    # ── s_next ───────────────────────────────────────────────────
    if x_next is not None:
        ax.plot(x_next[0], x_next[1], '*', color='#2E7D32', ms=14,
                zorder=6, label='$s_{next}$')
        ax.annotate(f'$s_{{next}}$\n({x_next[0]:.2f},{x_next[1]:.2f})',
                    xy=(x_next[0], x_next[1]),
                    xytext=(x_next[0]+.12, x_next[1]-.22),
                    fontsize=7.5, color='#2E7D32')

    # ── óptimo global ─────────────────────────────────────────────
    opt = -np.sqrt(2.)
    ax.plot(opt, opt, 'D', color='#F9A825', ms=10, zorder=6,
            label='óptimo global $(-\\sqrt{2},-\\sqrt{2})$')
    ax.annotate('óptimo\nglobal', xy=(opt, opt),
                xytext=(opt-.55, opt+.15), fontsize=7.5, color='#E65100',
                arrowprops=dict(arrowstyle='->', color='#E65100', lw=1.2))

    # ── decoración ───────────────────────────────────────────────
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel('$x_1$', fontsize=11)
    ax.set_ylabel('$x_2$', fontsize=11)
    ax.set_aspect('equal')
    ax.grid(True, alpha=.25, lw=.6)

    status_str = 'ALIGNED=SI' if aligned else 'ALIGNED=NO'
    ax.set_title(f'{BRANCH_LABEL[branch]}\nIteración k={k}  |  {status_str}',
                 fontsize=9.5, fontweight='bold', color=bcolor)

    if show_legend:
        handles = [
            mpatches.Patch(color='#BBDEFB', alpha=.6, label='Región factible original'),
            mpatches.Patch(color='#FFF59D', alpha=.8, label='Región corte SOC (L≥1)'),
            mlines.Line2D([],[], color='#F57F17', lw=2, label='Frontera corte SOC'),
            mlines.Line2D([],[], color='red',    marker='o', ms=8, ls='', label='$s_{cur}$'),
            mlines.Line2D([],[], color='#2E7D32',marker='*', ms=10,ls='', label='$s_{next}$'),
            mlines.Line2D([],[], color='#F9A825',marker='D', ms=8, ls='', label='Óptimo global'),
        ]
        ax.legend(handles=handles, fontsize=7.5, loc='upper right', framealpha=.85)


def plot_convergence(ax, hist_main, hist_feat):
    """Panel inferior: curvas de convergencia del valor objetivo."""
    def obj_series(hist):
        ks   = [e['k'] for e in hist]
        objs = [e['x_next'][0]+e['x_next'][1] if e['x_next'] is not None
                else np.nan for e in hist]
        # añadimos el valor inicial
        ks   = [-1] + ks
        objs = [X0[1]+X0[2]] + objs
        return ks, objs

    km, om = obj_series(hist_main)
    kf, of = obj_series(hist_feat)

    ax.axhline(-2*np.sqrt(2.), color='#F9A825', lw=1.6, ls='--',
               label=f'Óptimo global = $-2\\sqrt{{2}}$ ≈ {-2*np.sqrt(2.):.3f}')
    ax.plot(km, om, 'o-', color=BRANCH_COLOR['main'],   lw=2,
            ms=7, label='main')
    ax.plot(kf, of, 's-', color=BRANCH_COLOR['feature'], lw=2,
            ms=7, label='feature')

    ax.set_xlabel('Iteración k', fontsize=11)
    ax.set_ylabel('$f(x^k) = x_1 + x_2$', fontsize=11)
    ax.set_title('Convergencia del valor objetivo', fontsize=11, fontweight='bold')
    ax.set_xticks(range(-1, max(max(km), max(kf))+1))
    ax.grid(True, alpha=.3, lw=.7)
    ax.legend(fontsize=9, framealpha=.85)


# ══════════════════════════════════════════════════════════════════
# 6.  COMPOSICIÓN FINAL
# ══════════════════════════════════════════════════════════════════

def build_figure(hist_main, hist_feat, output):
    n_rows = max(len(hist_main), len(hist_feat))

    # Layout: n_rows filas × 2 columnas para paneles geométricos
    #         + 1 fila extra abajo para curva de convergencia
    fig = plt.figure(figsize=(13, 5.8*n_rows + 5.0), constrained_layout=True)
    gs  = fig.add_gridspec(n_rows + 1, 2,
                           height_ratios=[1]*n_rows + [0.7])

    for row in range(n_rows):
        for col, (branch, hist) in enumerate([('main', hist_main),
                                               ('feature', hist_feat)]):
            ax = fig.add_subplot(gs[row, col])
            if row < len(hist):
                draw_iter_panel(ax, hist[row], branch,
                                show_legend=(row==0 and col==0))
            else:
                ax.text(.5, .5, '(convergido)', ha='center', va='center',
                        transform=ax.transAxes, fontsize=13, color='gray')
                ax.set_axis_off()

    # Panel de convergencia (fila inferior, ocupa ambas columnas)
    ax_conv = fig.add_subplot(gs[n_rows, :])
    plot_convergence(ax_conv, hist_main, hist_feat)

    fig.suptitle(
        'Inner Approximation — st_e18\n'
        'main  vs  feature/IndividualConeAlineation\n'
        'Óptimo real: $f^* = -2\\sqrt{2} \\approx -2.828$ — '
        'ambos quedan atrapados en mínimos locales del cuadrante $x_1,x_2>0$',
        fontsize=12, fontweight='bold', y=1.005
    )

    fig.savefig(output, dpi=150, bbox_inches='tight')
    print(f'Figura guardada en: {output}')
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# 7.  MAIN
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='Viz st_e18: main vs feature')
    p.add_argument('--out', default='Visualization/viz_st_e18.png')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    print('Simulando branch main...')
    hist_main = run('main', max_iter=8)
    print(f'  {len(hist_main)} iteraciones, '
          f'f_final = {hist_main[-1]["x_next"][0]+hist_main[-1]["x_next"][1]:.4f}'
          if hist_main[-1]['x_next'] is not None else '  sin solución')

    print('Simulando branch feature...')
    hist_feat = run('feature', max_iter=8)
    print(f'  {len(hist_feat)} iteraciones, '
          f'f_final = {hist_feat[-1]["x_next"][0]+hist_feat[-1]["x_next"][1]:.4f}'
          if hist_feat[-1]['x_next'] is not None else '  sin solución')

    print(f'Óptimo global real: f* = {-2*np.sqrt(2.):.4f}  (x1=x2=-√2)')
    print(f'Generando figura...')
    build_figure(hist_main, hist_feat, args.out)
