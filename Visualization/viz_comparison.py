#!/usr/bin/env python3
"""
viz_comparison.py
=================
Comparación visual  main  vs  feature/IndividualConeAlineation  para st_e09.

Diferencia central:
  main    →  c_i = Hneg · s_cur    / ‖s_cur‖_{Hneg}      (ancla = iterado actual)
  feature →  c_i = Hneg · s_ref   / ‖s_ref‖_{Hneg}       (ancla = ∇obj proyectado)

Las dos ramas evolucionan INDEPENDIENTEMENTE desde el mismo x0.
El layout es una cuadrícula  n_iters × 2:
    columna 0 → main
    columna 1 → feature

Uso:
    python viz_comparison.py
    python viz_comparison.py --iters 4 --x0 0.05 0.05 --out comparacion.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines  as mlines
import matplotlib.patches as mpatches
from scipy.linalg   import eigh
from scipy.optimize import minimize

# ═══════════════════════════════════════════════════════════════════
# 1.  DATOS DE st_e09  (matrices homogeneizadas, s = [1, x1, x2])
# ═══════════════════════════════════════════════════════════════════

H_c   = np.array([[-3., 1., 1.],
                  [ 1., 0., 2.],
                  [ 1., 2., 0.]])

H_obj = np.array([[ 0., 0.,  0.],
                  [ 0., 0., -1.],
                  [ 0.,-1.,  0.]])

TOL_EIG  = 1e-6
TOL_ZERO = 1e-9
TOL_FEAS = 1e-6
TOL_SREF = 0.9    # umbral coseno para SREFVerification (feature branch)

eigvals, P = eigh(H_c)          # orden ascendente; Hc simétrica → siempre real
Hpos = P @ np.diag(np.maximum( eigvals, 0.)) @ P.T
Hneg = P @ np.diag(np.maximum(-eigvals, 0.)) @ P.T
Pneg = P[:, eigvals < -TOL_EIG]  # columnas asociadas a autovalores negativos


# ═══════════════════════════════════════════════════════════════════
# 2.  FUNCIONES COMPARTIDAS
# ═══════════════════════════════════════════════════════════════════

def grad_obj(s):
    """Gradiente del objetivo en s (espacio homogeneizado)."""
    return 2.0 * H_obj @ s


def c_vec_from_anchor(anchor):
    """
    Orientador del cono SOC:
        c_i = Hneg · anchor / ‖anchor‖_{Hneg}
    Es la función computeGradient() del C++.
    """
    den = np.sqrt(max(0., float(anchor @ Hneg @ anchor)))
    return None if den < TOL_ZERO else (Hneg @ anchor) / den


def soc_field(x1, x2, ci):
    """
    Evalúa   c_i^T s  −  sqrt(s^T Hpos s)   en (x1, x2).
    Positivo ↔ dentro del corte SOC.
    """
    s    = np.array([1., x1, x2])
    lhs  = ci[0] + ci[1]*x1 + ci[2]*x2
    rhs2 = float(s @ Hpos @ s)
    return lhs - np.sqrt(max(rhs2, 0.))


def soc_field_grid(X1, X2, ci):
    """Versión vectorizada de soc_field para RegionPlot."""
    lhs  = ci[0] + ci[1]*X1 + ci[2]*X2
    rhs2 = (Hpos[0,0]
             + 2*Hpos[0,1]*X1 + 2*Hpos[0,2]*X2
             + Hpos[1,1]*X1**2 + 2*Hpos[1,2]*X1*X2 + Hpos[2,2]*X2**2)
    return lhs - np.sqrt(np.maximum(rhs2, 0.))


def solve_inner(ci, warm=(0.5, 0.5)):
    """
    min  −2 x1 x2   s.t. SOC cut con ci ∩ [0,1]²
    Devuelve (x1*, x2*) o None si no converge.
    """
    if ci is None:
        return None
    obj    = lambda x: -2.*x[0]*x[1]
    jac    = lambda x: np.array([-2.*x[1], -2.*x[0]])
    con    = lambda x: soc_field(x[0], x[1], ci)
    bounds = [(0., 1.), (0., 1.)]
    constr = [{'type': 'ineq', 'fun': con}]
    best   = None
    for x0 in ([warm[0], warm[1]], [.5,.5], [.1,.8], [.8,.1], [.3,.6], [.6,.3]):
        r = minimize(obj, x0, jac=jac, method='SLSQP',
                     bounds=bounds, constraints=constr,
                     options={'ftol':1e-10, 'maxiter':500})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best.x if best is not None else None


# ═══════════════════════════════════════════════════════════════════
# 3.  LÓGICA DE CADA BRANCH
# ═══════════════════════════════════════════════════════════════════

# ── main branch ─────────────────────────────────────────────────
def anchor_main(s_cur):
    """
    computeSharedRef() con una restricción:
        cost = Hneg · ∇obj     (Hneg aplicado al gradiente, sin proyectar)
        s_ref = cost / ‖cost‖₂
    Luego bisección para garantizar factibilidad.
    Devuelve (anchor, s_ref_analytic).
    """
    g    = grad_obj(s_cur)
    cost = Hneg @ g
    nrm  = np.linalg.norm(cost)
    if nrm < TOL_ZERO:
        return s_cur.copy(), s_cur.copy()
    s_ref = cost / nrm

    sHneg = max(0., float(s_cur @ Hneg @ s_cur))
    sHpos = max(0., float(s_cur @ Hpos @ s_cur))
    Ci    = np.sqrt(sHpos)
    Hns   = Hneg @ s_cur

    def feasible(v):
        if sHpos > sHneg + TOL_FEAS:
            return True
        den = np.sqrt(max(0., float(v @ Hneg @ v)))
        return den >= TOL_ZERO and float(Hns @ v) / den >= Ci

    if feasible(s_ref):
        return s_ref, s_ref.copy()

    lo, hi   = 0., 1.
    s_probe  = s_cur.copy()
    for _ in range(20):
        mid  = (lo + hi) / 2.
        cand = mid * s_ref + (1. - mid) * s_cur
        n    = np.linalg.norm(cand)
        if n < TOL_ZERO:
            break
        cand /= n
        if feasible(cand):
            lo, s_probe = mid, cand.copy()
        else:
            hi = mid

    return s_probe, s_ref.copy()


# ── feature branch ──────────────────────────────────────────────
def _sref_ok(s_cur, s_probe):
    """SREFVerification: True si el ángulo es mayor al umbral."""
    denom = np.linalg.norm(s_probe) * np.linalg.norm(s_cur)
    if denom < TOL_ZERO:
        return False
    cos_t = float(s_probe @ s_cur) / denom
    return cos_t < TOL_SREF


def anchor_feature(s_cur):
    """
    computeIndividualRef():
        s_ref_raw = Pneg · Pneg^T · ∇obj     (proyección sobre ran(Hneg))
        s_ref     = s_ref_raw / ‖s_ref_raw‖₂
    Luego bisección + SREFVerification.
    Devuelve (anchor, s_ref_analytic, aligned).
    """
    g       = grad_obj(s_cur)
    raw     = Pneg @ (Pneg.T @ g)
    nrm     = np.linalg.norm(raw)
    if nrm < TOL_ZERO:
        return s_cur.copy(), s_cur.copy(), False
    s_ref = raw / nrm

    sHneg = max(0., float(s_cur @ Hneg @ s_cur))
    sHpos = max(0., float(s_cur @ Hpos @ s_cur))
    Ci    = np.sqrt(sHpos)
    Hns   = Hneg @ s_cur

    def feasible(v):
        if sHpos > sHneg + TOL_FEAS:
            return True
        den = np.sqrt(max(0., float(v @ Hneg @ v)))
        return den >= TOL_ZERO and float(Hns @ v) / den >= Ci

    if feasible(s_ref) and _sref_ok(s_cur, s_ref):
        return s_ref, s_ref.copy(), True

    lo, hi   = 0., 1.
    s_probe  = s_cur.copy()
    for _ in range(20):
        mid  = (lo + hi) / 2.
        cand = mid * s_ref + (1. - mid) * s_cur
        n    = np.linalg.norm(cand)
        if n < TOL_ZERO:
            break
        cand /= n
        if feasible(cand):
            lo, s_probe = mid, cand.copy()
        else:
            hi = mid

    ok = _sref_ok(s_cur, s_probe)
    return (s_probe if ok else s_cur), s_ref.copy(), ok


# ═══════════════════════════════════════════════════════════════════
# 4.  LOOP DE ITERACIONES
# ═══════════════════════════════════════════════════════════════════

def run(x_init, max_iter, branch):
    """
    branch: 'main' | 'feature'
    Devuelve lista de dicts con el estado de cada iteración.
    """
    s    = np.array([1., x_init[0], x_init[1]])
    hist = []

    for k in range(max_iter):
        if branch == 'main':
            anch, s_ref_analytic = anchor_main(s)
            aligned = True          # main no tiene SREFVerification
        else:
            anch, s_ref_analytic, aligned = anchor_feature(s)

        ci     = c_vec_from_anchor(anch)
        # Siempre resolvemos el inner model:
        # cuando aligned=False, anch==s_cur → mismo comportamiento que main.
        x_next = solve_inner(ci, warm=(s[1], s[2]))

        entry = dict(k=k, s_cur=s.copy(),
                     anchor=anch.copy(),
                     s_ref_analytic=s_ref_analytic.copy(),
                     ci=ci,
                     aligned=aligned,
                     x_next=x_next)
        hist.append(entry)

        x1c, x2c = s[1], s[2]
        obj_c    = -2.*x1c*x2c
        if x_next is None:
            print(f"  [{branch}] k={k}: ({x1c:.4f},{x2c:.4f}) obj={obj_c:.4f}  [sin solución]")
            break

        x1n, x2n = x_next
        obj_n    = -2.*x1n*x2n
        print(f"  [{branch}] k={k}: ({x1c:.4f},{x2c:.4f}) → ({x1n:.4f},{x2n:.4f})  obj: {obj_c:.4f} → {obj_n:.4f}")

        s_next = np.array([1., x1n, x2n])
        if np.linalg.norm(s_next - s) < 1e-4:
            print(f"    ↳ Convergido en k={k}")
            break
        s = s_next

    return hist


# ═══════════════════════════════════════════════════════════════════
# 5.  GRAFICACIÓN
# ═══════════════════════════════════════════════════════════════════

XLIM = (-0.05, 1.15)
YLIM = (-0.05, 1.15)
GRID = np.meshgrid(np.linspace(*XLIM, 300), np.linspace(*YLIM, 300))

LABEL = {'main': 'main  (ancla = $s_{cur}$)',
         'feature': 'feature  (ancla = $s_{ref}$ alineado)'}
COLOR_BRANCH = {'main': '#1565C0', 'feature': '#6A1B9A'}  # azul / violeta


def draw_panel(ax, entry, branch, show_legend):
    X1, X2 = GRID
    s_cur   = entry['s_cur']
    anch    = entry['anchor']
    s_ref_a = entry['s_ref_analytic']
    ci      = entry['ci']
    x_next  = entry['x_next']
    k       = entry['k']
    aligned = entry['aligned']

    x1c, x2c = s_cur[1], s_cur[2]

    # ── región factible original ──────────────────────────────────
    feas_mask = 4.*X1*X2 + 2.*X1 + 2.*X2 <= 3.
    ax.contourf(X1, X2, feas_mask.astype(float),
                levels=[0.5, 1.5], colors=['#90CAF9'], alpha=0.30)
    ax.contour(X1, X2, 4.*X1*X2 + 2.*X1 + 2.*X2,
               levels=[3.], colors=[COLOR_BRANCH[branch]], linewidths=1.8)

    # ── región SOC cut ────────────────────────────────────────────
    if ci is not None:
        soc  = soc_field_grid(X1, X2, ci)
        ax.contourf(X1, X2, soc,
                    levels=[0., soc.max()+0.1], colors=['#FFF176'], alpha=0.35)
        ax.contour(X1, X2, soc,
                   levels=[0.], colors=['#F57F17'], linewidths=1.8)

    # ── curvas de nivel del objetivo ──────────────────────────────
    obj = -2.*X1*X2
    ax.contour(X1, X2, obj, levels=14,
               colors=['#9E9E9E'], linewidths=0.7, alpha=0.6)

    # ── s_current ─────────────────────────────────────────────────
    ax.plot(x1c, x2c, 'o', color='red', ms=9, zorder=5,
            label='$s_{cur}$')

    # ── flecha de orientación del ancla ──────────────────────────
    # La dirección 2D del ancla (normalizada en x1,x2)
    anch_dir2d = np.array([anch[1], anch[2]])
    n_dir      = np.linalg.norm(anch_dir2d)
    if n_dir > TOL_ZERO:
        anch_dir2d /= n_dir

    # En main el ancla ES s_cur; en feature es s_ref (distinto de s_cur)
    arrow_color = COLOR_BRANCH[branch]
    ax.annotate('', xy=(x1c + 0.18*anch_dir2d[0],
                        x2c + 0.18*anch_dir2d[1]),
                xytext=(x1c, x2c),
                arrowprops=dict(arrowstyle='->', color=arrow_color, lw=2.2))

    # Etiqueta de la flecha
    arrow_label = '$c_i$ (ancla=$s_{cur}$)' if branch == 'main' else '$c_i$ (ancla=$s_{ref}$)'
    ax.text(x1c + 0.23*anch_dir2d[0], x2c + 0.23*anch_dir2d[1],
            arrow_label, fontsize=8, color=arrow_color)

    # En feature, también mostramos la dirección analítica de s_ref
    # (antes de la bisección) como línea punteada
    if branch == 'feature':
        sra_2d = np.array([s_ref_a[1], s_ref_a[2]])
        n_sra  = np.linalg.norm(sra_2d)
        if n_sra > TOL_ZERO:
            sra_2d /= n_sra
            ax.annotate('', xy=(x1c + 0.15*sra_2d[0],
                                x2c + 0.15*sra_2d[1]),
                        xytext=(x1c, x2c),
                        arrowprops=dict(arrowstyle='->', color='#AB47BC',
                                        lw=1.4, linestyle='dashed'))
            ax.text(x1c + 0.19*sra_2d[0], x2c + 0.19*sra_2d[1],
                    '$s_{ref}^*$', fontsize=7, color='#AB47BC')

    # ── s_next ────────────────────────────────────────────────────
    if x_next is not None:
        ax.plot(x_next[0], x_next[1], '*', color='#2E7D32', ms=12,
                zorder=5, label='$s_{next}$')

    # ── óptimo teórico ────────────────────────────────────────────
    ax.plot(0.5, 0.5, 'D', color='#F9A825', ms=9, zorder=5,
            label='óptimo (0.5,0.5)')

    # ── decoración ───────────────────────────────────────────────
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_xlabel('$x_1$', fontsize=11)
    ax.set_ylabel('$x_2$', fontsize=11)
    ax.set_title(f'{LABEL[branch]}\nk = {k}', fontsize=10, fontweight='bold',
                 color=COLOR_BRANCH[branch])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3, linewidth=0.6)

    if show_legend:
        patches = [
            mpatches.Patch(color='#90CAF9', alpha=0.6, label='Región factible (orig.)'),
            mpatches.Patch(color='#FFF176', alpha=0.8, label='Región corte SOC'),
            mlines.Line2D([],[],  color='red',    marker='o', ms=7, ls='', label='$s_{cur}$'),
            mlines.Line2D([],[],  color='#2E7D32',marker='*', ms=9, ls='', label='$s_{next}$'),
            mlines.Line2D([],[],  color='#F9A825',marker='D', ms=7, ls='', label='óptimo'),
        ]
        ax.legend(handles=patches, fontsize=7.5, loc='upper right',
                  framealpha=0.8)


def plot(hist_main, hist_feat, output):
    n = max(len(hist_main), len(hist_feat))
    fig, axes = plt.subplots(n, 2, figsize=(11, 5.5*n),
                             constrained_layout=True)
    if n == 1:
        axes = axes[np.newaxis, :]

    for row in range(n):
        for col, (branch, hist) in enumerate([('main', hist_main),
                                               ('feature', hist_feat)]):
            ax    = axes[row, col]
            entry = hist[row] if row < len(hist) else None
            if entry is None:
                ax.axis('off')
            else:
                draw_panel(ax, entry, branch, show_legend=(row == 0 and col == 0))

    fig.suptitle('Inner Approximation — st_e09\nmain vs feature/IndividualConeAlineation',
                 fontsize=13, fontweight='bold', y=1.01)
    fig.savefig(output, dpi=150, bbox_inches='tight')
    print(f'\nFigura guardada en: {output}')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
# 6.  MAIN
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='Comparación main vs feature — st_e09')
    p.add_argument('--iters', type=int, default=4, metavar='N')
    p.add_argument('--x0',   type=float, nargs=2, default=[0.05, 0.05],
                   metavar=('X1','X2'))
    p.add_argument('--out',  default='viz_comparison.png')
    return p.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    x_init = args.x0

    print(f'Punto inicial: {x_init}')
    print(f'Autovalores Hc: {np.round(eigvals, 4)}')
    print(f'dim ran(Hneg): {Pneg.shape[1]}\n')

    print('=== main ===')
    hist_main = run(x_init, args.iters, 'main')

    print('\n=== feature ===')
    hist_feat = run(x_init, args.iters, 'feature')

    plot(hist_main, hist_feat, args.out)
