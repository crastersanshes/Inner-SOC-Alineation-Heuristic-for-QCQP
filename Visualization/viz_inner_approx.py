#!/usr/bin/env python3
"""
viz_inner_approx.py
===================
Visualización del algoritmo Inner Approximation para la instancia st_e09.

Problema:
    min  -2·x₁·x₂
    s.t.  2x₁ + 2x₂ + 4x₁x₂ ≤ 3
          0 ≤ x₁, x₂ ≤ 1

Cómo se extrae la inner approximation
--------------------------------------
Cada iteración k reemplaza la restricción no convexa q(x) ≤ 0 por un corte SOC
linealizado anclado en s_ref:

    corte SOC:   cᵢᵀ s  ≥  √(sᵀ Hpos s)          (s = [1, x₁, x₂]ᵀ)

donde:
    cᵢ = Hneg · s_ref / ‖s_ref‖_Hneg

s_ref se elige como la proyección del gradiente del objetivo sobre el rango de
Hneg (la parte negativa de H = Hpos − Hneg), normalizada a ‖·‖₂ = 1.

El modelo interno de cada iteración resuelve:
    min  -2x₁x₂   s.t.  corte SOC ∩ [0,1]²

Uso:
    python viz_inner_approx.py
    python viz_inner_approx.py --iters 3 --x0 0.1 0.6 --out mi_figura.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines  as mlines
from scipy.linalg   import eigh
from scipy.optimize import minimize

# ═══════════════════════════════════════════════════════════════════
# 1.  DATOS DE st_e09  (forma homogeneizada  s = [1, x₁, x₂]ᵀ)
# ═══════════════════════════════════════════════════════════════════
#
#  Una forma cuadrática f(x) = c + bᵀx + xᵀQx  se escribe en
#  espacio homogeneizado como  sᵀHs  con:
#      H[0,0]   = c
#      H[0,j]   = H[j,0] = bⱼ/2        (j ≥ 1)
#      H[i,j]   = Q[i-1,j-1]            (i,j ≥ 1)
#
#  Restricción: 2x₁ + 2x₂ + 4x₁x₂ − 3 ≤ 0
#    c=-3, b=[2,2], Q=[[0,2],[2,0]]
H_c = np.array([[-3., 1., 1.],
                [ 1., 0., 2.],
                [ 1., 2., 0.]])

#  Objetivo: −2x₁x₂
#    c=0, b=[0,0], Q=[[0,-1],[-1,0]]
H_obj = np.array([[0.,  0.,  0.],
                  [0.,  0., -1.],
                  [0., -1.,  0.]])

# ── Descomposición espectral  H_c = Hpos − Hneg ─────────────────
TOL_EIG  = 1e-6
TOL_ZERO = 1e-9
TOL_FEAS = 1e-6

eigvals, P = eigh(H_c)                              # orden ascendente, siempre real

Hpos = P @ np.diag(np.maximum( eigvals, 0.)) @ P.T
Hneg = P @ np.diag(np.maximum(-eigvals, 0.)) @ P.T
Pneg = P[:, eigvals < -TOL_EIG]                     # cols. para eigvals negativos

# ═══════════════════════════════════════════════════════════════════
# 2.  FUNCIONES DEL ALGORITMO
# ═══════════════════════════════════════════════════════════════════

def compute_s_ref(s_cur):
    """
    Equivalente a computeIndividualRef():
      1. Gradiente del objetivo en s_cur.
      2. Proyección sobre ran(Hneg) via Pneg Pnegᵀ.
      3. Normalización euclídea.
      4. Chequeo de factibilidad; si falla → bisección entre s_ref y s_cur.

    Devuelve (s_ref, fue_alineado).
    """
    grad = 2.0 * H_obj @ s_cur

    raw   = Pneg @ (Pneg.T @ grad)
    norm  = np.linalg.norm(raw)
    if norm < TOL_ZERO:
        return s_cur.copy(), False          # sin dirección útil

    s_ref = raw / norm

    # Precómputos en s_cur (clamp a ≥ 0 por precisión de punto flotante)
    sHneg = max(0., float(s_cur @ Hneg @ s_cur))
    sHpos = max(0., float(s_cur @ Hpos @ s_cur))
    Ci    = np.sqrt(sHpos)
    Hns   = Hneg @ s_cur

    def feasible(v):
        if sHpos > sHneg + TOL_FEAS:       # s_cur ya viola la restricción original
            return True
        den = np.sqrt(max(0., float(v @ Hneg @ v)))
        return den >= TOL_ZERO and float(Hns @ v) / den >= Ci

    if feasible(s_ref):
        return s_ref, True

    # Bisección para encontrar el candidato más alineado que sea factible
    lo, hi  = 0., 1.
    s_probe = s_cur.copy()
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

    return s_probe, True


def c_vec(s_ref):
    """c_i = Hneg·s_ref / ‖s_ref‖_Hneg  (orientador del cono SOC)."""
    den = np.sqrt(max(0., float(s_ref @ Hneg @ s_ref)))
    return None if den < TOL_ZERO else (Hneg @ s_ref) / den


def soc_field_grid(X1, X2, ci):
    """
    Evalúa   cᵢᵀ s − √(sᵀ Hpos s)   sobre la grilla (X1, X2).
    Positivo ↔ región factible del corte SOC.
    Vectorizado; s = [1, X1, X2].
    """
    lhs  = ci[0] + ci[1]*X1 + ci[2]*X2
    rhs2 = (Hpos[0,0]
            + 2*Hpos[0,1]*X1 + 2*Hpos[0,2]*X2
            + Hpos[1,1]*X1**2 + 2*Hpos[1,2]*X1*X2 + Hpos[2,2]*X2**2)
    return lhs - np.sqrt(np.maximum(rhs2, 0.))


def solve_inner(s_ref):
    """
    Resuelve el modelo interno:
        min  −2x₁x₂
        s.t. cᵢᵀ[1,x₁,x₂] ≥ √([1,x₁,x₂]ᵀ Hpos [1,x₁,x₂])
             0 ≤ x₁, x₂ ≤ 1
    Usa SLSQP con varios puntos de arranque para robustez.
    """
    ci = c_vec(s_ref)
    if ci is None:
        return None

    obj    = lambda x: -2. * x[0] * x[1]
    jac    = lambda x: np.array([-2.*x[1], -2.*x[0]])
    con    = lambda x: soc_field_grid(x[0], x[1], ci)
    bounds = [(0., 1.), (0., 1.)]
    constr = [{'type': 'ineq', 'fun': con}]
    best   = None

    for x0 in ([.5,.5],[.1,.8],[.8,.1],[.3,.6],[.6,.3],[.2,.4],[.4,.2]):
        r = minimize(obj, x0, jac=jac, method='SLSQP',
                     bounds=bounds, constraints=constr,
                     options={'ftol':1e-10,'maxiter':500})
        if r.success and (best is None or r.fun < best.fun):
            best = r

    return best.x if best is not None else None


def run(x_init, max_iter=4):
    """
    Ejecuta el inner approximation y devuelve el historial.
    Cada entrada del historial:
        k, s_cur, s_ref, ci, x_next, aligned
    """
    s    = np.array([1., x_init[0], x_init[1]])
    hist = []

    for k in range(max_iter):
        s_ref, aligned = compute_s_ref(s)
        ci             = c_vec(s_ref)
        x_next         = solve_inner(s_ref) if aligned else None

        hist.append(dict(k=k, s_cur=s.copy(), s_ref=s_ref.copy(),
                         ci=ci, x_next=x_next, aligned=aligned))

        x1c, x2c = s[1], s[2]
        obj_c    = -2.*x1c*x2c
        if x_next is None:
            print(f"k={k}: ({x1c:.4f},{x2c:.4f}) obj={obj_c:.4f}  [sin solución]")
            break

        obj_n = -2.*x_next[0]*x_next[1]
        print(f"k={k}: ({x1c:.4f},{x2c:.4f}) obj={obj_c:.4f} "
              f"→ ({x_next[0]:.4f},{x_next[1]:.4f}) obj={obj_n:.4f}  aligned={aligned}")

        s_next = np.array([1., x_next[0], x_next[1]])
        rel_s  = np.linalg.norm(s_next-s) / max(1., np.linalg.norm(s))
        rel_o  = abs(obj_n-obj_c) / max(1., abs(obj_c))
        if rel_s < 1e-4 and rel_o < 1e-5:
            print(f"  ↳ Convergido en k={k}")
            s = s_next
            break
        s = s_next

    return hist


# ═══════════════════════════════════════════════════════════════════
# 3.  VISUALIZACIÓN
# ═══════════════════════════════════════════════════════════════════

def plot(hist, output='viz_inner_approx_st_e09.png'):
    """
    Un panel por iteración.  Cada panel muestra:
      • Región factible original  (azul claro)
      • Región del corte SOC      (amarillo claro)
      • Contornos del objetivo    (gris)
      • s_cur   rojo  ●
      • s_ref   flecha azul  (proyección 2D de [sr₁,sr₂])
      • s_next  estrella verde  ★
    """
    N   = len(hist)
    fig = plt.figure(figsize=(5.2*N, 5.8))
    gs  = fig.add_gridspec(1, N, wspace=0.28)

    RES = 450
    x1g, x2g = np.linspace(0.,1.,RES), np.linspace(0.,1.,RES)
    X1, X2   = np.meshgrid(x1g, x2g)

    # Campos fijos
    orig_field = 4*X1*X2 + 2*X1 + 2*X2    # ≤ 3 es factible
    obj_field  = -2.*X1*X2

    for idx, h in enumerate(hist):
        ax = fig.add_subplot(gs[0, idx])
        k, sc, sr, ci, xn = h['k'], h['s_cur'], h['s_ref'], h['ci'], h['x_next']
        xc = (sc[1], sc[2])                # coordenadas 2D de s_cur

        # ── Región factible original ──────────────────────────────
        ax.contourf(X1, X2, orig_field,
                    levels=[orig_field.min(), 3.],
                    colors=['#AED6F1'], alpha=0.45)
        ax.contour(X1, X2, orig_field,
                   levels=[3.], colors=['#1A5276'],
                   linewidths=2., linestyles='--')

        # ── Región del corte SOC ──────────────────────────────────
        if ci is not None:
            soc = soc_field_grid(X1, X2, ci)
            # Rellenamos donde el corte es factible (soc ≥ 0)
            soc_bin = np.where(soc >= 0, 1., 0.)
            if soc_bin.max() > soc_bin.min():          # hay frontera visible
                ax.contourf(X1, X2, soc_bin,
                            levels=[.5, 1.5],
                            colors=['#FAD7A0'], alpha=0.55)
                ax.contour(X1, X2, soc,
                           levels=[0.], colors=['#D35400'], linewidths=2.)

        # ── Contornos del objetivo ────────────────────────────────
        cs = ax.contour(X1, X2, obj_field,
                        levels=np.linspace(-0.50, -0.02, 10),
                        colors='#555555', linewidths=0.7, alpha=0.55)
        ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')

        # ── s_current ─────────────────────────────────────────────
        ax.scatter(*xc, color='#E74C3C', s=100, zorder=7,
                   edgecolors='#922B21', linewidths=1.4)
        ax.annotate(r'$s^{\mathrm{curr}}$', xy=xc,
                    xytext=(xc[0]+.025, xc[1]+.025),
                    fontsize=9.5, color='#922B21', fontweight='bold',
                    zorder=8)

        # ── Flecha s_ref (proyección 2D de [sr₁, sr₂]) ───────────
        #   s_ref ∈ R³ con ‖s_ref‖₂=1 está en espacio homogeneizado.
        #   Mostramos la dirección (sr₁,sr₂)/‖(sr₁,sr₂)‖ como flecha
        #   desde s_cur; indica hacia dónde apunta el eje del cono SOC
        #   en el plano (x₁,x₂).
        d2 = np.array([sr[1], sr[2]])
        dn = np.linalg.norm(d2)
        if dn > TOL_ZERO:
            d2 /= dn
            L   = 0.14
            tip = (xc[0]+d2[0]*L, xc[1]+d2[1]*L)
            ax.annotate('', xy=tip, xytext=xc,
                        arrowprops=dict(arrowstyle='->', color='#2471A3',
                                        lw=2.3, mutation_scale=16),
                        zorder=8)
            ax.annotate(r'$s^{\mathrm{ref}}$',
                        xy=(xc[0]+d2[0]*L*1.3, xc[1]+d2[1]*L*1.3),
                        fontsize=9.5, color='#2471A3', fontweight='bold',
                        zorder=8)

        # ── Próximo iterado (resultado del modelo interno) ─────────
        if xn is not None:
            ax.scatter(xn[0], xn[1], color='#1E8449', s=130,
                       marker='*', zorder=7,
                       edgecolors='#145A32', linewidths=1.)
            ax.annotate(r'$s^{\mathrm{next}}$', xy=(xn[0], xn[1]),
                        xytext=(xn[0]+.025, xn[1]-.055),
                        fontsize=9.5, color='#145A32', fontweight='bold',
                        zorder=8)
            # Trayectoria punteada s_cur → s_next
            ax.annotate('', xy=(xn[0],xn[1]), xytext=xc,
                        arrowprops=dict(arrowstyle='->', color='gray',
                                        lw=1.1, linestyle='dashed'),
                        zorder=6)

        # ── Óptimo teórico ─────────────────────────────────────────
        ax.scatter(.5, .5, color='gold', s=130, marker='D', zorder=6,
                   edgecolors='#B7950B', linewidths=1.3)
        ax.annotate('óptimo', xy=(.5,.5), xytext=(.53,.46),
                    fontsize=8, color='#7D6608')

        # ── Decoraciones ───────────────────────────────────────────
        ax.set_xlim(-.04, 1.04);  ax.set_ylim(-.04, 1.04)
        ax.set_aspect('equal');   ax.grid(True, alpha=0.22)
        ax.set_xlabel(r'$x_1$', fontsize=12)
        ax.set_ylabel(r'$x_2$', fontsize=12)
        ax.set_title(f'Iteración   $k = {k}$', fontsize=13, pad=8)

        # Valor objetivo actual en el título secundario
        obj_val = -2.*xc[0]*xc[1]
        ax.text(.02, .97, f'obj = {obj_val:.4f}',
                transform=ax.transAxes, fontsize=8.5,
                verticalalignment='top', color='#333333')

    # ── Leyenda compartida ─────────────────────────────────────────
    legend_elems = [
        mpatches.Patch(facecolor='#AED6F1', alpha=.7,
                       label='Región factible original'),
        mpatches.Patch(facecolor='#FAD7A0', alpha=.7,
                       label='Corte SOC (inner approx)'),
        mlines.Line2D([],[],color='#1A5276',lw=2,ls='--',
                      label='Frontera original'),
        mlines.Line2D([],[],color='#D35400',lw=2,
                      label='Frontera corte SOC'),
        mlines.Line2D([],[],marker='o',color='w',
                      markerfacecolor='#E74C3C',markersize=10,
                      label=r'$s^{\mathrm{curr}}$'),
        mlines.Line2D([],[],marker='*',color='w',
                      markerfacecolor='#1E8449',markersize=13,
                      label=r'$s^{\mathrm{next}}$'),
        mlines.Line2D([],[],marker='D',color='w',
                      markerfacecolor='gold',markersize=10,
                      label='Óptimo  ($x_1{=}x_2{=}0.5$, obj$=-0.5$)'),
        mlines.Line2D([],[],color='#2471A3',lw=2,
                      label=r'Dirección $s^{\mathrm{ref}}$ (proj. 2D)'),
    ]
    fig.legend(handles=legend_elems, loc='lower center', ncol=4,
               fontsize=9, bbox_to_anchor=(.5, -.04),
               framealpha=.9, edgecolor='#CCCCCC')

    fig.suptitle(
        'Inner Approximation — st\\_e09\n'
        r'$\min\ {-2x_1x_2}$    s.t.    $2x_1+2x_2+4x_1x_2 \leq 3$, '
        r'$\ x_1,x_2\in[0,1]$',
        fontsize=13, y=1.03
    )

    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f'\nFigura guardada en: {output}')
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# 4.  MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
             formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--iters', type=int,   default=3,
                    help='Número de iteraciones a visualizar (default: 3)')
    ap.add_argument('--x0',   type=float, nargs=2, default=[0.1, 0.4],
                    metavar=('X1','X2'),
                    help='Punto inicial (default: 0.1 0.4)')
    ap.add_argument('--out',  type=str,   default='viz_inner_approx_st_e09.png',
                    help='Nombre del archivo de salida (default: viz_inner_approx_st_e09.png)')
    args = ap.parse_args()

    np.set_printoptions(precision=4, suppress=True)

    print(f'Autovalores de H_c: {eigvals.round(4)}')
    print(f'Rango de Hneg (autovectores negativos): {Pneg.shape[1]}\n')
    print(f'Ejecutando inner approximation desde x0={args.x0} '
          f'por {args.iters} iteraciones...\n')

    hist = run(args.x0, max_iter=args.iters)
    plot(hist, output=args.out)
