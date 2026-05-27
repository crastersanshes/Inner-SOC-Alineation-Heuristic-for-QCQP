#!/usr/bin/env python3
"""
lp_visualize.py
Visualiza la región factible del modelo original vs. la aproximación interior SOC.
No requiere gurobipy: parsea los .lp directamente con regex.

Uso:
    python lp_visualize.py <original.lp> <innerModel_<inst>_<iter>.lp>

s_current (opcional): coloca un archivo .pts junto al inner LP:
    # innerModel_st_e18_3.pts
    s_current: 0.48 0.88
"""

# ──────────────────────────────────────────────────────────────────────────────
# IMPORTS
# sys   : accede a argv (argumentos de la línea de comandos) y a exit()
# os    : manejo de rutas y carpetas (path.join, makedirs, etc.)
# re    : expresiones regulares — para parsear el texto del LP
# numpy : arrays numéricos y operaciones vectorizadas sobre el grid
# matplotlib.use('Agg') : backend sin pantalla (no abre ventana, guarda directo a PNG)
# pyplot: API de alto nivel para dibujar figuras, ejes, contornos, etc.
# mpatches/mlines : para construir elementos de leyenda manualmente
# ──────────────────────────────────────────────────────────────────────────────
import sys
import os
import re
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines   as mlines


# ══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 1 — PARSER DE ARCHIVOS .LP (formato Gurobi)
# ══════════════════════════════════════════════════════════════════════════════

def lp_sections(filepath):
    """
    Lee el .lp y separa las líneas de 'Subject To' y 'Bounds'.

    Gurobi escribe el LP en secciones con palabras clave al inicio de línea.
    Esta función recorre el archivo detectando en qué sección estamos
    y acumula las líneas de cada sección.

    Retorna:
        constr_lines : lista de strings (una por restricción visible)
        bound_lines  : lista de strings (una por declaración de bound)
    """
    constr_lines = []
    bound_lines  = []
    section = None                          # sección actual: None, 'constr', 'bounds'

    with open(filepath) as f:
        for raw_line in f:
            s = raw_line.strip()            # elimina espacios y saltos de línea
            if not s or s.startswith('\\'):
                continue                    # salta líneas vacías y comentarios (\ ...)

            low = s.lower()
            # Detectar encabezados de sección
            if low.startswith('subject to') or low == 'st':
                section = 'constr'
                continue
            if low == 'bounds':
                section = 'bounds'
                continue
            if low in ('end', 'generals', 'binary', 'minimize', 'maximize'):
                section = None
                continue

            # Acumular en la sección correcta
            if section == 'constr':
                constr_lines.append(s)
            elif section == 'bounds':
                bound_lines.append(s)

    return constr_lines, bound_lines


def _join_continuation_lines(constr_lines):
    """
    Gurobi puede partir restricciones largas en varias líneas.
    Una línea de CONTINUACIÓN no empieza con 'nombre:'.
    Esta función las une en un solo string por restricción.
    """
    joined  = []
    current = ''
    for line in constr_lines:
        if re.match(r'^[a-zA-Z_]\w*\s*:', line):   # nueva restricción: empieza con nombre:
            if current:
                joined.append(current)
            current = line
        else:
            current += ' ' + line                   # continuación: se pega con espacio
    if current:
        joined.append(current)
    return joined


def _sign_coef(sign_str, num_str):
    """
    Convierte signo ('+' o '-') y string numérico a float.
    Si num_str está vacío, el coeficiente es 1.0 (ej: '+ x1' → +1.0).
    """
    val = float(num_str) if num_str else 1.0
    return -val if sign_str == '-' else val


def parse_linear_terms(text):
    """
    Extrae todos los términos lineales de un string como:
        '- 0.4798 x1 - 0.8773 x2 + L_aux_e1'
    Retorna dict {nombre_variable: coeficiente}.

    El regex captura grupos:
        grupo 1: signo   ('+', '-', o '')
        grupo 2: número  (puede ser vacío si el coef es 1)
        grupo 3: nombre  (letra/underscore + alfanumérico/underscore)
    """
    pat = re.compile(
        r'([+-]?)'                                    # signo opcional
        r'\s*'
        r'([\d]+(?:\.[\d]+)?(?:[eE][+-]?\d+)?)?'     # número flotante opcional
        r'\s*'
        r'([a-zA-Z_]\w*)'                             # nombre de variable (obligatorio)
    )
    # Palabras reservadas que no son variables
    RESERVED = {'s', 't', 'to', 'subject', 'end', 'bounds',
                'minimize', 'maximize', 'min', 'max'}
    result = {}
    for sign, num, var in pat.findall(text):
        if var.lower() in RESERVED:
            continue
        result[var] = result.get(var, 0.0) + _sign_coef(sign, num)
    return result


def parse_constraint(line):
    """
    Parsea una línea de restricción del LP. Ejemplos:
        'e3: - x1 + x2 <= 1'
        'e2: [ x1 ^2 + x2 ^2 ] <= 4'
        'L_def_e1: - 0.4798 x1 - 0.8773 x2 + L_aux_e1 = 0'
        'X_def_e1_2: X_e1_2 = 1'
        'Cut_SOC_e1: [ - L_aux_e1 ^2 + X_e1_2 ^2 ] <= 0'

    Retorna tupla:
        (name, lin_coeffs, sense, rhs, quad_terms)
        name       : str   — nombre de la restricción
        lin_coeffs : dict  — {varname: coef} parte lineal
        sense      : str   — '<=', '>=' o '='
        rhs        : float — lado derecho
        quad_terms : list  — [(coef, var1, var2)] parte cuadrática
    """
    # Extraer el nombre (todo hasta el ':')
    nm = re.match(r'^([a-zA-Z_]\w*)\s*:', line)
    if not nm:
        return None
    name = nm.group(1)
    rest = line[nm.end():].strip()      # todo lo que viene después del nombre:

    # Encontrar el sense (<=, >=, =) y el RHS al final de la línea
    sm = re.search(r'(<=|>=|=)\s*(-?[\d.eE+-]+)\s*$', rest)
    if not sm:
        return None
    sense = sm.group(1)
    rhs   = float(sm.group(2))
    expr  = rest[:sm.start()].strip()  # expresión del LHS sin el sense y RHS

    # ── Separar parte cuadrática (dentro de [ ... ]) ─────────────────────────
    quad_terms = []
    qm = re.search(r'\[(.*?)\]', expr, re.DOTALL)   # re.DOTALL: '.' también captura '\n'
    lin_text = expr                                   # por defecto todo es lineal

    if qm:
        quad_text = qm.group(1)
        # Quitar los corchetes del texto lineal
        lin_text = expr[:qm.start()] + expr[qm.end():]

        # Gurobi escribe 'var ^2' — lo normalizamos a 'var * var'
        quad_norm = re.sub(r'([a-zA-Z_]\w*)\s*\^2', r'\1 * \1', quad_text)

        # Parsear pares: 'sign? coef? var1 * var2'
        qpat = re.compile(
            r'([+-]?)\s*([\d]+(?:\.[\d]+)?(?:[eE][+-]?\d+)?)?\s*'
            r'([a-zA-Z_]\w*)\s*\*\s*([a-zA-Z_]\w*)'
        )
        for sign, num, v1, v2 in qpat.findall(quad_norm):
            quad_terms.append((_sign_coef(sign, num), v1, v2))

    lin_coeffs = parse_linear_terms(lin_text)
    return name, lin_coeffs, sense, rhs, quad_terms


def parse_bounds(bound_lines):
    """
    Parsea las líneas de la sección Bounds.
    Formatos reconocidos:
        '-2 <= x1 <= 2'   → (lb, ub)
        'X_e1_2 free'     → (-inf, +inf)
    Retorna dict {varname: (lb, ub)}.
    """
    bounds = {}
    for line in bound_lines:
        if 'free' in line.lower():
            m = re.search(r'([a-zA-Z_]\w*)', line)
            if m:
                bounds[m.group(1)] = (-np.inf, np.inf)
            continue

        # Caso 'lb <= var <= ub'
        m = re.match(
            r'(-?[\d.eE+-]+)\s*<=\s*([a-zA-Z_]\w*)\s*<=\s*(-?[\d.eE+-]+)',
            line
        )
        if m:
            bounds[m.group(2)] = (float(m.group(1)), float(m.group(3)))

    return bounds


def load_lp(filepath):
    """
    Función principal de carga: une todo el pipeline de parsing.
    Retorna (constraints, bounds):
        constraints: list de (name, lin, sense, rhs, quad)
        bounds: dict {varname: (lb, ub)}
    """
    constr_lines, bound_lines = lp_sections(filepath)
    joined = _join_continuation_lines(constr_lines)

    constraints = []
    for line in joined:
        parsed = parse_constraint(line)
        if parsed:
            constraints.append(parsed)

    bounds = parse_bounds(bound_lines)
    return constraints, bounds


# ══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 2 — EVALUACIÓN DE RESTRICCIONES EN EL GRID 2D
# ══════════════════════════════════════════════════════════════════════════════

# Prefijos que identifican restricciones de variables auxiliares del SOC.
# Estas NO son restricciones del problema original; las manejamos aparte.
AUX_PREFIXES = ('L_def_', 'X_def_', 'Cut_SOC_', 'Epigraph_')


def grid_of_var(varname, X1, X2, n1, n2):
    """
    Dado un nombre de variable, retorna el array de grid que le corresponde.
    Solo x1 y x2 tienen arrays 2D; el resto se trata como cero.
    """
    if varname == n1: return X1
    if varname == n2: return X2
    return 0.0          # variable auxiliar → contribuye 0 al valor en el grid


def eval_on_grid(lin_coeffs, X1, X2, n1, n2):
    """
    Evalúa la suma de términos lineales sobre el grid.
    Ignora cualquier variable que no sea n1 o n2.
    Ejemplo: {'x1': -0.48, 'x2': -0.88, 'L_aux_e1': 1.0}
             → -0.48*X1 - 0.88*X2  (L_aux_e1 se ignora)
    """
    val = np.zeros_like(X1, dtype=float)
    val += lin_coeffs.get(n1, 0.0) * X1   # contribución de x1
    val += lin_coeffs.get(n2, 0.0) * X2   # contribución de x2
    return val


def eval_lhs(lin_coeffs, quad_terms, X1, X2, n1, n2):
    """Evalúa el LHS de una restricción sobre el grid."""
    val = np.zeros_like(X1, dtype=float)
    for coef, v1, v2 in quad_terms:
        val += coef * grid_of_var(v1, X1, X2, n1, n2) * grid_of_var(v2, X1, X2, n1, n2)
    val += eval_on_grid(lin_coeffs, X1, X2, n1, n2)
    return val


def feasible_mask(constraints, bounds, X1, X2, n1, n2, skip_aux=True):
    """
    Evalúa todas las restricciones del modelo sobre el grid (X1, X2).
    Retorna una máscara booleana: True donde el punto es factible.

    skip_aux=True: salta las restricciones auxiliares del SOC (L_def_*, X_def_*, etc.)
                   para el inner model (se evalúan por separado en soc_mask).
    skip_aux=False: evalúa todo (para el modelo original que no tiene aux vars).
    """
    mask = np.ones(X1.shape, dtype=bool)   # empieza asumiendo factibilidad total
    tol  = 1e-6                            # tolerancia numérica para desigualdades

    # ── 1. Bounds de las variables reales ───────────────────────────────────
    for var, (lb, ub) in bounds.items():
        if var == n1:
            if np.isfinite(lb): mask &= X1 >= lb - tol  # &= es AND elemento a elemento
            if np.isfinite(ub): mask &= X1 <= ub + tol
        elif var == n2:
            if np.isfinite(lb): mask &= X2 >= lb - tol
            if np.isfinite(ub): mask &= X2 <= ub + tol

    # ── 2. Restricciones (lineales y cuadráticas) ───────────────────────────
    for name, lin, sense, rhs, quad in constraints:
        # Saltar restricciones auxiliares si se pide
        if skip_aux and any(name.startswith(p) for p in AUX_PREFIXES):
            continue

        # Valor en el grid: parte cuadrática + parte lineal
        val = np.zeros_like(X1, dtype=float)

        for coef, v1, v2 in quad:
            # coef * v1 * v2 — solo cuenta si v1 y v2 son n1 o n2
            G1 = grid_of_var(v1, X1, X2, n1, n2)
            G2 = grid_of_var(v2, X1, X2, n1, n2)
            val += coef * G1 * G2

        val += eval_on_grid(lin, X1, X2, n1, n2)

        # Aplicar el sense
        if   sense == '<=': mask &= val <= rhs + tol
        elif sense == '>=': mask &= val >= rhs - tol
        else:               mask &= np.abs(val - rhs) <= tol * 100   # igualdad

    return mask


def soc_mask(constraints, X1, X2, n1, n2):
    """
    Reconstruye y evalúa los cortes SOC en el espacio (n1, n2).

    En el LP, cada corte SOC (para una restricción no convexa 'qc') tiene la forma:
        L_def_<qc>  : a1*x1 + a2*x2 + L_aux = 0     → L = -a1*x1 - a2*x2
                      (los coefs de x están NEGADOS en el LHS)
        X_def_<qc>_k: b1*x1 + b2*x2 + Xk    = rhs   → Xk = rhs - b1*x1 - b2*x2
        Cut_SOC_<qc>: [ -L^2 + X0^2 + X1^2 + ...] <= 0  → sum(Xk^2) <= L^2

    Sustituimos L y Xk por sus expresiones en x1, x2 y evaluamos en el grid.
    """
    mask = np.ones(X1.shape, dtype=bool)
    tol  = 1e-6

    # Índice rápido de constraints por nombre para búsqueda O(1)
    by_name = {name: (lin, sense, rhs, quad)
               for name, lin, sense, rhs, quad in constraints}

    # Detectar los nombres de QC con cortes SOC: busca variables L_aux_*
    # Miramos las constraints L_def_<qc> para extraer los nombres
    qc_names = set()
    for name, *_ in constraints:
        if name.startswith('L_def_'):
            qc_names.add(name[len('L_def_'):])   # extrae sufijo (el nombre de la QC)

    for qc in qc_names:
        # ── Extraer L = rhs_L + L_x1*x1 + L_x2*x2 ──────────────────────────
        entry = by_name.get('L_def_' + qc)
        if entry is None:
            continue
        l_lin, _, l_rhs, _ = entry
        # La constraint es:  (coef_x1)*x1 + (coef_x2)*x2 + L_aux = l_rhs
        # → L_aux = l_rhs - coef_x1*x1 - coef_x2*x2
        # Negamos porque están en el LHS:
        L_x1 = -l_lin.get(n1, 0.0)
        L_x2 = -l_lin.get(n2, 0.0)
        L = l_rhs + L_x1 * X1 + L_x2 * X2     # valor de L en el grid

        # ── Acumular sum(Xk^2) buscando X_def_<qc>_* por prefijo ────────────
        # El índice no siempre comienza en 0 (Gurobi puede usar índices como _2)
        x_entries = [
            (lin2, rhs2)
            for name2, lin2, _, rhs2, _ in constraints
            if name2.startswith(f'X_def_{qc}_')
        ]
        if not x_entries:
            continue                    # no se encontraron componentes, saltar

        sum_sq = np.zeros_like(X1, dtype=float)
        for x_lin, x_rhs in x_entries:
            Xk_x1 = -x_lin.get(n1, 0.0)
            Xk_x2 = -x_lin.get(n2, 0.0)
            Xk    = x_rhs + Xk_x1 * X1 + Xk_x2 * X2
            sum_sq += Xk ** 2

        # SOC original: sum(Xk^2) <= L^2  CON  L >= 0
        # (el cono requiere que el RHS del cono sea no negativo)
        mask &= (sum_sq <= L**2 + tol) & (L >= -tol)

    return mask


def extract_sref_points(constraints, n1, n2):
    """
    Recupera los puntos s_ref aproximados de los cortes SOC.

    Para cada L_def, el gradiente del corte es (L_x1, L_x2) normalizado.
    Para restricciones circulares (x1^2+x2^2 >= r^2), el punto s_ref
    en el plano (x1, x2) está exactamente en la dirección del gradiente
    sobre la frontera del círculo interior.

    Retorna lista de (dir_x1, dir_x2) — vectores unitarios.
    """
    dirs = []
    for name, lin, *_ in constraints:
        if name.startswith('L_def_'):
            a1 = -lin.get(n1, 0.0)    # negado: coef de x1 en la definición de L
            a2 = -lin.get(n2, 0.0)
            norm = np.hypot(a1, a2)    # np.hypot(a,b) = sqrt(a^2+b^2), más seguro
            if norm > 1e-12:
                dirs.append((a1 / norm, a2 / norm))
    return dirs


# ══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 3 — VISUALIZACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def plot_and_save(mask_orig, mask_inner, X1, X2,
                  sref_dirs, s_current, s_new,
                  orig_constrs, inner_constrs,
                  n1, n2, inst_name, iteration, out_path):
    """
    Genera la figura y la guarda en out_path.

    contourf: rellena las áreas donde la máscara (convertida a float) está
              entre los niveles dados. mask.astype(float) da 0.0 (infactible)
              o 1.0 (factible). Con levels=[0.5, 1.5] solo rellena donde vale 1.

    contour:  dibuja la curva de nivel 0.5 — la frontera entre 0 y 1.
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    # ── Región factible original (azul) ──────────────────────────────────────
    ax.contourf(X1, X2,
                mask_orig.astype(float),       # True→1.0, False→0.0
                levels=[0.5, 1.5],             # rellena donde vale ≈ 1
                colors=['#AED6F1'],            # azul claro
                alpha=0.50)                    # transparencia 50%
    ax.contour(X1, X2,
               mask_orig.astype(float),
               levels=[0.5],                   # curva en la frontera
               colors=['#1A5276'],             # azul oscuro
               linewidths=2.0)

    # ── Aproximación interior (naranja) ──────────────────────────────────────
    ax.contourf(X1, X2,
                mask_inner.astype(float),
                levels=[0.5, 1.5],
                colors=['#FDEBD0'],            # naranja muy claro
                alpha=0.80)
    ax.contour(X1, X2,
               mask_inner.astype(float),
               levels=[0.5],
               colors=['#D35400'],             # naranja oscuro
               linewidths=2.0,
               linestyles='--')               # línea punteada para distinguir

    # ── Contornos individuales de cada restricción ───────────────────────────
    # Se dibuja la curva de nivel LHS = RHS para cada restricción,
    # independientemente de si el punto es factible o no.
    for name, lin, sense, rhs, quad in orig_constrs:
        if any(name.startswith(p) for p in AUX_PREFIXES):
            continue
        val = eval_lhs(lin, quad, X1, X2, n1, n2)
        ax.contour(X1, X2, val, levels=[rhs],
                   colors=['#1A5276'], linewidths=0.7, alpha=0.4)

    for name, lin, sense, rhs, quad in inner_constrs:
        if any(name.startswith(p) for p in AUX_PREFIXES):
            continue
        val = eval_lhs(lin, quad, X1, X2, n1, n2)
        ax.contour(X1, X2, val, levels=[rhs],
                   colors=['#D35400'], linewidths=0.7, alpha=0.4, linestyles='--')

    # ── s_ref: dirección del gradiente del corte SOC ──────────────────────────
    # La dirección (d1, d2) es el vector unitario del gradiente de L.
    # Para restricciones circulares, el punto s_ref en x-space es exactamente
    # (d1, d2) — el punto de tangencia sobre el círculo interior.
    for d1, d2 in sref_dirs:
        ax.scatter(d1, d2,
                   color='#2471A3',            # azul medio
                   s=130,                      # tamaño del marcador (puntos^2)
                   marker='D',                 # diamante
                   zorder=7,                   # capa de dibujo (más alto = encima)
                   edgecolors='#1A5276',
                   linewidths=1.5,
                   label=r'$s_{\mathrm{ref}}$')

        # Flecha desde el origen indicando la dirección del gradiente
        ax.annotate('',
                    xy=(d1 * 0.55, d2 * 0.55),     # punta de la flecha
                    xytext=(0.0, 0.0),              # origen de la flecha
                    arrowprops=dict(
                        arrowstyle='->',
                        color='#2471A3',
                        lw=1.8,
                        mutation_scale=14))          # tamaño de la punta

        # Etiqueta junto al punto s_ref
        ax.annotate(r'$s_{\mathrm{ref}}$',
                    xy=(d1, d2),
                    xytext=(d1 + 0.08, d2 + 0.06),
                    fontsize=9.5,
                    color='#1A5276',
                    fontweight='bold')

    # ── s_current: ancla del SOC (iterado de entrada a esta iteración) ──────────
    if s_current is not None:
        ax.scatter(*s_current,
                   color='#27AE60',            # verde
                   s=140,
                   zorder=8,
                   marker='o',
                   edgecolors='#1E8449',
                   linewidths=1.5)
        ax.annotate(r'$s_{\mathrm{current}}$',
                    xy=s_current,
                    xytext=(s_current[0] + 0.08, s_current[1] + 0.06),
                    fontsize=9.5,
                    color='#1E8449',
                    fontweight='bold')

    # ── s_new: solución encontrada por el inner model ────────────────────────
    if s_new is not None:
        ax.scatter(*s_new,
                   color='#E74C3C',            # rojo
                   s=140,
                   zorder=8,
                   marker='o',
                   edgecolors='#922B21',
                   linewidths=1.5)
        ax.annotate(r'$s_{\mathrm{new}}$',
                    xy=s_new,
                    xytext=(s_new[0] + 0.08, s_new[1] + 0.06),
                    fontsize=9.5,
                    color='#922B21',
                    fontweight='bold')

    # ── Flecha s_current → s_new (movimiento del iterado) ───────────────────
    if s_current is not None and s_new is not None:
        ax.annotate('',
                    xy=s_new,
                    xytext=s_current,
                    arrowprops=dict(
                        arrowstyle='->',
                        color='gray',
                        lw=1.4,
                        linestyle='dashed'))

    # ── Decoraciones del eje ─────────────────────────────────────────────────
    ax.axhline(0, color='k', linewidth=0.6, zorder=1)   # eje x
    ax.axvline(0, color='k', linewidth=0.6, zorder=1)   # eje y
    ax.grid(True, linestyle=':', alpha=0.30, zorder=0)
    ax.set_aspect('equal')           # que x e y tengan la misma escala
    ax.set_xlabel(n1, fontsize=12)
    ax.set_ylabel(n2, fontsize=12)
    ax.set_title(f'{inst_name}  —  Iteración {iteration}', fontsize=13, pad=10)

    # ── Leyenda ──────────────────────────────────────────────────────────────
    # mpatches.Patch: cuadradito de color para regiones
    # mlines.Line2D:  símbolo de línea/marcador personalizado
    legend_elems = [
        mpatches.Patch(facecolor='#AED6F1', edgecolor='#1A5276',
                       alpha=0.7, label='Región factible original'),
        mpatches.Patch(facecolor='#FDEBD0', edgecolor='#D35400',
                       alpha=0.9, label=f'Aprox. interior (iter {iteration})'),
        mlines.Line2D([], [], marker='D', color='w',
                      markerfacecolor='#2471A3', markersize=9,
                      label=r'$s_{\mathrm{ref}}$ (punto de tangencia)'),
    ]
    if s_current is not None:
        legend_elems.append(
            mlines.Line2D([], [], marker='o', color='w',
                          markerfacecolor='#27AE60', markersize=9,
                          label=r'$s_{\mathrm{current}}$ (ancla SOC)'))
    if s_new is not None:
        legend_elems.append(
            mlines.Line2D([], [], marker='o', color='w',
                          markerfacecolor='#E74C3C', markersize=9,
                          label=r'$s_{\mathrm{new}}$ (solución inner)'))
    ax.legend(handles=legend_elems, loc='upper right',
              fontsize=9, framealpha=0.9)

    # ── Guardar ──────────────────────────────────────────────────────────────
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    # bbox_inches='tight': recorta márgenes blancos sobrantes
    plt.close(fig)    # libera memoria (importante en bucles o ejecuciones largas)


# ══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 4 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # sys.argv es una lista: [nombre_script, arg1, arg2, ...]
    if len(sys.argv) < 3:
        print("Uso: python lp_visualize.py <original.lp> <innerModel_<inst>_<iter>.lp>")
        sys.exit(1)

    original_path = sys.argv[1]
    inner_path    = sys.argv[2]

    # ── Extraer nombre de instancia e iteración del nombre del archivo ────────
    # El archivo sigue el patrón:  innerModel_<inst>_<iter>.lp
    # re.match(pattern, string): busca el patrón al INICIO del string
    # Grupos: (.+?) captura inst (lazy: mínimo necesario), (\d+) captura número
    basename = os.path.basename(inner_path)      # 'innerModel_st_e18_3.lp'
    m = re.match(r'innerModel_(.+?)_(\d+)\.lp$', basename)
    if not m:
        print(f"Error: '{basename}' no tiene el formato innerModel_<inst>_<iter>.lp")
        sys.exit(1)
    inst_name = m.group(1)    # 'st_e18'
    iteration = m.group(2)    # '3'
    print(f"Instancia: {inst_name}  |  Iteración: {iteration}")

    # ── Cargar ambos LP ───────────────────────────────────────────────────────
    print("Cargando LP original...")
    orig_constrs, orig_bounds = load_lp(original_path)

    print("Cargando LP inner model...")
    inner_constrs, inner_bounds = load_lp(inner_path)

    # ── Detectar variables de decisión (excluir auxiliares) ───────────────────
    # Variables auxiliares introducidas por el solver: L_aux_*, X_*, z, nu
    AUX_VAR_PREFIXES = ('L_aux_', 'X_', 'z', 'nu')
    real_vars = sorted(
        v for v in orig_bounds
        if not any(v.startswith(p) for p in AUX_VAR_PREFIXES)
    )
    if len(real_vars) < 2:
        # Fallback: inferir desde las restricciones si bounds no alcanza
        var_in_constrs = set()
        for _, lin, _, _, quad in orig_constrs:
            var_in_constrs.update(lin.keys())
            for _, v1, v2 in quad:
                var_in_constrs.update([v1, v2])
        real_vars = sorted(
            v for v in var_in_constrs
            if not any(v.startswith(p) for p in AUX_VAR_PREFIXES)
        )
    if len(real_vars) < 2:
        print("Error: no se encontraron al menos 2 variables de decisión.")
        sys.exit(1)

    n1, n2 = real_vars[0], real_vars[1]
    print(f"Variables de los ejes: {n1}, {n2}")

    # ── Construir el grid de evaluación ──────────────────────────────────────
    # np.linspace(a, b, n): n puntos igualmente espaciados entre a y b
    # np.meshgrid(xs, ys): genera dos matrices 2D — X1[i,j]=xs[j], X2[i,j]=ys[i]
    lb1, ub1 = orig_bounds.get(n1, (-3.0, 3.0))
    lb2, ub2 = orig_bounds.get(n2, (-3.0, 3.0))
    if not np.isfinite(lb1): lb1 = -3.0
    if not np.isfinite(ub1): ub1 =  3.0
    if not np.isfinite(lb2): lb2 = -3.0
    if not np.isfinite(ub2): ub2 =  3.0

    margin = 0.5    # margen visual fuera de los bounds
    xs1 = np.linspace(lb1 - margin, ub1 + margin, 600)
    xs2 = np.linspace(lb2 - margin, ub2 + margin, 600)
    X1, X2 = np.meshgrid(xs1, xs2)    # ambos son arrays 600×600

    # ── Evaluar factibilidad en el grid ──────────────────────────────────────
    print("Evaluando región original...")
    mask_orig  = feasible_mask(orig_constrs, orig_bounds,
                               X1, X2, n1, n2, skip_aux=False)

    print("Evaluando base del inner model (sin SOC)...")
    mask_base  = feasible_mask(inner_constrs, inner_bounds,
                               X1, X2, n1, n2, skip_aux=True)

    print("Evaluando cortes SOC...")
    mask_soc_  = soc_mask(inner_constrs, X1, X2, n1, n2)

    # La región del inner model es la intersección de ambas
    mask_inner = mask_base & mask_soc_

    # ── Recuperar s_ref (aproximado desde L_def) ─────────────────────────────
    sref_dirs = extract_sref_points(inner_constrs, n1, n2)

    # ── Leer s_current desde archivo .pts (opcional) ─────────────────────────
    # El C++ puede generar este archivo junto al LP con:
    #   std::ofstream pts(lp_path.replace(".lp", ".pts"));
    #   pts << "s_current: " << x1 << " " << x2 << "\n";
    s_current = None
    s_new     = None
    pts_path  = inner_path.replace('.lp', '.pts')
    if os.path.exists(pts_path):
        with open(pts_path) as f:
            for line in f:
                if line.startswith('s_current:'):
                    vals = list(map(float, line.split(':')[1].split()))
                    if len(vals) >= 2:
                        s_current = (vals[0], vals[1])
                        print(f"s_current leído: {s_current}")
                elif line.startswith('s_new:'):
                    vals = list(map(float, line.split(':')[1].split()))
                    if len(vals) >= 2:
                        s_new = (vals[0], vals[1])
                        print(f"s_new leído: {s_new}")

    # ── Determinar ruta de salida ─────────────────────────────────────────────
    # Extraer "<branch>_<timestamp>" desde la ruta del inner LP.
    # La ruta sigue la convención: .../LOGS/<branch_ts>/EXECUTION_LP/innerModel_*.lp
    # os.path.normpath: normaliza separadores, os.sep: '/' en Linux
    path_parts = os.path.normpath(os.path.abspath(inner_path)).split(os.sep)
    try:
        logs_idx  = path_parts.index('LOGS')
        branch_ts = path_parts[logs_idx + 1]
    except (ValueError, IndexError):
        branch_ts = 'visualization'   # fallback si la ruta no sigue la convención

    # __file__: ruta del script actual; dirname da la carpeta que lo contiene
    script_dir = os.path.dirname(os.path.abspath(__file__))
    vis_dir    = os.path.join(script_dir, 'Visualization', branch_ts)
    os.makedirs(vis_dir, exist_ok=True)
    out_path   = os.path.join(vis_dir, f'{inst_name}_iter{iteration}.png')

    # ── Generar y guardar la figura ───────────────────────────────────────────
    print("Generando figura...")
    plot_and_save(mask_orig, mask_inner, X1, X2,
                  sref_dirs, s_current, s_new,
                  orig_constrs, inner_constrs,
                  n1, n2, inst_name, iteration, out_path)

    print(f"Guardado: {out_path}")
    subprocess.run(['feh', out_path])


# El bloque '__main__' se ejecuta solo cuando corres el script directamente.
# Si otro script importa este módulo, main() no se llama automáticamente.
if __name__ == '__main__':
    main()
