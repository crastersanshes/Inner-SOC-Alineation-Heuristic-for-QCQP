(* ============================================================
   viz_inner_approx.wl
   Visualización del algoritmo Inner Approximation — st_e09

   Problema:
       min  -2 x1 x2
       s.t.  4 x1 x2 + 2 x1 + 2 x2 <= 3
             0 <= x1, x2 <= 1

   Uso (desde Mathematica):
       Get["viz_inner_approx.wl"]

   O bien: abre el archivo como notebook y evalúa con Shift+Enter.
   ============================================================ *)

(* ---- Parámetros configurables ---- *)
x0      = {0.05, 0.05};   (* punto inicial en (x1, x2) *)
maxIter = 5;
outFile = "viz_inner_approx_mathematica.png";
TOLeig  = 1*^-6;
TOLzero = 1*^-9;
TOLfeas = 1*^-6;
TOLsref = 0.9;             (* umbral coseno para SREFVerification *)
xRange  = {-0.05, 1.15};   (* rango de graficación *)


(* ===================================================
   1.  MATRICES HOMOGENEIZADAS  (s = [1, x1, x2])
   ===================================================
   Una forma cuadrática  f(x) = c + b^T x + x^T Q x
   se escribe como  s^T H s  con:
       H[1,1] = c,  H[1,j] = H[j,1] = b[j-1]/2  (j>=2),  H[i,j] = Q[i-1,j-1]

   Restricción: 4 x1 x2 + 2 x1 + 2 x2 - 3 <= 0
     c = -3, b = [2, 2], Q = {{0,2},{2,0}}
*)
Hc = {{-3., 1., 1.},
      { 1., 0., 2.},
      { 1., 2., 0.}};

(*  Objetivo: -2 x1 x2
      c = 0, b = [0,0], Q = {{0,-1},{-1,0}}  *)
Hobj = {{ 0., 0.,  0.},
        { 0., 0., -1.},
        { 0.,-1.,  0.}};


(* ===================================================
   2.  DESCOMPOSICIÓN ESPECTRAL   Hc = Hpos - Hneg
   ===================================================
   Eigensystem devuelve {autovalores, autovectores-como-filas}.
   Ordenamos de menor a mayor autovalor para reproducir
   el orden que usa scipy.linalg.eigh() en Python.
*)
{evals, evecRows} = Eigensystem[N[Hc]];

(* Ordena ascendente *)
ord      = Ordering[evals];
evals    = evals[[ord]];
evecRows = evecRows[[ord]];

(* P: columnas = autovectores *)
P = Transpose[evecRows];

Hpos = P . DiagonalMatrix[Map[Max[#, 0.] &, evals]] . Transpose[P];
Hneg = P . DiagonalMatrix[Map[Max[-#, 0.] &, evals]] . Transpose[P];

(* Pneg: columnas asociadas a autovalores negativos *)
negIdx = Flatten[Position[evals, e_ /; e < -TOLeig]];
Pneg   = P[[All, negIdx]];

Print["Autovalores de Hc: ", NumberForm[evals, {5, 4}]];
Print["dim ran(Hneg): ",     Length[negIdx]];


(* ===================================================
   3.  FUNCIONES DEL ALGORITMO
   =================================================== *)

(*
   computeSref[sCur]
   -----------------
   Proyecta el gradiente del objetivo sobre ran(Hneg)
   y normaliza a norma euclidiana 1.
   Equivale a la parte analítica de computeIndividualRef().
*)
computeSref[sCur_] := Module[{gradObj, raw, nrm},
    gradObj = 2. Hobj . sCur;
    raw     = Pneg . (Transpose[Pneg] . gradObj);
    nrm     = Norm[raw];
    If[nrm < TOLzero, Return[sCur]];
    raw / nrm
];

(*
   srefOK[sCur, sProbe]
   --------------------
   Devuelve True si el ángulo entre sProbe y sCur es mayor al
   umbral  arccos(TOLsref) ≈ 25.8° (con TOLsref = 0.9).
   Equivale a SREFVerification().
*)
srefOK[sCur_, sProbe_] := Module[{denom, cosT},
    denom = Norm[sProbe] * Norm[sCur];
    If[denom < TOLzero, Return[False]];
    cosT = (sProbe . sCur) / denom;
    cosT < TOLsref   (* True => ángulo suficiente => usar sProbe *)
];

(*
   feasibleQ[sCur, sProbe, Ci]
   ---------------------------
   Comprueba la condición de factibilidad del corte SOC:
       (Hneg · sCur)^T sProbe / sqrt(sProbe^T Hneg sProbe)  >=  Ci
   Si sCur viola la restricción original, devuelve True (skip).
*)
feasibleQ[sCur_, sProbe_, Ci_] := Module[
    {sHpos, sHneg, num, den},
    sHpos = Max[0., sCur . Hpos . sCur];
    sHneg = Max[0., sCur . Hneg . sCur];
    If[sHpos > sHneg + TOLfeas, Return[True]];   (* sCur viola original -> skip *)
    den = Sqrt[Max[0., sProbe . Hneg . sProbe]];
    If[den < TOLzero, Return[False]];
    num = (Hneg . sCur) . sProbe;
    (num / den) >= Ci
];

(*
   computeIndividualRef[sCur]
   --------------------------
   Réplica completa de computeIndividualRef():
   1. Calcula sRef analítico.
   2. Si es factible Y pasa SREFVerification → devuelve sRef.
   3. Si no: bisección entre sRef y sCur.
   4. Si el mejor candidato no pasa SREFVerification → devuelve sCur.
*)
computeIndividualRef[sCur_] := Module[
    {Ci, sRef, sProbe, aLo, aHi, aMid, cand, nrm},
    Ci   = Sqrt[Max[0., sCur . Hpos . sCur]];
    sRef = computeSref[sCur];

    If[feasibleQ[sCur, sRef, Ci] && srefOK[sCur, sRef], Return[sRef]];

    (* Bisección: interpola entre sRef (alpha=1) y sCur (alpha=0) *)
    aLo = 0.; aHi = 1.; sProbe = sCur;
    Do[
        aMid = (aLo + aHi) / 2.;
        cand = aMid sRef + (1. - aMid) sCur;
        nrm  = Norm[cand];
        If[nrm < TOLzero, Break[]];
        cand /= nrm;
        If[feasibleQ[sCur, cand, Ci],
            aLo = aMid; sProbe = cand,
            aHi = aMid],
        {20}
    ];

    If[srefOK[sCur, sProbe], sProbe, sCur]
];

(*
   gradVec[sRef]
   -------------
   Vector orientador del cono:
       c_i = Hneg · sRef / sqrt(sRef^T Hneg sRef)
   (normalización Hneg, igual que freeSetGenerator::computeGradient)
*)
gradVec[sRef_] := Module[{gradRaw, nrm},
    gradRaw = Hneg . sRef;
    nrm     = Sqrt[Max[0., sRef . Hneg . sRef]];
    If[nrm < TOLzero, gradRaw, gradRaw / nrm]
];

(*
   solveInner[sCur]
   ----------------
   Resuelve el modelo interno:
       min  -2 x1 x2
       s.t. (ci^T s)^2 >= s^T Hpos s     (corte SOC)
            ci^T s >= 0
            0 <= x1, x2 <= 1
   Retorna {sNext, sRef, ci}.
*)
solveInner[sCur_] := Module[
    {sRef, ci, s, sol, x1sol, x2sol},
    sRef = computeIndividualRef[sCur];
    ci   = gradVec[sRef];
    s    = {1., x1, x2};  (* vector homogéneo simbólico *)

    sol = NMinimize[
        {-2. x1 x2,
         (ci . s)^2 - s . Hpos . s >= 0.,
         ci . s >= 0.,
         0. <= x1 <= 1.,
         0. <= x2 <= 1.},
        {x1, x2},
        Method -> "DifferentialEvolution"
    ];

    x1sol = x1 /. sol[[2]];
    x2sol = x2 /. sol[[2]];

    {{1., x1sol, x2sol}, sRef, ci}    (* {sNext, sRef, ci} *)
];


(* ===================================================
   4.  LOOP DE ITERACIONES
   =================================================== *)
sCur    = Prepend[x0, 1.];
history = {};

Do[
    {sNext, sRef, ci} = solveInner[sCur];
    AppendTo[history, {sCur, sRef, ci, sNext}];

    Print[
        "k=", Length[history]-1,
        "  sCur=(", NumberForm[sCur[[2]], {5,4}], ", ", NumberForm[sCur[[3]], {5,4}], ")",
        "  sNext=(", NumberForm[sNext[[2]], {5,4}], ", ", NumberForm[sNext[[3]], {5,4}], ")",
        "  obj=", NumberForm[-2. sNext[[2]] sNext[[3]], {6,4}]
    ];

    If[Norm[sNext - sCur] < 1*^-4,
        Print["  ↳ Convergido en k=", Length[history]-1];
        Break[]
    ];
    sCur = sNext,
    {maxIter}
];


(* ===================================================
   5.  GRAFICACIÓN
   =================================================== *)

(*
   makePanel[k, entry]
   -------------------
   Genera un panel para la iteración k con:
     - Región factible original (azul, 4x1x2+2x1+2x2<=3)
     - Región del corte SOC (amarillo, ci^T s >= sqrt(s^T Hpos s))
     - Curvas de nivel del objetivo (-2 x1 x2)
     - Punto rojo: s_current
     - Flecha azul: dirección de s_ref (proyección 2D)
     - Estrella verde: s_next
     - Diamante dorado: óptimo teórico (0.5, 0.5)
*)
makePanel[k_, entry_] := Module[
    {sCur, sRef, ci, sNext, x1c, x2c, x1n, x2n, dir2D,
     rFeas, rSOC, rObj, gPts},

    {sCur, sRef, ci, sNext} = entry;
    x1c  = sCur[[2]];  x2c = sCur[[3]];
    x1n  = sNext[[2]]; x2n = sNext[[3]];

    (* Dirección 2D de s_ref, normalizada *)
    dir2D = With[{v = {sRef[[2]], sRef[[3]]}},
        If[Norm[v] < TOLzero, {1., 0.}, Normalize[v]]
    ];

    (* Región factible: 4 x1 x2 + 2 x1 + 2 x2 <= 3 *)
    rFeas = RegionPlot[
        4. x1 x2 + 2. x1 + 2. x2 <= 3.,
        {x1, xRange[[1]], xRange[[2]]},
        {x2, xRange[[1]], xRange[[2]]},
        PlotStyle     -> Directive[Opacity[0.22], RGBColor[0.25, 0.5, 1.]],
        BoundaryStyle -> Directive[RGBColor[0., 0.3, 0.9], Thick],
        PlotPoints    -> 70
    ];

    (* Región SOC cut: (ci^T s)^2 >= s^T Hpos s  AND  ci^T s >= 0 *)
    rSOC = RegionPlot[
        (ci . {1., x1, x2})^2 >= {1., x1, x2} . Hpos . {1., x1, x2} &&
        ci . {1., x1, x2} >= 0.,
        {x1, xRange[[1]], xRange[[2]]},
        {x2, xRange[[1]], xRange[[2]]},
        PlotStyle     -> Directive[Opacity[0.22], RGBColor[1., 0.85, 0.]],
        BoundaryStyle -> Directive[RGBColor[0.85, 0.5, 0.], Thick],
        PlotPoints    -> 70
    ];

    (* Curvas de nivel del objetivo -2 x1 x2 *)
    rObj = ContourPlot[
        -2. x1 x2,
        {x1, xRange[[1]], xRange[[2]]},
        {x2, xRange[[1]], xRange[[2]]},
        Contours       -> 14,
        ContourStyle   -> Directive[GrayLevel[0.55], Opacity[0.55]],
        ContourShading -> None
    ];

    (* Puntos, flecha y etiquetas *)
    gPts = Graphics[{
        (* ── s_current ── *)
        AbsolutePointSize[9], Red,
        Point[{x1c, x2c}],
        Black, Text[
            Style[Subscript["s", "cur"], Bold, 11],
            {x1c + 0.06, x2c + 0.05}
        ],

        (* ── flecha dirección s_ref ── *)
        Blue, AbsoluteThickness[2],
        Arrow[{{x1c, x2c}, {x1c + 0.18 dir2D[[1]], x2c + 0.18 dir2D[[2]]}}],
        Blue, Text[
            Style[Subscript["s", "ref"], 10],
            {x1c + 0.24 dir2D[[1]], x2c + 0.24 dir2D[[2]]}
        ],

        (* ── s_next ── *)
        AbsolutePointSize[10], Darker[Green, 0.15],
        Point[{x1n, x2n}],
        Black, Text[
            Style[Subscript["s", "next"], Bold, 11],
            {x1n + 0.06, x2n - 0.07}
        ],

        (* ── óptimo teórico (0.5, 0.5) ── *)
        AbsolutePointSize[10], RGBColor[1., 0.72, 0.],
        Point[{0.5, 0.5}],
        Black, Text[Style["opt", 9], {0.57, 0.45}]
    }];

    Show[rFeas, rSOC, rObj, gPts,
        PlotRange   -> {xRange, xRange},
        Frame       -> True,
        FrameLabel  -> {
            Style["x\[Subscript]1", 13],
            Style["x\[Subscript]2", 13]
        },
        PlotLabel   -> Style[
            "Iteración  k = " <> ToString[k],
            Bold, 14, Black
        ],
        ImageSize   -> 400,
        AspectRatio -> 1
    ]
];


(* ===================================================
   6.  COMPOSICIÓN FINAL Y EXPORTACIÓN
   =================================================== *)
panels = MapIndexed[makePanel[#2[[1]] - 1, #1] &, history];

(* Número de paneles por fila: máximo 3 *)
ncols  = Min[Length[panels], 3];
nrows  = Ceiling[Length[panels] / ncols];
grid   = Partition[panels, ncols, ncols, {1, 1}, {}];  (* rellena con {} si falta *)

fig = GraphicsGrid[grid,
    Spacings  -> {12, 12},
    ImageSize -> ncols * 415 + 25
];

Export[outFile, fig, ImageResolution -> 150];
Print["Figura guardada en: ", outFile];

fig
