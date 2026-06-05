#ifndef CONFIG_H
#define CONFIG_H

namespace optConfig{
    // Tolerancia para Cero Aritmético (Eigen -> Gurobi)
    constexpr double TOL_ZERO = 1e-9;

    // Tolerancia Espectral (PSD Check)
    // Cota para determinar si un autovalor negativo vuelve a la matriz indefinida.
    constexpr double TOL_EIGENVALUE = 1e-6;

    // Tolerancia de Filtrado para Raíces de Autovalores
    // Usado al construir M_pos a partir del espectro.
    constexpr double TOL_SPECTRAL_SQRT = 1e-5;

    // Tolerancia de Factibilidad Geométrica
    // Usada para comprobar holguras (slacks) y activación de variables interiores.
    constexpr double TOL_FEASIBILITY = 1e-6;

    // Tolerancia específica para la variable de centralidad nu en modelo auxiliar
    constexpr double TOL_INTERIOR_POINT = 1e-4;

    // Tolerancias para métricas de error
    constexpr double TOL_CONV_S = 1e-4;   // Tolerancia relativa espacial ||s_{k+1} - s_k|| / max(1, ||s_k||).

    constexpr  double TOL_CONV_OBJ = 1e-5;

    // Hiperparametros en alineación
    constexpr double BETA_DEFLECTION = 0.9;

    constexpr double BETA_DEFLECTION_MIN = 0.1;

    constexpr double GRAD_OBJ_WEIGHT = 0.7;
}

#endif
