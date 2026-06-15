#ifndef LOG_H
#define LOG_H

#include <string>
#include "structures.h"
#include "inner_approx.h"
#include "runtimeConfig.h"

std::string gurobiStatusToString(int status);

void log(
    const std::string& lpFileName,
    const int& iteration,
    const IterationResult& state,
    const double& z_best,
    const FallbackCounter* fCounter = nullptr,
    double* GAP = nullptr
);

// overloading para log final de hiperparámetros
void log(
    const std::string& lpFileName,
    RuntimeConfig HP
);

// overloading para el log del tiempo
void log(
    const std::string& lpFileName,
    const double& elapsed
);

void appendDiagline(
    const std::string& lpFileName,
    int iteration,
    const IndividualRefDiag& d,
    const SharedRefDiag& sd,
    double movement
);

std::string fallbackToString(FallbackReason r);
#endif
