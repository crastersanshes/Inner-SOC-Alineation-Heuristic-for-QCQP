#include <fstream>
#include <iomanip>
#include <filesystem>
#include <ctime>
#include <sstream>
#include "gurobi_c++.h"
#include <string>
#include "inner_approx.h"
#include "runtimeConfig.h"
#include "structures.h"
#include "git_branch.h"
#include "time_helper.h"


std::string gurobiStatusToString(int status){
    switch (status) {
        case GRB_OPTIMAL:     return "OPTIMAL";
        case GRB_INFEASIBLE:  return "INFEASIBLE";
        case GRB_SUBOPTIMAL:  return "SUBOPTIMAL";
        case GRB_INF_OR_UNBD: return "INF_OR_UNBD";
        case GRB_UNBOUNDED:   return "UNBOUNDED";
        default:              return "UNKNOWN(" + std::to_string(status) + ")"; // son puros const char* excepto por el último (adición de strings) transforma a std::string
    }
}

std::string fallbackToString(FallbackReason r) {
      switch (r) {
          case FallbackReason::None:           return "-";
          case FallbackReason::NegligibleNorm: return "NORM_SMALL";
          case FallbackReason::SmallRelativeNorm: return "NORM_REL";
          case FallbackReason::OnBoundary:     return "BNDR";
          case FallbackReason::InKernel:       return "KERN";
          case FallbackReason::InvalidHomogeneizedValue: return "INV_VAL";
          default:                              return "???";
      }
  }
void log(
    const std::string& lpFileName ,
    const int& iteration ,
    const IterationResult& state,
    const double& z_best_true,
    const FallbackCounter* fCounter,
    double* GAP
){
    std::string instance = std::filesystem::path(lpFileName).stem().string();

    // llamada para el tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name);
    std::string logname{"LOGS/" + directory_name + '/' + instance + ".log"};
    std::ofstream file(logname, std::ios::app); // Crea y abre (o solo abre si ya existe) el archivo en modo append

    file << "[" << std::setw(3) << iteration << "]"
        << "  STATUS=" << std::left << std::setw(10) << gurobiStatusToString(state.solverStatus) << '|'
        << "  OBJ=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << state.objectiveValue << '|'
        << "  BEST_OBJ=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << z_best_true << '|';
    if (GAP) {
        file << " GAP=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << *GAP << "% |";
    }
    file << "  Z_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.z_error << '|'
        << "  S_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.s_error << '|' //setprecision es persistente (hasta cambiarlo) setw NO
        << "  ALIGNED= " << std::right << std::setw(6) << (state.aligned ? "SI" : "NO") << '|';
    if (fCounter) {
        file << "  > Resumen Fallbacks : " <<  " | N_DESP : " << fCounter->Norma_despreciable << '|' <<
                                                " N_REL : " << fCounter->Norma_relativa_despreciable << '|' <<
                                                " BNDRY : " << fCounter->En_Frontera << '|' <<
                                                " KRNEL : " << fCounter->En_Kernel << '|' <<
                                                " INV_VAL : " << fCounter->Valor_Homogeneizado_Invalido << '|' <<
                                                " NONE : " <<  fCounter->None << '|' << '\n' <<
            " > Se alinearon " << fCounter->None << " de " << fCounter->qc_totales << " QC no convexas " << '\n';
    }
    file << '\n';
}

void log(
    const std::string& lpFileName,
    RuntimeConfig HP
){
    std::string instance = std::filesystem::path(lpFileName).stem().string();
    // llamada para el tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name);
    std::string logname{"LOGS/" + directory_name + '/' + instance + ".log"};
    std::ofstream file(logname, std::ios::app); // Crea y abre (o solo abre si ya existe) el archivo en modo append

    file << "Hiperparámetros usados: \n" << "| MAX-ITER       | :" << HP.max_iter << '\n'
                                              << "| Solution-limit | :" << HP.solution_limit << '\n'
                                              << "| Modo           | :" << (HP.mode ? std::string("Evaluation"): std::string("Debug")) << '\n'
                                              << "| Alineación     | :" << HP.ref_mode << '\n'
                                              << "| GRAD-Sense     | :" << HP.grad_sense << '\n'
                                              << "| GRAD-Weight    | :" << HP.grad_weight << '\n'
                                              << "| Beta-policy    | :" << HP.beta_policy << '\n'
                                              << "| Beta           | :" << HP.beta << '\n';
}


void log(
    const std::string& lpFileName,
    const double& elapsed
){
    std::string instance = std::filesystem::path(lpFileName).stem().string();
    // llamada para el tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name);
    std::string logname{"LOGS/" + directory_name + '/' + instance + ".log"};
    std::ofstream file(logname, std::ios::app); // Crea y abre (o solo abre si ya existe) el archivo en modo append

    file << "Tiempo de ejecución: " << elapsed << "s\n";
}

void appendDiagline(
    const std::string& lpFileName,
    int iteration,
    const IndividualRefDiag& d,
    const SharedRefDiag& sd,
    double movement
) {

    std::string instance = std::filesystem::path(lpFileName).stem().string();
    // lambda para el tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name);
    std::string logname{"LOGS/" + directory_name + '/' + instance + "_diag.log"};
    std::ofstream file(logname, std::ios::app); // Crea y abre (o solo abre si ya existe) el archivo en modo append

    file << "[" << std::setw(3) << iteration << "]"
        << " QC_NAME :"<< std::left  << std::setw(12) << d.qc_name << " | "
        << std::right << "Fallback :" << std::setw(4) << fallbackToString(d.fallback) << " | "
        << std::right << " A :"<< std::scientific << std::setprecision(3) << std::setw(10) << d.A       << " | "
        << std::right << " rho_squared :"<< std::scientific << std::setprecision(3) << std::setw(10) << d.rho_sq  << " | "
        << std::right << " gamma :"<< std::scientific << std::setprecision(3) << std::setw(10) << d.gamma  << " | "
        << " theta : " << std::fixed << std::setprecision(5) << std::setw(8) << d.theta << " | "
        << " c : "<< std::fixed << std::setprecision(5) << std::setw(8) << sd.c_norm << " | "
        << " movement :" << std::scientific << std::setprecision(3) << std::setw(10) << movement
        << '\n';
}
