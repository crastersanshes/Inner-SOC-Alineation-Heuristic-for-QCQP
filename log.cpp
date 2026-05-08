#include <fstream>
#include <iomanip>
#include <filesystem>
#include "gurobi_c++.h"
#include <string>
#include "structures.h"

std::string gurobiStatusToString(int status) { // helper para los enums de GRB_IntParameter_Status
      switch (status) {
          case GRB_OPTIMAL:     return "OPTIMAL";
          case GRB_INFEASIBLE:  return "INFEASIBLE";
          case GRB_SUBOPTIMAL:  return "SUBOPTIMAL";
          case GRB_INF_OR_UNBD: return "INF_OR_UNBD";
          case GRB_UNBOUNDED:   return "UNBOUNDED";
          default:              return "UNKNOWN(" + std::to_string(status) + ")";
      }
  }

void log(const std::string& lpFileName ,const int& iteration, const IterationResult& state){
    std::string instance = std::filesystem::path(lpFileName).stem().string();
    std::string logname{"log_"+ instance + ".log"};
    std::ofstream file(logname, std::ios::app);
    
    file << "[" << std::setw(3) << iteration << "]"
        << "  STATUS=" << std::left << std::setw(10) << gurobiStatusToString(state.solverStatus)
        << "  OBJ=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << state.objectiveValue
        << "  Z_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.z_error
        << "  S_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.s_error //setprecision es persistente (hasta cambiarlo) setw NO
        << '\n';    
}