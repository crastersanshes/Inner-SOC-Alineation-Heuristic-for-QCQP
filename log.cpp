#include <fstream>
#include <iomanip>
#include <filesystem>
#include <ctime>
#include <sstream>
#include "gurobi_c++.h"
#include <string>
#include "structures.h"
#include "git_branch.h"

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


 // AGREGAR NOMBRE DE LA RAMA AL LOGNAME, REVISAR COMO OBTENERLO
void log(const std::string& lpFileName ,const int& iteration, const IterationResult& state, const double& z_best_true){
    std::string instance = std::filesystem::path(lpFileName).stem().string();

    static const std::string timestamp = []() {
        std::time_t t = std::time(nullptr);
        std::tm* tm = std::localtime(&t);
        std::ostringstream oss;
        oss << std::put_time(tm, "%Y%m%d_%H%M%S");
        return oss.str();
    }();

    std::filesystem::create_directories("LOGS");
    std::string logname{"LOGS/log_" + instance + "_" + GIT_BRANCH + timestamp + ".log"};
    std::ofstream file(logname, std::ios::app);

    file << "[" << std::setw(3) << iteration << "]"
        << "  STATUS=" << std::left << std::setw(10) << gurobiStatusToString(state.solverStatus)
        << "  OBJ=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << state.objectiveValue
        << "  BEST_OBJ=" << std::right << std::fixed << std::setprecision(6) << std::setw(14) << z_best_true
        << "  Z_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.z_error
        << "  S_ERROR=" << std::right << std::fixed << std::setprecision(4) << std::setw(9) << state.s_error //setprecision es persistente (hasta cambiarlo) setw NO
        << "  ALIGNED= " << std::right << std::setw(6) << (state.aligned ? "SI" : "NO")
        << '\n';
}
