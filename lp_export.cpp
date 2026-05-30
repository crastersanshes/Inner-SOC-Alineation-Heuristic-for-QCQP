#include <filesystem>
#include "gurobi_c++.h"
#include <string>
#include "git_branch.h"
#include "time_helper.h"
#include <Eigen/Dense>
#include <fstream>

void lpExport(
	GRBModel& model,
	const std::string& lpFileName,
	int iteration,
	const Eigen::VectorXd& s_current,
	const Eigen::VectorXd& s_new
) {
    std::string instance = std::filesystem::path(lpFileName).stem().string(); // obtenemos el 'basename' de la instancia y la pasamos a std::string
    // llamada la función de tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name +"/EXECUTION_LP/" + instance);
    model.write("./LOGS/" + directory_name + "/EXECUTION_LP/" + instance + "/innerModel_" +  std::to_string(iteration) + ".lp");

    std::ofstream pts("./LOGS/" + directory_name + "/EXECUTION_LP/" + instance + "/innerModel_" + std::to_string(iteration) + ".pts");
    pts << "s_current:";
    for (int j{1}; j < s_current.size(); ++j) pts << " " << s_current(j);

    pts << "\n";
    pts << "s_new:";
    for (int j = 1; j < s_new.size(); ++j) pts << " " << s_new(j);
    pts << "\n";
}
