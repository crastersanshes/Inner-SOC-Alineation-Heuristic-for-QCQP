#include <filesystem>
#include "gurobi_c++.h"
#include <string>
#include "git_branch.h"
#include "time_helper.h"

void lpExport(
	GRBModel& model,
	const std::string& lpFileName,
	int iteration
) {
    std::string instance = std::filesystem::path(lpFileName).stem().string();
    // llamada para el tiempo
    std::string timestamp = getRunTimeStamp();

    std::string directory_name {std::string(GIT_BRANCH) + '_' + timestamp};
    std::filesystem::create_directories("LOGS/" + directory_name +"/EXECUTION_LP");
    model.write("./LOGS/" + directory_name + "/EXECUTION_LP/innerModel_" + instance + "_" + std::to_string(iteration) + ".lp");
}
