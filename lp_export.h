#ifndef EXPORTER
#define EXPORTER

#include "gurobi_c++.h"
#include <string>

void lpExport(
	GRBModel& model,
	const std::string& lpFileName,
	int iteration
);

#endif 
