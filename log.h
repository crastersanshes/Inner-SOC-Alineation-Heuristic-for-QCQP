#ifndef LOG_H
#define LOG_H

std::string gurobiStatusToString(int status);

void log(const std::string& lpFileName ,const int& iteration, const IterationResult& state, const double& z_best);

#endif 