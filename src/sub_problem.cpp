#include "sub_problem.h"
#include <stdexcept>

std::vector<double> seed(GRBModel &base_model, double seed_time) {
    GRBModel seed_model(base_model);
    std::unique_ptr<GRBVar[]> vars{seed_model.getVars()};
    int numvars = seed_model.get(GRB_IntAttr_NumVars);
    seed_model.set(GRB_IntParam_NonConvex, 2);
    seed_model.set(GRB_IntParam_SolutionLimit, 3);
    seed_model.set(GRB_DoubleParam_TimeLimit, seed_time);
    seed_model.optimize();

    if (seed_model.get(GRB_IntAttr_SolCount) == 0) {
        throw std::runtime_error("No solution found, halting...");
    }
    std::unique_ptr<double[]> x_ptr{
        seed_model.get(GRB_DoubleAttr_X, vars.get(), numvars)};
    return vector_getter<double>(x_ptr, numvars);
}
