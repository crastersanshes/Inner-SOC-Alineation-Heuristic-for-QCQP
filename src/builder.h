#ifndef BUILDER_H
#define BUILDER_H

#include "gurobi_c++.h"
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct QuadTerm {
    int i;
    int j;
    double val = 0.0;
};

struct LinTerm {
    int i;
    double val = 0.0;
};

// constraint | objective data
struct QuadData {
    std::vector<int> J;
    std::vector<QuadTerm> quad;
    std::vector<LinTerm> lin;
    double c = 0.0;
    int id{};
    char base_sense{};
    char sense{};
    bool isObj = false;
};

// Instance information
class InstanceData {
  private:
    // initialize quad, lin and c of QuadData struct
    static QuadData qcons_builder(const GRBQuadExpr &qexpr, const double sign,
                                  const double rhs);

    void varbound_builder(GRBModel &model, const GRBVar *vars);

    void support_builder();
    void support_builder_helper(QuadData &qc);

  public:
    int numvars{};
    int numcons{};
    int numLCons{};
    int numQCons{};
    std::string instance_directory;

    std::vector<double> lb;
    std::vector<double> ub;
    std::vector<QuadData> quadCons;
    QuadData objective;

    // explicit prevents implicit conversion
    explicit InstanceData(GRBModel &model);
};
#endif
