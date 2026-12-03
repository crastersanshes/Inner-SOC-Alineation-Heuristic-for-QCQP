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
    char sense{};
    bool isObj = false;
};

// Instance information
class InstanceData {
  private:
    // initialize quad, lin and c of QuadData struct
    static QuadData qcons_builder(const GRBQuadExpr &qexpr, const double sign,
                                  const double rhs) {
        QuadData qdata;
        // Quadratic section
        unsigned int qcons_size = qexpr.size();
        qdata.quad.reserve(qcons_size);
        for (unsigned int k{0}; k < qcons_size; ++k) {
            int i = qexpr.getVar1(k).index();
            int j = qexpr.getVar2(k).index();
            double val = sign * qexpr.getCoeff(k);

            // copy-list initialization - WORKS ONLY due to being using struct
            // having a non explicit initialization
            qdata.quad.push_back(QuadTerm{i, j, val});
        }
        // Linear section
        GRBLinExpr lexpr = qexpr.getLinExpr();
        unsigned int lcons_size = lexpr.size();
        qdata.lin.reserve(lcons_size);
        for (unsigned int k{0}; k < lcons_size; ++k) {
            int i = lexpr.getVar(k).index();
            double val = sign * lexpr.getCoeff(k);

            qdata.lin.push_back(LinTerm{i, val});
        }

        // Constant
        double lhs_constant = lexpr.getConstant();
        qdata.c = sign * (lhs_constant - rhs);

        return qdata;
    }

    void varbound_builder(GRBModel &model, const GRBVar *vars) {
        // LB
        std::unique_ptr<double[]> LBpointer{
            model.get(GRB_DoubleAttr_LB, vars, numvars)};
        lb.assign(LBpointer.get(), LBpointer.get() + numvars);
        // UB
        std::unique_ptr<double[]> UBpointer{
            model.get(GRB_DoubleAttr_UB, vars, numvars)};
        ub.assign(UBpointer.get(), UBpointer.get() + numvars);
    }

    void support_builder() {
        support_builder_helper(objective);
        for (QuadData &qc : quadCons) {
            support_builder_helper(qc);
        }
    }

    void support_builder_helper(QuadData &qc) {
        int quad_size = qc.quad.size();
        int lin_size = qc.lin.size();
        qc.J.reserve(2 * quad_size + lin_size);

        // add the quad terms
        for (const auto &t : qc.quad) {
            qc.J.push_back(t.i);
            qc.J.push_back(t.j);
        }

        // add the linear terms
        for (const auto &t : qc.lin) {
            qc.J.push_back(t.i);
        }

        // sort + unique + erase
        std::sort(qc.J.begin(), qc.J.end());
        auto unique_vec = std::unique(qc.J.begin(), qc.J.end());
        qc.J.erase(unique_vec, qc.J.end());
    }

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
    explicit InstanceData(GRBModel &model) {
        numvars = model.get(GRB_IntAttr_NumVars);
        numLCons = model.get(GRB_IntAttr_NumConstrs);
        numQCons = model.get(GRB_IntAttr_NumQConstrs);

        numcons = numLCons + numQCons;

        // Quadratic Objective
        GRBQuadExpr obj_expr = model.getObjective();
        int obj_sense = model.get(GRB_IntAttr_ModelSense);

        // if ModelSense == GRB_MAXIMIZE we change the sign of the expr to -1 *
        // expr. We work with GRB_MINIMIZE
        objective =
            qcons_builder(obj_expr, static_cast<double>(obj_sense), 0.0);
        objective.isObj = true;
        objective.id = -1;

        // Quadratic Constraints
        std::unique_ptr<GRBQConstr[]> qcons{model.getQConstrs()};
        quadCons.reserve(static_cast<size_t>(numQCons));
        for (int k{0}; k < numQCons; ++k) {
            double sign = 1.0;
            double rhs = qcons[k].get(GRB_DoubleAttr_QCRHS);
            char recovered_sense = qcons[k].get(GRB_CharAttr_QCSense);

            if (recovered_sense == '=') {
                throw std::invalid_argument(
                    "Equality QC not supported (index " + std::to_string(k) +
                    ')');
            }

            if (recovered_sense == '>') {
                recovered_sense = '<';
                sign = -1.0;
            };
            // values
            GRBQuadExpr qexpr = model.getQCRow(qcons[k]);
            QuadData qc = qcons_builder(qexpr, sign, rhs);
            qc.id = k;
            qc.sense = recovered_sense;
            quadCons.push_back(std::move(qc));
        }

        // Variable bounds
        std::unique_ptr<GRBVar[]> vars{model.getVars()};
        varbound_builder(model, vars.get());

        // Support matrix builder
        support_builder();
    }
};
#endif
