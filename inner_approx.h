#ifndef INNER_APPROX_H
#define INNER_APPROX_H

#include <string>
#include <vector>
#include <Eigen/Dense>
#include "gurobi_c++.h"
#include "structures.h"

enum class FallbackReason {
    None,
    NegligibleNorm,
    SmallRelativeNorm,
    OnBoundary,
    InKernel,
    InvalidHomogeneizedValue
};

struct IndividualRefDiag{
    double theta = std::nan("");
    double gamma = std::nan("");
    double A = std::nan("");
    double rho_sq = std::nan("");
    std::string qc_name;
    FallbackReason fallback {FallbackReason::None};
};

struct SharedRefDiag{
    double c_norm = std::nan("");
    FallbackReason fallback {FallbackReason::None};
};


struct FallbackCounter{
    int None{0};
    int Norma_despreciable{0};
    int Norma_relativa_despreciable{0};
    int En_Frontera{0};
    int En_Kernel{0};
    int Valor_Homogeneizado_Invalido{0};
    int qc_totales{0};
};

struct AlignConfig {
    int mode = 0;
    std::string ref_mode = "individual";
    int grad_sense = 1;
    double grad_weight = 1.0;
    std::string beta_policy = "geometric";
    double beta = 0.5;
};

GRBModel getLinearRelaxation(GRBModel& og_model);
GRBQuadExpr homogeneizedToGurobi(const Eigen::MatrixXd& H, GRBVar* vars);
GRBLinExpr vectorToGurobi(const Eigen::VectorXd& H, GRBVar* vars);
void applyInnerApproximation(
    GRBModel& model,
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_star,
    std::vector<GRBVar>& tempVars,
    std::vector<GRBConstr>& tempConstr,
    std::vector<GRBQConstr>& tempQConstr
);
void applyEpigraphConstraint(
    GRBModel& model,
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_star,
    GRBVar& z_var,
    int objSense,
    std::vector<GRBVar>& tempVars,
    std::vector<GRBConstr>& tempConstr,
    std::vector<GRBQConstr>& tempQConstr
);
GRBModel getConvexModel(
    const GRBModel& model,
    const std::vector<QuadraticObject>& processed,
    int numVars);

Eigen::VectorXd computeSharedRef(
    const std::vector<QuadraticObject>& processed,
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    const int& objSense,
    const int& grad_sense,
    SharedRefDiag* diag = nullptr
);

IterationResult executeInnerIteration(
    GRBModel& innerModel,
    const std::vector<QuadraticObject>& processed,
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    bool& objIsNonConvex,
    int& objSense,
    int& numVars,
    double& z_current,
    const std::string& lpFileName,
    int iteration,
    const AlignConfig& ac,
    FallbackCounter* fCounter = nullptr
);

Eigen::VectorXd computeIndividualRef(
    const QuadraticObject& qc,
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    const double& beta_processed,
    const int& objSense,
    const int grad_sense,
    const double grad_weight,
    IndividualRefDiag* diag
);

double computeThetaMax(
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_current,
    const Eigen::VectorXd& s_ref,
    const double& beta,
    const double& A,
    const double& rho_squared
);

Eigen::VectorXd objImprovementDir(
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    int grad_sense,
    int objSense
);

#endif
