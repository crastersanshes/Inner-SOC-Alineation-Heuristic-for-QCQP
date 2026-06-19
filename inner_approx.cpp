#include "inner_approx.h"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cmath>
#include <Eigen/Dense>
#include "gurobi_c++.h"
#include "config.h"
#include "log.h"
#include "structures.h"
#include "lp_export.h"


/*
 * Función que entrega el modelo relajado:
 *     - Pasa variables enteras y binarias a continuas
 *     - Elimina restricciones cuadráticas
 */

GRBModel getLinearRelaxation(GRBModel& og_model){
    std::cout << "=== Generando relajación lineal\n";

    GRBModel lpModel = GRBModel(og_model);
    GRBModel relaxedModel = lpModel.relax();

    int numQConstrs = relaxedModel.get(GRB_IntAttr_NumQConstrs);
    if (numQConstrs > 0) {
        GRBQConstr* qConstrs = relaxedModel.getQConstrs();
        for (int i{0}; i< numQConstrs; ++i){
            relaxedModel.remove(qConstrs[i]);
        }
        delete[] qConstrs;
    }

    return relaxedModel;
}

// Toma una matriz de Eigen y la pasa a expresión cuadrática en gurobi $x^\top Q x$
GRBQuadExpr homogeneizedToGurobi(const Eigen::MatrixXd& H, GRBVar* vars){
    GRBQuadExpr expr = 0;
    for (int i{0}; i < H.rows(); ++i){
        for (int j{0}; j < H.cols(); ++j){
            double coeff = H(i,j);

            // si el coeficiente es prácticamente 0, se lo salta
            if (std::abs(coeff) < optConfig::TOL_ZERO) {continue;}

            if (i==0 && j == 0) {expr += coeff;}
            else if (i==0) {expr += coeff * vars[j-1];}
            else if (j==0) {expr += coeff * vars[i-1];}
            else {expr += coeff * vars[i-1]*vars[j-1];}
        }
    }
    return expr;
}

// Toma un vector de Eigen y lo pasa a expresión lineal de gurobi
GRBLinExpr vectorToGurobi(const Eigen::VectorXd& vec, GRBVar* vars){
    GRBLinExpr expr= 0;
    for (int i{0}; i < vec.size(); ++i){
        double coeff = vec(i);
        if (std::abs(coeff) < optConfig::TOL_ZERO) {continue;}
        if (i==0) {expr +=coeff;}
        else {expr += coeff *vars[i-1];}
    }
    return expr;
}

/*
 * Agrega una inner approximation al modelo tomando la solución homogeneizada s_star y
 *
 */
void applyInnerApproximation(
    GRBModel& model,
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_star,
    std::vector<GRBVar>& tempVars,
    std::vector<GRBConstr>& tempConstr,
    std::vector<GRBQConstr>& tempQConstr
){
    std::unique_ptr<GRBVar[]> vars{model.getVars()};

    try {
        // computamos el gradiente
        Eigen::VectorXd grad = freeSetGenerator::computeGradient(qc.H_neg, s_star);


        // GRBQuadExpr lhs_convex = homogeneizedToGurobi(qc.H_pos, vars);
        GRBLinExpr lin_expr = vectorToGurobi(grad, vars.get());

        // Agregamos la variable L (documentada)
        std::string L_name = "L_aux_" + qc.name;
        // se define como L>=0 ya que es la base del cono
        GRBVar L = model.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, L_name);
        tempVars.push_back(L);

        GRBConstr l_def = model.addConstr(L==lin_expr, "L_def_"+ qc.name);
        tempConstr.push_back(l_def);

        // Empezamos a construir el LHS
        GRBQuadExpr lhs_convex = 0;
        int num_rows = qc.M_pos.rows();
        int num_vars = qc.M_pos.cols()-1;

        for (int k{0}; k < num_rows; ++k) {
            // Si la fila es muy cercana a 0, la saltamos
            if (qc.M_pos.row(k).cwiseAbs().maxCoeff()< optConfig::TOL_ZERO) {continue;}

            // Agregamos la variable
            std::string X_name = "X_" + qc.name + "_" + std::to_string(k);
            GRBVar X_k = model.addVar(-GRB_INFINITY, GRB_INFINITY,0.0, GRB_CONTINUOUS, X_name);
            tempVars.push_back(X_k);

            GRBLinExpr X_lin = qc.M_pos(k,0);
            for (int j{1}; j <=num_vars; ++j) {
                if(std::abs(qc.M_pos(k,j)) > optConfig::TOL_ZERO) {
                    X_lin += qc.M_pos(k,j) * vars[j-1];
                }
            }

            GRBConstr x_def = model.addConstr(X_k == X_lin, "X_def_" + qc.name + "_" + std::to_string(k));
            tempConstr.push_back(x_def);
            lhs_convex += X_k * X_k;
        }
        std::string cut_name = "Cut_SOC_" + qc.name;
        GRBQConstr q_cut = model.addQConstr(lhs_convex <= L*L, cut_name);
        tempQConstr.push_back(q_cut);

        // std::cout << "=== Corte SOCP canónico de " << qc.name << " agregado\n";
    } catch (const std::exception& e) {
        std::cerr << "Error generando restricción SOCP: " << e.what() << "\n";
        throw;
    }
}

void applyEpigraphConstraint(
    GRBModel& model,
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_star,
    GRBVar& z_var,
    int objSense,
    std::vector<GRBVar>& tempVars,
    std::vector<GRBConstr>& tempConstr,
    std::vector<GRBQConstr>& tempQConstr
){
    std::unique_ptr<GRBVar[]> vars{model.getVars()};

    const Eigen::MatrixXd& M_use = (objSense == GRB_MINIMIZE) ? qc.M_pos : qc.M_neg;
    const Eigen::MatrixXd& H_use = (objSense == GRB_MINIMIZE) ? qc.H_neg : qc.H_pos;

    int num_rows = M_use.rows();
    int num_vars = M_use.cols() - 1;

    try {
        // Agregamos las restricciones
        GRBQuadExpr lhs_convex = 0;
        for (int k{0}; k < num_rows; ++k) {
            // Si la fila es muy cercana a 0, la saltamos
            if (M_use.row(k).cwiseAbs().maxCoeff()<optConfig::TOL_ZERO) {continue;}

            // Agregamos la variable
            std::string X_name = "X_" + qc.name + "_" + std::to_string(k);
            GRBVar X_k = model.addVar(-GRB_INFINITY, GRB_INFINITY,0.0, GRB_CONTINUOUS, X_name);
            tempVars.push_back(X_k);

            GRBLinExpr X_lin = M_use(k,0);
            for (int j{1}; j <=num_vars; ++j) {
                if(std::abs(M_use(k,j)) > optConfig::TOL_ZERO) {
                    X_lin += M_use(k,j) * vars[j-1];
                }
            }
            GRBConstr x_def = model.addConstr(X_k == X_lin, "X_def" + qc.name + "_" + std::to_string(k));
            tempConstr.push_back(x_def);
            lhs_convex += X_k * X_k;
        }

        GRBLinExpr lhs_taylor = 0;
        Eigen::VectorXd v = -2.0 * H_use * s_star;

        lhs_taylor += v(0);
        for (int j{1}; j < static_cast<int>(v.size()); ++j) {
            if (std::abs(v(j)) > optConfig::TOL_ZERO) {
                lhs_taylor += v(j) * vars[j-1];
            }
        }

        double scalar_const = (s_star.transpose() * H_use * s_star).value();
        lhs_taylor+=scalar_const;

        if (objSense == GRB_MINIMIZE) {
            lhs_taylor -= z_var;
        } else {
            lhs_taylor += z_var;
        }

        GRBQConstr q_cut = model.addQConstr(lhs_convex + lhs_taylor <= 0, "Epigraph_Constraint");
        tempQConstr.push_back(q_cut);
        //std::cout << "Relajación epígrafe añadida exítosamente...\n";

    }catch (const std::exception& e) {
        std::cerr << "Error generando restricción epígrafe: " << e.what() << "\n";
        throw;
    }
}

GRBModel getConvexModel(const GRBModel& model, const std::vector<QuadraticObject>& processed, int numVars){
    GRBModel innerModel = GRBModel(model);
    // Se continuizan las variables enteras o binarias
    std::unique_ptr<GRBVar[]> vars {innerModel.getVars()};
    for (int j{0}; j < numVars; ++j) {
        char type = vars[j].get(GRB_CharAttr_VType);
        if (type != GRB_CONTINUOUS) {
            vars[j].set(GRB_CharAttr_VType, GRB_CONTINUOUS);
        }
    }
    // Envolvemos el puntero al array en un smartpointer
    std::unique_ptr<GRBQConstr[]> cloned_QConstrs {innerModel.getQConstrs()};
    // eliminamos restricciones no convexas
    for (const auto& qc: processed) {
        try{
            innerModel.remove(cloned_QConstrs[qc.id]);
        } catch (const GRBException& e) {
            std::cerr << "Error borrando " << qc.name << ": " << e.getMessage() << '\n';
        }
    }

    innerModel.update();
    return innerModel;
}

// El objetivo de esta función es armar un verificador, para que el espacio generado por los conos individuales no sea tan restringido por las diferentes elecciones de s_ref
// bool SREFVerification(
//     const Eigen::VectorXd& s_current,
//     const Eigen::VectorXd& s_probe
// ) {
//     double cos_theta_denominator = s_probe.norm()* s_current.norm();
//     if (cos_theta_denominator < optConfig::TOL_ZERO)
//         {return false;}
//     double cos_theta =  (s_probe.transpose()* s_current).value() / cos_theta_denominator;
//     if (cos_theta < optConfig::TOL_SREF)
//         {return true;}
//     return false;
// }

Eigen::VectorXd objImprovementDir(
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    int grad_sense,
    int objSense
) {
    int n = qcObj.Q.rows();
    Eigen::VectorXd g = Eigen::VectorXd::Zero(n+1);
    if(qcObj.H.size() > 0) {
        g = 2.0 * qcObj.H * s_current; // Para obj cuadrático no convexo
    } else {
        g.tail(n) = 2.0 * qcObj.Q * s_current.tail(n) + qcObj.b; // En el caso convexo o lineal se calcula Q,b y c pero no así H, por eso se escribe así
    }
    g(0) = 0.0;
    g *= grad_sense* objSense;
    return g;
}

// Funcion para computer el maximo theta
double computeThetaMax(
    const QuadraticObject& qc,
    const Eigen::VectorXd& s_current,
    const Eigen::VectorXd& s_ref,
    const double& beta,
    const double& A,
    const double& rho_squared
)
    {
    // Computamos valores basicos
    Eigen::VectorXd p = s_ref - s_current;
    double B = (s_current.transpose() * qc.H_neg * p).value();
    double C = std::max(0.0,(p.transpose() * qc.H_neg * p).value());

    double gamma = A -  rho_squared; // notese que rho^2 es s_H_pos


    // Checkeos degenerancia
    // Revisar el caso de gamma < 0 (i.e -optConfig::TOL_FEASIBILITY)
    if (gamma < optConfig::TOL_FEASIBILITY) {
        return 0.0;
    } else if ( C <= optConfig::TOL_ZERO) {
        return -1.0;
    }

    // Calculamos Delta
    double G = std::max(0.0, A*C - B*B);
    double delta = 4 * gamma *rho_squared*G;
    double sqrt_delta = std::sqrt(std::max(0.0, delta));

    double a_0 = A*gamma;
    double a_1 = 2.0 * B * gamma;
    double a_2 = B*B - rho_squared * C;

    double Qtheta;
    if (std::abs(a_2) <= optConfig::TOL_ZERO) {
        Qtheta = (a_1 >= 0.0) ? std::numeric_limits<double>::infinity() : -a_0/a_1;
    } else {
        double q_1 = -0.5 * (a_1 + (a_1 >= 0.0 ? sqrt_delta : -sqrt_delta));
        double ra  = q_1 / a_2;
        double rb  = (std::abs(q_1) > optConfig::TOL_ZERO) ? a_0 / q_1 : ra;
        double rmin = std::min(ra, rb);
        double rmax = std::max(ra, rb);
        if (a_2 > 0.0) {
            Qtheta = (rmin >= 0.0) ? rmin : std::numeric_limits<double>::infinity();
        } else {
            Qtheta = rmax;
        }
    }
    double Ntheta = (B>= 0) ? std::numeric_limits<double>::infinity() : -A/B;

    double theta = std::min({Qtheta, Ntheta, 1.0});
    theta = std::clamp(theta, 0.0, 1.0); // linea extra de chekeo

    return beta * theta;
}


// Función para computer el s_ref individual por restricción
Eigen::VectorXd computeIndividualRef(
    const QuadraticObject& qc,
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    const double& beta_processed,
    const int& objSense,
    const int grad_sense,
    const double grad_weight,
    IndividualRefDiag* diag
){
    if (diag) {
        diag->qc_name  = qc.name;
        diag->A        = std::nan("");
        diag->rho_sq   = std::nan("");
        diag->gamma    = std::nan("");
        diag->theta    = std::nan("");
    }
   // Calculo gradiente función objetivo evaludo en s^* (s_current)
    Eigen::VectorXd grad_obj = objImprovementDir(qcObj, s_current, grad_sense, objSense); // toda la lógica se repetía en computeSharedRef, asi que se modularizo
    double grad_norm = grad_obj.norm();

    double reg_norm =  (qc.H_neg * s_current).norm();
    Eigen::VectorXd reg_vec = ((qc.H_neg * s_current)/ reg_norm) * grad_norm;

    double w = grad_weight;
    // s_ref_i* ∝ P_{ran(H_neg_i)} · grad_obj = H_neg_i† · (H_neg_i · grad_obj) original, correción interpolación actual
    // Eigen::VectorXd s_ref = qc.P_neg * (qc.P_neg.transpose() * mix_dir); implementación correcta, pero quizas susceptible a problmeas de precisión numérica
    Eigen::VectorXd s_ref = w * qc.P_neg *(qc.P_neg.transpose() * grad_obj) + (1-w)* reg_vec;


    // Checkeo magnitud del vector s_ref
    double c_norm = s_ref.norm();
    if (c_norm < optConfig::TOL_ZERO) {
        if (diag){
           diag->fallback = FallbackReason::NegligibleNorm;
        }
        return s_current;  // fallback: no hay dirección útil
    }

    // Guarda extra, cuando la norma de s_ref pequeña relativa a s_current (Agregar a fallback de Norma despreciable)
    if (c_norm < optConfig::TOL_ZERO * s_current.norm()) {
        if (diag){
           diag->fallback = FallbackReason::SmallRelativeNorm;
        }
        return s_current;  // fallback: norma demasiado pequeña con respecto a s_current
    }



    if (s_ref(0) > 0){
        s_ref /= s_ref(0);
    } else {
        if (diag) {
            diag->fallback = FallbackReason::InvalidHomogeneizedValue;
        }
        return s_current;
    }

    //s_ref *= (s_current.norm() / c_norm);

    // --- --- ---

    // Envolvemos los calculos en std::max() por temas de precisión de punto flotante
    double s_H_neg = std::max(0.0,(s_current.transpose() * qc.H_neg * s_current).value());
    double s_H_pos = std::max(0.0,(s_current.transpose() * qc.H_pos * s_current).value());

    double theta = computeThetaMax(qc, s_current, s_ref,
                                    beta_processed,
                                    s_H_neg,
                                    s_H_pos);
    if (theta < 0.0) { // Caso centinela \theta = -1.0
        if (diag) {
            diag->theta = theta;
            diag->gamma = s_H_neg - s_H_pos;
            diag->A = s_H_neg;
            diag->rho_sq = s_H_pos;
            diag->qc_name = qc.name;
            diag->fallback = FallbackReason::InKernel;
        };
        return s_current;
    } else if (theta == 0.0) { // Caso BNDRY, gamma = 0
        if (diag) {
            diag->theta = theta;
            diag->gamma = s_H_neg - s_H_pos;
            diag->A = s_H_neg;
            diag->rho_sq = s_H_pos;
            diag->qc_name = qc.name;
            diag->fallback = FallbackReason::OnBoundary;
        };
        return s_current;
    }

    Eigen::VectorXd s_probe = s_current + theta * (s_ref-s_current);
    double s_probe_norm = s_probe.norm();

    if (s_probe_norm > optConfig::TOL_ZERO) {
        if (diag) {
            diag->theta = theta;
            diag->gamma = s_H_neg - s_H_pos;
            diag->A = s_H_neg;
            diag->rho_sq = s_H_pos;
            diag->qc_name = qc.name;
        }
        return s_probe;}
    return s_current;
}

// RE IMPLEMENTACIÓN de alineación compartida
Eigen::VectorXd computeSharedRef(
    const std::vector<QuadraticObject>& processed,
    const QuadraticObject& qcObj,
    const Eigen::VectorXd& s_current,
    const int& objSense,
    const int& grad_sense,
    SharedRefDiag* diag
 ) {
    if (processed.empty()) {
           if (diag) diag->fallback = FallbackReason::NegligibleNorm;
           return s_current;
    }

    int n = qcObj.Q.rows();
    // Calculo gradiente función objetivo evaludo en s^* (s_current)
    Eigen::VectorXd grad_obj = objImprovementDir(qcObj, s_current, grad_sense, objSense); // toda la lógica se repetía en computeSharedRef, asi que se modularizo

    // Calculo funcion de costos para el subproblema de alineación compartido
    Eigen::VectorXd c = Eigen::VectorXd::Zero(n+1);
    for (const auto& qc: processed) {
        c += qc.P_neg * (qc.P_neg.transpose() * grad_obj);
    }
    //c /= static_cast<double>(processed.size());
    double c_norm = c.norm();

    if (diag) {diag->c_norm = c_norm;}
    if (c_norm < optConfig::TOL_ZERO) {
          if (diag) diag->fallback = FallbackReason::NegligibleNorm;
            return s_current;
    }
    // double current_norm = s_current.norm();
    // Normalización c a magnitud de s_current
    // c *= (current_norm / c_norm);

    if (c(0) > 0){
        c /= c(0);
    } else {
        if (diag) {
            diag->fallback = FallbackReason::InvalidHomogeneizedValue;
        }
        return s_current;
    }
    return c;
 }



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
    FallbackCounter* fCounter
) {
    IterationResult result;

    std::vector<GRBVar> tempVars;
    std::vector<GRBConstr> tempConstrs;
    std::vector<GRBQConstr> tempQConstrs;
    try{
        GRBQuadExpr originalObjective = innerModel.getObjective();
        // Aplicamos truco del epígrafe
        GRBVar z_epigraph;
        if (objIsNonConvex) {
                z_epigraph = innerModel.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "z");
                tempVars.push_back(z_epigraph);

                innerModel.setObjective(GRBLinExpr(z_epigraph), objSense);
                applyEpigraphConstraint(innerModel, qcObj, s_current, z_epigraph, objSense, tempVars, tempConstrs, tempQConstrs);

                //inyectamos z_epigrah
                double objVal_last_it {EvaluateObj(s_current, qcObj)};
                z_epigraph.set(GRB_DoubleAttr_Start, objVal_last_it);
            }


        // Precalculo de BETA
        double beta_processed;
        if (processed.size() == 0) {
            beta_processed = ac.beta;
        } else if (ac.beta_policy == "fixed") {
           beta_processed = ac.beta;
        } else {
            double beta_raw = ac.beta / std::sqrt(static_cast<int>(processed.size()));
            beta_processed = std::clamp(beta_raw, optConfig::BETA_DEFLECTION_MIN, ac.beta);
        }

        SharedRefDiag sdiag;
        sdiag.c_norm = std::nan("");


        // Aquí verificar si se alineo almenos 1 s_ref
        bool aligned = false;

        if (ac.ref_mode == "none"){
            // Aplicamos cortes SOCP evaluados en s_current
            for (const auto& qc: processed) {
                applyInnerApproximation(innerModel, qc, s_current, tempVars, tempConstrs, tempQConstrs);
            }
        } else if (ac.ref_mode == "individual"){
            for (const auto& qc: processed) {
                IndividualRefDiag diag;
                Eigen::VectorXd s_probe = computeIndividualRef(qc, qcObj, s_current, beta_processed, objSense, ac.grad_sense, ac.grad_weight, &diag);
                double movement = (s_probe -s_current).norm();

                if (!ac.mode){
                    appendDiagline(lpFileName, iteration, diag, sdiag, movement);
                }

                aligned = aligned || movement > optConfig::TOL_ZERO;
                applyInnerApproximation(innerModel, qc, s_probe, tempVars, tempConstrs, tempQConstrs);
                // esta sección se podría encapsular en un lambda para cumplir la DYR
                if (fCounter) {
                    switch (diag.fallback){
                        case FallbackReason::None:
                            fCounter->None++;
                            break;
                        case FallbackReason::NegligibleNorm:
                            fCounter->Norma_despreciable++;
                            break;
                        case FallbackReason::SmallRelativeNorm:
                            fCounter->Norma_relativa_despreciable++;
                            break;
                        case FallbackReason::OnBoundary:
                            fCounter->En_Frontera++;
                            break;
                        case FallbackReason::InKernel:
                            fCounter->En_Kernel++;
                            break;
                        default:
                            break;
                    }
                }
            }
        } else if (ac.ref_mode == "shared"){
            Eigen::VectorXd s_ref = computeSharedRef(processed, qcObj, s_current, objSense, ac.grad_sense, &sdiag);
            bool dir_ok = (sdiag.fallback != FallbackReason::NegligibleNorm);
            // Aplicamos cortes SOCP evaluados en el s_current basados en s_ref compartido
            for (const auto& qc: processed) {
                // s_probe Individual por theta independiente
                // Reutilizaremos el IndividualRefDiag para almacenar los valores de los parametros por restricciones
                IndividualRefDiag diag;
                diag.qc_name = qc.name;
                Eigen::VectorXd s_probe;
                if (!dir_ok) {
                    s_probe = s_current;
                    diag.fallback = FallbackReason::NegligibleNorm;
                } else {
                    double A    = std::max(0.0,(s_current.transpose()*qc.H_neg*s_current).value());
                    double rho2 = std::max(0.0,(s_current.transpose()*qc.H_pos*s_current).value());
                    double theta = computeThetaMax(
                        qc,
                        s_current,
                        s_ref,
                        beta_processed,
                        A,
                        rho2);
                    // Agregamos los parametros al diag
                    diag.A = A;
                    diag.rho_sq = rho2;
                    diag.gamma = A - rho2;
                    diag.theta = theta;

                    // Agregamos los fallbacks al diag
                    if (theta < 0.0) {
                        diag.fallback = FallbackReason::InKernel;   s_probe = s_current;
                    }
                    else if (theta == 0.0) {
                        diag.fallback = FallbackReason::OnBoundary; s_probe = s_current;
                    } else {
                        s_probe = s_current + theta*(s_ref - s_current);
                    }
                }
                double movement = (s_probe -s_current).norm();

                if (!ac.mode){
                    appendDiagline(lpFileName, iteration, diag, sdiag, movement);
                }

                aligned = aligned || movement > optConfig::TOL_ZERO;
                applyInnerApproximation(innerModel, qc, s_probe, tempVars, tempConstrs, tempQConstrs);
                if (fCounter) {
                    switch (diag.fallback){
                        case FallbackReason::None:
                            fCounter->None++;
                            break;
                        case FallbackReason::NegligibleNorm:
                            fCounter->Norma_despreciable++;
                            break;
                        case FallbackReason::SmallRelativeNorm:
                            fCounter->Norma_relativa_despreciable++;
                            break;
                        case FallbackReason::OnBoundary:
                            fCounter->En_Frontera++;
                            break;
                        case FallbackReason::InKernel:
                            fCounter->En_Kernel++;
                            break;
                        default:
                            break;
                    }
                }
            }
        }

        result.aligned= aligned;
        std::cout << "  > [!] Alineación activa: " << (aligned ? "Si": "No") << '\n';

        std::unique_ptr<GRBVar[]> inner_vars{innerModel.getVars()};
        // inyectamos s_current para warm_start (variables reales)
        for (int j = 0; j < numVars; ++j) {
                inner_vars[j].set(GRB_DoubleAttr_Start, s_current(j+1));
        }


        innerModel.set(GRB_IntParam_NonConvex, 0);
        innerModel.set(GRB_IntParam_OutputFlag, 0);
        innerModel.update();
        innerModel.optimize();

        // Ahora resolvemos el innerModel
        result.solverStatus = innerModel.get(GRB_IntAttr_Status);

        if (result.solverStatus == GRB_OPTIMAL || result.solverStatus == GRB_SUBOPTIMAL) {
            // Extraer el valor objetivo alcanzado
            result.objectiveValue = innerModel.get(GRB_DoubleAttr_ObjVal);

            // Reconstruir el vector Eigen s_{k+1}^*
            result.s_iteration = Eigen::VectorXd::Zero(numVars + 1);
            result.s_iteration(0) = 1.0; // La componente de homogeneización (t=1)

            for (int j = 0; j < numVars; ++j) {
                result.s_iteration(j+1) = inner_vars[j].get(GRB_DoubleAttr_X);
            }
        } else {
            // En caso de infactibilidad u otro status, rellenamos con datos seguros
            // para evitar un segmentation fault, el bucle externo manejará la parada.
            result.s_iteration = s_current;
            result.objectiveValue = 1e30; // big M
        }

        // Error relativo espacial (Norma L2)
        double norm_diff = (result.s_iteration - s_current).norm();
        double norm_curr = s_current.norm();
        result.s_error = norm_diff / std::max(1.0, norm_curr);

        // Error relativo en la función objetivo
        double abs_diff_z = std::abs(result.objectiveValue - z_current);
        result.z_error = abs_diff_z / std::max(1.0, std::abs(z_current));

        if (!ac.mode){
            lpExport(innerModel, lpFileName, iteration, s_current, result.s_iteration);
        }

        // Rollback
        for (auto& qc : tempQConstrs) { innerModel.remove(qc); }
        for (auto& c : tempConstrs)   { innerModel.remove(c); }
        for (auto& v : tempVars)      { innerModel.remove(v); }


        if (objIsNonConvex) {
            innerModel.setObjective(originalObjective, objSense);
        }

        innerModel.update();


    } catch (const GRBException& e) {
        std::cerr << "[-] Error interno de Gurobi en Iteración: " << e.getMessage() << "\n";
        try {
            for (auto& qc : tempQConstrs) { innerModel.remove(qc); }
            for (auto& c : tempConstrs)   { innerModel.remove(c); }
            for (auto& v : tempVars)      { innerModel.remove(v); }
            innerModel.update();
        } catch (...) {}
        result.solverStatus = -1;
    } catch (const std::exception& e) {
        std::cerr << "[-] Error de C++ en Iteración: " << e.what() << "\n";
        try {
            for (auto& qc : tempQConstrs) { innerModel.remove(qc); }
            for (auto& c : tempConstrs)   { innerModel.remove(c); }
            for (auto& v : tempVars)      { innerModel.remove(v); }
            innerModel.update();
        } catch (...) {}
        result.solverStatus = -1;
    }

    return result;
}
