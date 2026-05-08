#include <iostream>
#include <stdexcept>
#include <cmath>
#include <Eigen/Dense>
#include "gurobi_c++.h"
#include "config.h"
#include "structures.h"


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

    int num_rows = qc.M_pos.rows();
    int num_vars = qc.M_pos.cols()-1;

    try {
        // Agregamos las restricciones 
        GRBQuadExpr lhs_convex = 0;
        for (int k{0}; k < num_rows; ++k) {
            // Si la fila es muy cercana a 0, la saltamos
            if (qc.M_pos.row(k).cwiseAbs().maxCoeff()<optConfig::TOL_ZERO) {continue;}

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
            GRBConstr x_def = model.addConstr(X_k == X_lin, "X_def" + qc.name + "_" + std::to_string(k));
            tempConstr.push_back(x_def);
            lhs_convex += X_k * X_k;
        }

        GRBLinExpr lhs_taylor = 0;
        Eigen::VectorXd v = -2.0 * qc.H_neg * s_star;

        lhs_taylor += v(0);
        for (int j{1}; j < num_rows; ++j) {
            if (std::abs(v(j)) > optConfig::TOL_ZERO) {
                lhs_taylor += v(j) * vars[j-1];
            }
        }

        double scalar_const = (s_star.transpose() * qc.H_neg * s_star).value();
        lhs_taylor+=scalar_const;
        
        if (objSense == GRB_MINIMIZE) {
            lhs_taylor -= z_var;
        } else {
            lhs_convex *= -1.0;
            lhs_taylor = lhs_taylor * (-1.0) + z_var;
        }

        GRBQConstr q_cut = model.addQConstr(lhs_convex + lhs_taylor <= 0, "Epigraph_Constraint");
        tempQConstr.push_back(q_cut);
        //std::cout << "Relajación epígrafe añadida exítosamente...\n";

    }catch (const std::exception& e) {
        std::cerr << "Error generando restricción epígrafe: " << e.what() << "\n";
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


IterationResult executeInnerIteration(
    GRBModel& innerModel,
    const std::vector<QuadraticObject>& processed, 
    const QuadraticObject& qcObj, 
    const Eigen::VectorXd& s_current, 
    bool& objIsNonConvex,
    int& objSense,
    int& numVars,
    double& z_current 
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
        
        
        // Aplicamos cortes SOCP evaluados en s_current
        for (const auto& qc: processed) {
            applyInnerApproximation(innerModel, qc, s_current, tempVars, tempConstrs, tempQConstrs);  
        }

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
        result.solverStatus = -1; 
    } catch (const std::exception& e) {
        std::cerr << "[-] Error de C++ en Iteración: " << e.what() << "\n";
        result.solverStatus = -1;
    }

    return result;
}