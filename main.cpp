#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include "gurobi_c++.h"
#include <stdexcept>
#include <Eigen/Eigenvalues> // Funciona sin este header, pero es buena práctica por el solver
#include <Eigen/Dense>
#include <memory>
#include "config.h"
#include "structures.h"


// declaraciones previas
GRBModel getLinearRelaxation(GRBModel& og_model);
GRBQuadExpr homogeneizedToGurobi(const Eigen::MatrixXd& H, GRBVar* vars);
GRBLinExpr vectorToGurobi(const Eigen::VectorXd& H, GRBVar* vars);
void applyInnerApproximation(GRBModel& model, const QuadraticObject& qc, const Eigen::VectorXd& s_star);
void applyEpigraphConstraint(GRBModel& model, const QuadraticObject& qc, const Eigen::VectorXd& s_star, GRBVar& z_var, int objSense);

int main(int argc, char* argv[]) {
    // Chequeamos que se hayan ingresado 2 argumentos al ejecutar
    if (argc < 2) {
        std::cerr << "Uso: ./solver_app <ruta_al_archivo_lp>" << '\n';
        return 1;
    }

    std::string lpFileName = argv[1];
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Archivo: " << lpFileName << '\n';

    try {
        // Config entorno
        GRBEnv env = GRBEnv(true);
        env.set("LogFile", "analisis.log");
        env.set(GRB_IntParam_OutputFlag, 0); 
        env.start();

        // Carga y actualización del modelo
        GRBModel model = GRBModel(env, lpFileName);
        model.update(); 
        
        // 0. Preprocesamiento
        std::cout << "=== 0. Preprocesamiento ===\n";

        int numVars = model.get(GRB_IntAttr_NumVars);
        int numQConstrs = model.get(GRB_IntAttr_NumQConstrs);
        bool objIsNonConvex = false;

        
        //---

        // Análisis de la función objetivo
        std::cout << "Analisis Funcion Objetivo \n";
        
        QuadraticObject qcObj;
        constraintProcessing::procesarQuadraticFO(model, qcObj, objIsNonConvex);

        //---

        // Vector para almacenar instancias de restricciones cuadráticas no convexas
        std::vector<QuadraticObject> processed;
        processed.reserve(numQConstrs); 
        
        // Análisis Restricciones
        if (numQConstrs == 0) {
            std::cout << "El modelo es Lineal o no se detectaron restricciones cuadráticas." << '\n';
            return 0;
        }
        std::cout << '\n';
        std::cout << "Restricciones Cuadráticas (m_Q): " << numQConstrs << '\n';
        std::cout << "Analisis Restricciones \n";
        
        
        // Procesamos restricciones cuadráticas
        std::unique_ptr<GRBQConstr[]> qConstrs{model.getQConstrs()};
        for (int i{0}; i < numQConstrs; ++i) {
            constraintProcessing::procesarQuadraticConstraints(model, qConstrs[i], i, processed);
        }
        
       
        


        // 2. Construcción de aproximación interior convexa (QCP)
        std::cout << "=== 2. Aproximación interior convexa ===\n";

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
        for (const auto& qc: processed) {
            try{
                innerModel.remove(cloned_QConstrs[qc.id]);
            } catch (const GRBException& e) {
                std::cerr << "Error borrando " << qc.name << ": " << e.getMessage() << '\n';
            } 
        }
        
        
        /*GRBQConstr* cloned_QConstrs = innerModel.getQConstrs();
        // eliminar restricciones cuadráticas no convexas (originales)
        for (const auto& qc: processed) {
            if (!qc.isObjective) {
                try{
                    innerModel.remove(cloned_QConstrs[qc.id]);
                } catch (const GRBException& e) {
                    std::cerr << "Error borrando " << qc.name << ": " << e.getMessage() << '\n';
                }
            }
        }
        delete[] cloned_QConstrs;
        */
        // Relajación convexa lista. Ahora toca conseguir el incumbente y empezar a iterar.
        std::cout << "Eliminación de restricciones cuadráticas no convexas éxitosa\n";

        // ---------------------------------------------------------------------------------------

        // 3. Resolvemos modelo original para comparar---
        model.set(GRB_IntParam_SolutionLimit, 5);

        std::cout << '\n';
        std::cout << "Optimizando modelo original\n";
        std::cout << "Buscando " << 5 << " Soluciones.\n";
        std::cout << "Esto puede tardar...\n";
        
        model.set(GRB_IntParam_NonConvex, 2);
        model.optimize();
        
        int solCount_og = model.get(GRB_IntAttr_SolCount);

        if (solCount_og>0){
            double ObjVal = model.get(GRB_DoubleAttr_ObjVal);
            std::cout << "Total de " << solCount_og << " soluciones factibles encontradas.\n";
            std::cout << "Valor " << ObjVal << '\n';
        } else {
            throw std::runtime_error("No se encontro solución factible");
        }

        /*
        Eigen::VectorXd incumbent_og = Eigen::VectorXd::Zero(numVars+1);
        incumbent_og(0)= 1.0; // t = 1 

        
        std::unique_ptr<GRBVar[]> vars_og {model.getVars()};
        for (int j{0}; j< numVars; ++j) {
            incumbent_og(j+1) = vars_og[j].get(GRB_DoubleAttr_X);
            std::cout << incumbent_og(j+1) << '\n';
        }

        std::cout << '\n';
        */

        // 3.1 Modelo auxiliar para encontrar solución interior.
        GRBModel auxModel = GRBModel(model);
        std::unique_ptr<GRBVar[]> auxVars{auxModel.getVars()};

        GRBVar nu = auxModel.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "nu");

        auxModelBuilder(auxModel, nu);

        auxModel.set(GRB_IntParam_SolutionLimit, 5);
        auxModel.set(GRB_IntParam_OutputFlag, 0);
        auxModel.set(GRB_IntParam_NonConvex, 2);
        // auxModel.set(GRB_DoubleAttr_TimeLimit, 60.0);

        auxModel.optimize();

        int solCount = auxModel.get(GRB_IntAttr_SolCount);
        std::cout << '\n';
        std::cout << "Empezando busca de incumbente en modelo auxiliar...\n";

        if (solCount > 0) {
            double nu_val = nu.get(GRB_DoubleAttr_X);
            // Checkeo precisión
            if (nu_val > optConfig::TOL_INTERIOR_POINT) {
                std::cout << "[!] Punto interior localizado...\n";
                std::cout << "nu con valor: " << nu_val << '\n';
            } else {
                std::cout << "[-] Punto en la frontera o en el interior, prácticamente nulo...\n";
            }
            //double ObjVal = auxModel.get(GRB_DoubleAttr_ObjVal);
            std::cout << "Total de " << solCount << " soluciones factibles encontradas.\n";
        } else {
            throw std::runtime_error("No se encontro solución factible");
        }

        Eigen::VectorXd incumbent = Eigen::VectorXd::Zero(numVars+1);
        incumbent(0)= 1.0; // t = 1 
        for (int j{0}; j< numVars; ++j) {
            if (auxVars[j].get(GRB_StringAttr_VarName) == "nu") {
                std::cout << "Si incluye nu el array...\n";
                continue;
            } else {
            incumbent(j+1) = auxVars[j].get(GRB_DoubleAttr_X);
            std::cout << incumbent(j+1) << '\n';
            }
        }

        // model.reset(1);
        // Evaluamos el incumbente del modelo auxiliar en el modelo original
        std::unique_ptr<GRBVar[]> vars_og {model.getVars()};
        for (int j = 0; j < numVars; ++j) {
            vars_og[j].set(GRB_DoubleAttr_Start, incumbent(j+1));
        }

        // EVALUACIÓN HARDCODED DEL INCUMBENTE SOBRE LA FUNCIÓN OBJETIVO ORIGINAL
        /*
        model.update();
        model.set(GRB_IntParam_OutputFlag,1);
        model.optimize();
        */

        // AQUI AGREGAR LA FUNCIÓN QUE VALUE EL INCUMBENTE EN LA FUNCIÓN OBJETIVO
        double value_incumbent_obj = EvaluateObj(incumbent, qcObj);
        std::cout << "El valor del incumbente (auxModel) evaluado en la función obj es " << value_incumbent_obj << '\n';

        //double objVal_nu = model.get(GRB_DoubleAttr_ObjVal);
        
        //std::cout << "El valor de la función objetivo evaluado en nu " << objVal_nu << '\n';
        // ---
        
        // checkamos manualmente si efectivamente la solución es factible en las restricciones cuadráticas
        std::cout << "Revisión manual factibilidad solución modelo original, sobre NLQC.\n";
        int checker = 0;
        for (const auto& qc: processed) {
            if (!freeSetGenerator::CheckConstraintSatisfaction(qc, incumbent, incumbent)) {
                std::cout << "Restricción " << qc.name << " Infactible en el innerModel.\n";
                ++checker;
            }
        }
        if (checker==0) {
            std::cout << "Valor del checker " << checker << '\n';
            std::cout << "InnerModel factible sobre s^*\n";
        } else {
            std::cout << "Valor del checker " << checker << '\n';
            std::cout << "InnerModel infactible sobre s^*\n";
            std::cout << "Análisis requerido...\n";
        }
        
        // 2.1 Aplicamos truco de epígrafe

        int objSense = innerModel.get(GRB_IntAttr_ModelSense);
        std::cout << '\n';
        GRBVar z_epigraph;
        
        // Agregamos la variable y se modifica la función objetivo
        if (objIsNonConvex) {
            std::cout << "Aplicamos reformulación del epigrafe...\n";
            z_epigraph = innerModel.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "z");
            innerModel.update();

            innerModel.setObjective(GRBLinExpr(z_epigraph), objSense);
        }

        applyEpigraphConstraint(innerModel, qcObj, incumbent, z_epigraph, objSense);
        // 2.2 Agregamos las aproximaciones interiores al modelo
        for (const auto& qc: processed) {
            applyInnerApproximation(innerModel, qc, incumbent);   
        }

        std::cout << '\n';
        std::cout << "Contrucción innerModel éxitosa\n";
        innerModel.set(GRB_IntParam_NonConvex, 0);

        std::cout << "InnerModel listo para ser ejecutado...\n";
        innerModel.write("debug_innerModel.lp");
        std::cout << "Archivo 'debug_innerModel.lp'generado...\n";
        
        
        std::cout << '\n';
        std::cout << "Inyectando Warm Start (s*) al InnerModel...\n";
        GRBVar* inner_vars = innerModel.getVars();
        
        // Mapeamos incumbent(j+1) a vars[j] ya que incumbent(0) corresponde a t=1
        for (int j = 0; j < numVars; ++j) {
            inner_vars[j].set(GRB_DoubleAttr_Start, incumbent(j+1));
        }
        
        // Inicializamos la variable del epígrafe si existe
        if (objIsNonConvex) {
            // Extraemos el valor objetivo del modelo original evaluado en s*
            double objVal_og = auxModel.get(GRB_DoubleAttr_ObjVal);
            z_epigraph.set(GRB_DoubleAttr_Start, objVal_og);
        }
        delete[] inner_vars;
        std::cout << '\n';
        
        //innerModel.set(GRB_IntParam_NumericFocus, 3);
        //innerModel.set(GRB_IntParam_BarHomogeneous, 1);
    
        innerModel.update();
        std::cout << "Optimizando InnerModel...\n";
        try{
            innerModel.optimize();
        } catch (const GRBException& e) {
            if (e.getErrorCode() == 10020) {
                std::cerr << "\n>>> [ALERTA DE RIGOR] ERROR 10020: Matriz no-PSD detectada.\n";
                std::cerr << ">>> Gurobi exige un ajuste diagonal (eigenvalue negativo).\n";
                std::cerr << ">>> Acción requerida: Abre 'debug_modelo_convexo.lp' y busca términos cuadráticos negativos.\n\n";
            }
            throw;
        }

        int status_final = innerModel.get(GRB_IntAttr_Status);

        if (status_final == GRB_OPTIMAL) {

            std::cout << "\n[+] La optimización ha sido exitosa (Óptimo matemático demostrado)\n";
            std::cout << "Valor Objetivo: " << innerModel.get(GRB_DoubleAttr_ObjVal) << '\n';
        
        } else if (status_final == GRB_SUBOPTIMAL) {

            std::cout << "\n[~] El InnerModel finalizó en estado SUBÓPTIMO (Status 13).\n";
            std::cout << ">>> Esto indica un mal condicionamiento numérico en la matriz de los conos.\n";
            std::cout << ">>> Gurobi logró mantener una solución factible, pero no puede garantizar la optimalidad.\n";
            std::cout << "Valor Objetivo Subóptimo: " << innerModel.get(GRB_DoubleAttr_ObjVal) << '\n';
            
        } else if (status_final == GRB_INFEASIBLE) {
            std::cout << "\n[!] El InnerModel es INFACTIBLE. Iniciando cálculo del IIS...\n";
            
            // Computar el subsistema irreducible inconsistente
            innerModel.computeIIS();
            innerModel.write("innerModel_infactible.ilp");
            std::cout << "[*] Archivo 'innerModel_infactible.ilp' generado exitosamente.\n\n";
            
            // Inspección de restricciones lineales
            GRBConstr* constrs = innerModel.getConstrs();
            int nConstrs = innerModel.get(GRB_IntAttr_NumConstrs);
            std::cout << "--- Restricciones Lineales en Conflicto (IIS) ---\n";
            for (int i = 0; i < nConstrs; ++i) {
                if (constrs[i].get(GRB_IntAttr_IISConstr) == 1) {
                    std::cout << "- " << constrs[i].get(GRB_StringAttr_ConstrName) << '\n';
                }
            }
            delete[] constrs;

            // Inspección de restricciones cuadráticas
            GRBQConstr* qconstrs = innerModel.getQConstrs();
            int nQConstrs = innerModel.get(GRB_IntAttr_NumQConstrs);
            std::cout << "--- Restricciones Cuadráticas en Conflicto (IIS) ---\n";
            for (int i = 0; i < nQConstrs; ++i) {
                if (qconstrs[i].get(GRB_IntAttr_IISQConstr) == 1) {
                    std::cout << "- " << qconstrs[i].get(GRB_StringAttr_QCName) << '\n';
                }
            }
            delete[] qconstrs;
            
            std::cout << "\n>>> Revisa el archivo 'innerModel_infactible.ilp' para evaluar analíticamente el conflicto geométrico.\n";
        
        } else {
            std::cout << "\n[?] El InnerModel terminó con un estado inesperado: " << status_final << '\n';
        }

        std::cout << "Estado final del Solver: " << status_final << '\n';

    } catch (const GRBException& e) {
        std::cerr << "[Error Gurobi] Código: " << e.getErrorCode() << " - " << e.getMessage() << '\n';
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[Error C++] " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "[Error] Excepción no manejada." << '\n';
        return 1;
    }

    std::cout << "\n=== Ejecución Finalizada ===" << '\n';
    return 0;
}