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
#include "lpParser.h"
#include "structures.h"
#include "inner_approx.h"
#include "log.h"
#include "runtimeConfig.h"
#include <chrono>

int main(int argc, char* argv[]) {
    // Chequeamos que se hayan ingresado 2 argumentos al ejecutar
    if (argc < 2) {
        std::cerr << "Uso: ./solver_app <ruta_al_archivo_lp>" << '\n';
        return 1;
    }

    std::string lpFileName = argv[1];
    RuntimeConfig HP = parseArgs(argc, argv);
    // Agregamos linea de contador
    auto t_start = std::chrono::steady_clock::now();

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
        int objSense = model.get(GRB_IntAttr_ModelSense);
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

        GRBModel baseConvexModel = getConvexModel(model, processed, numVars);

        // Relajación convexa lista. Ahora toca conseguir el incumbente y empezar a iterar.
        std::cout << "Eliminación de restricciones cuadráticas no convexas éxitosa\n";

        // ---------------------------------------------------------------------------------------

        // 3. Resolvemos modelo original para comparar---
        //model.set(GRB_IntParam_SolutionLimit, HP.solution_limit);

        //std::cout << '\n';
        //std::cout << "Optimizando modelo original\n";
        //std::cout << "Buscando " << HP.solution_limit << " Soluciones.\n";
        //std::cout << "Esto puede tardar...\n";

        //model.set(GRB_IntParam_NonConvex, 2);
        //model.optimize();

        //int solCount_og = model.get(GRB_IntAttr_SolCount);

        //if (solCount_og>0){
            //double ObjVal = model.get(GRB_DoubleAttr_ObjVal);
            //std::cout << "Total de " << solCount_og << " soluciones factibles encontradas.\n";
            //std::cout << "Valor " << ObjVal << '\n';
            //} else {
            //throw std::runtime_error("No se encontro solución factible");
            //}


        // 3.1 Modelo auxiliar para encontrar solución interior.
        GRBModel auxModel = GRBModel(model);
        std::unique_ptr<GRBVar[]> auxVars{auxModel.getVars()};

        GRBVar nu = auxModel.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "nu");

        auxModelBuilder(auxModel, nu);

        auxModel.set(GRB_IntParam_SolutionLimit, HP.solution_limit);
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

        // Construimos el primer incumbente para el modelo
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


        // EVALUACIÓN HARDCODED DEL INCUMBENTE SOBRE LA FUNCIÓN OBJETIVO ORIGINAL
        /*
        // Evaluamos el incumbente del modelo auxiliar en el modelo original
        std::unique_ptr<GRBVar[]> vars_og {model.getVars()};
        for (int j = 0; j < numVars; ++j) {
            vars_og[j].set(GRB_DoubleAttr_Start, incumbent(j+1));
        }
        model.update();
        model.set(GRB_IntParam_OutputFlag,1);
        model.optimize();
        */

        // Función que calcula el valor objetivo del modelo original con el incumbente
        std::cout << "El valor del incumbente (auxModel) evaluado en la función obj es " << EvaluateObj(incumbent, qcObj) << '\n';



        /* Esta sección corresponde a un checkador manual de factibilidad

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
        */

        // AQUI COLOCAR el bucle con executeInnerIteration
        std::cout << "\n === 3. Inicialización Algoritmo ====\n";

        auto[best_known, has_best_known] = parseBestKnown(lpFileName);
        double GAP = std::nan("");

        Eigen::VectorXd s_current = incumbent;
        double z_current = EvaluateObj(incumbent, qcObj);

        // Almacenamiento mejores resultados
        double z_0 = z_current;
        double z_best_true = z_current;
        double z_best_inner = z_current;

        Eigen::VectorXd s_0 = s_current;
        Eigen::VectorXd s_best_true = s_current;
        Eigen::VectorXd s_best_inner = s_current;

        const int MAX_ITER= HP.max_iter;
        int k{0};
        bool converged = false;

        FallbackCounter fCounter;
        fCounter.qc_totales = static_cast<int>(processed.size());

        AlignConfig ac {HP.mode, HP.ref_mode, HP.grad_sense, HP.grad_weight, HP.beta_policy, HP.beta};

        std::cout << "\n========================================================\n";
        std::cout << "INICIANDO OPTIMIZACIÓN SECUENCIAL (INNER APPROXIMATION)\n";
        std::cout << "========================================================\n";


        while (k < MAX_ITER && !converged) {
            std::cout << "\n[ Iteración k = " << k << " ]------------------------------------\n";

            // 1. Ejecutar el oráculo de optimización local (Construye, resuelve y destruye)
            IterationResult result = executeInnerIteration(baseConvexModel, processed, qcObj, s_current, objIsNonConvex, objSense, numVars, z_current, lpFileName, k, ac, &fCounter);


            // 2. Control de Estado del Solver
            if (result.solverStatus == GRB_INFEASIBLE) {
                std::cout << "\n[!] El subproblema k=" << k << " resultó INFACTIBLE.\n";
                std::cout << ">>> El corte ha seccionado completamente la región de búsqueda local.\n";
                std::cout << ">>> (FASE 2: Aquí se implementará la perturbación / Backtracking).\n";

                // Por ahora, abortamos el ciclo para permitir el análisis post-mortem
                break;
            }
            else if (result.solverStatus != GRB_OPTIMAL && result.solverStatus != GRB_SUBOPTIMAL) {
                std::cerr << "\n[!] Falla numérica crítica. Status de Gurobi: " << result.solverStatus << '\n';
                break;
            }


            // 4. Evaluación del Criterio de Parada
            if (result.s_error <= optConfig::TOL_CONV_S && result.z_error <= optConfig::TOL_CONV_OBJ) {
                std::cout << "\n[+] CONVERGENCIA ALCANZADA en k=" << k << ".\n";

                converged = true;
            }

            // 5. Actualización variables de estado
            if (result.solverStatus == GRB_OPTIMAL) {

                bool is_best_inner = (objSense == GRB_MINIMIZE)
                    ? (result.objectiveValue < z_best_inner)
                    : (result.objectiveValue > z_best_inner);

                if (is_best_inner) {
                    z_best_inner = result.objectiveValue;
                    s_best_inner = result.s_iteration;
                }

                double z_true = EvaluateObj(result.s_iteration, qcObj);
                bool is_best_true = (objSense == GRB_MINIMIZE)
                    ? (z_true < z_best_true)
                    : (z_true > z_best_true);
                if (is_best_true) {
                    z_best_true = z_true;
                    s_best_true = result.s_iteration;
                }
            }

            // Métricas de Convergencia Rigurosas (Invariantes a la Escala)
            std::cout << "  > Estado Solver                    : " << gurobiStatusToString(result.solverStatus) << '\n';
            std::cout << "  > Valor Objetivo Local             : " << result.objectiveValue << '\n';
            std::cout << "  > Valor Objetivo Global (Factible) : " << z_best_true << '\n';
            std::cout << "  > Valor Objetivo Inner             : " << z_best_inner << '\n';
            std::cout << "  > Delta Espacial ||s||             : " << result.s_error << '\n';
            std::cout << "  > Delta Objetivo |z| (Iteraciones) : " << result.z_error << '\n';
            std::cout << "  > Resumen Fallbacks : " <<  " N_DESP : " << fCounter.Norma_despreciable << '|' <<
                                                        " N_REL : " << fCounter.Norma_relativa_despreciable << '|' <<
                                                        " BNDRY : " << fCounter.En_Frontera << '|' <<
                                                        " KRNEL : " << fCounter.En_Kernel << '|' <<
                                                        " INV_VAL : " << fCounter.Valor_Homogeneizado_Invalido << '|' <<
                                                        " NONE : " << fCounter.None << '|' << '\n' <<
                        "  > Se alinearon " << fCounter.None << " de " << fCounter.qc_totales << " QC no convexas " << '\n';

            // Escribimos el log
            if (has_best_known) {
                GAP = std::abs(z_best_true - best_known)/std::max(1.0,std::abs(best_known) ) * 100; // GAP relativo porcentual
                std::cout << " >>> El GAP actual es: " << GAP << '\n';
                log(lpFileName, k, result, z_best_true, &fCounter, &GAP);
            } else {
                // Escribimos el log sin el GAP
                log(lpFileName, k, result, z_best_true, &fCounter);
            }

            // LIMPIEZA FCOUNTER
            fCounter.Norma_despreciable = 0;
            fCounter.Norma_relativa_despreciable = 0;
            fCounter.En_Frontera = 0 ;
            fCounter.En_Kernel = 0;
            fCounter.Valor_Homogeneizado_Invalido = 0;
            fCounter.None = 0;

            // Actualización iterador
            s_current = result.s_iteration;
            z_current = result.objectiveValue;
            ++k;

        }
        log(lpFileName, HP);

        // Resumen post bucle
        if (!converged && k == MAX_ITER) {
            std::cout << "\n[-] ALERTA: Límite máximo de iteraciones (" << MAX_ITER << ") alcanzado sin convergencia.\n";
            std::cout << ">>> Posible comportamiento cíclico (chattering) cerca de la frontera de los conos.\n";
        }

        std::cout << "\n=== Mejor Solución Encontrada ===\n";
        std::cout << "Valor inicial (z_0):  " << z_0 << '\n';
        std::cout << "Mejor Valor Encontrado (z_best_true):  " << z_best_true   << '\n';
        if (has_best_known) {
           std::cout << "Mejor cota primal: " << best_known << '\n'
                     << "GAP Final:  " << GAP << "%\n";
        }
        std::cout << "Hiperparámetros usados: \n" << "| MAX-ITER       | :" << HP.max_iter << '\n'
                                                  << "| Solution-limit | :" << HP.solution_limit << '\n'
                                                  << "| Modo           | :" << (HP.mode ? "Evaluación" : "Debug") << '\n'
                                                  << "| Alineación     | :" << HP.ref_mode << '\n'
                                                  << "| GRAD-Sense     | :" << HP.grad_sense << '\n'
                                                  << "| GRAD-Weight    | :" << HP.grad_weight << '\n'
                                                  << "| Beta-policy    | :" << HP.beta_policy << '\n'
                                                  << "| Beta           | :" << HP.beta << '\n';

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


    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();

    log(lpFileName, elapsed);
    std::cout << "Tiempo de ejecución: " << elapsed << "s\n";
    std::cout << "\n=== Ejecución Finalizada ===" << '\n';
    return 0;
}
