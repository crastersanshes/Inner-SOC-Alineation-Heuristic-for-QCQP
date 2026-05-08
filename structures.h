#ifndef GUROBI_ANALYZER_H
#define  GUROBI_ANALYZER_H

/*
 * Construcción objeto para extracción de matriz y vectores en restricción cuadrática
 */

#include <iostream>
#include <string>
#include <Eigen/Dense>
#include <stdexcept>
#include <cmath>
#include "gurobi_c++.h"
#include <memory>
#include "config.h"


/*
 * Objeto base, para rellenar con los datos de una restricción
 */
struct QuadraticObject{
    int id;
    GRBQConstr qconstr;
    std::string name;
    bool isObjective = false;
    char sense;

    // Datos originales de la restricción
    Eigen::MatrixXd Q;
    Eigen::VectorXd b;
    double c;

    // Datos procesados
    Eigen::MatrixXd H;              // Matrix Extendida
    Eigen::MatrixXd H_pos;          // Matrix Extendida positva, SDP
    Eigen::MatrixXd H_neg;          // Matrix Extendida negativa, SDP

    // Matriz de transformación para forma SOC canónica
    Eigen::MatrixXd M_pos;
    
};

/*
 Objeto para retornar el estado análitico de cada iteración 
 */

 // AGREGAR METRICAS RESULTADO MÉTRICAS DE ERROR A ESTA STRUCT
struct IterationResult {
    Eigen::VectorXd s_iteration;
    double objectiveValue;
    int solverStatus;
    double z_error;
    double s_error;
};


/*
 * Clase constructora que analiza la expresión cuadrática, sea restricción o función objetivo y las
 * asocia cada elemento, Q, b, c a una clase QuadraticObject que almacena estos datos
 */
class GurobiAnalyzer{
    private:
        // Metodo para rellenar la structura de datos desde una expresión
        static void extractPolynomial(GRBQuadExpr& expr, int numVars, QuadraticObject& data){
            data.Q = Eigen::MatrixXd::Zero(numVars, numVars);
            data.b = Eigen::VectorXd::Zero(numVars);

            // Extracción Matriz Q
            for (unsigned int k{0}; k < expr.size(); ++k) // usamos unsigned por tipo de .size(), size() solo considera variables cuadráticas
                { 
                double coeff = expr.getCoeff(k);
                GRBVar v1 = expr.getVar1(k);
                GRBVar v2 = expr.getVar2(k); // al ser expresiones cuadráticas, cada monomio tiene a lo mas 2 variables

                // Obtener índices mapeados a la matriz (0 ... n-1) 
                int i = v1.index();
                int j = v2.index();

                // Verificación de seguridad (sin esto, derepente daba error)
                if (i >= numVars || j >= numVars) {
                    throw std::string("Error: Índice de variable excede dimensión detectada.");
                }

                // Contrucción de matriz simétrica
                if (i == j) {
                    data.Q(i, j) += coeff;
                } else {
                    data.Q(i, j) += coeff / 2.0;
                    data.Q(j, i) += coeff / 2.0;
                }
            }
            
            // Extracción vector b
            GRBLinExpr lin_expr = expr.getLinExpr();
            for (unsigned int k{0}; k< lin_expr.size(); ++k){

                double coeff_lin = lin_expr.getCoeff(k);
                GRBVar lin_v = lin_expr.getVar(k);
                int i = lin_v.index();
                if (i < numVars){
                    data.b(i) += coeff_lin;
                }

            }

            // Extracción constante c
            data.c = lin_expr.getConstant();
        }

    public:
        // función para extracción de expresiones en restricciones
        static QuadraticObject extractParameters(GRBModel& model, GRBQConstr& qc, int index_id){
            QuadraticObject data;

            data.id = index_id;

            int numVars = model.get(GRB_IntAttr_NumVars);
            try { 
                data.name = qc.get(GRB_StringAttr_QCName);
                if (data.name.empty() || data.name == "Sin Nombre") {
                    data.name = "Auto_QC_" + std::to_string(index_id);
                }} 
            catch (...) {
                 data.name = "Auto_QC_" + std::to_string(index_id);}
        
            GRBQuadExpr expr = model.getQCRow(qc);
            extractPolynomial(expr, numVars, data);
            
            // Corrección forma canónica
            double rhs = qc.get(GRB_DoubleAttr_QCRHS);
            data.c -= rhs; 

            data.sense = qc.get(GRB_CharAttr_QCSense);
            
            if (data.sense == GRB_GREATER_EQUAL) {
                data.Q *= -1.0;
                data.b *= -1.0;
                data.c *= -1.0;
            }

            return data;       
        }

        //función sobrecargada para extracción de expresión en función objetivo
        static QuadraticObject extractParameters(const GRBModel& model){

            QuadraticObject data;
            data.name = std::string("ObjectiveFunction");
            int numVars = model.get(GRB_IntAttr_NumVars);

            try{
                GRBQuadExpr expr = model.getObjective();
                extractPolynomial(expr, numVars, data);
                return data;

            } catch (GRBException& e) {
            // Si falla, probablemente sea lineal puro o no se inicializó bien
            throw std::runtime_error("Error extrayendo objetivo: " + e.getMessage());
        }
        }

        // Construye la matrix extendida (homogeneización)
        static Eigen::MatrixXd ExtendedMatrix_Builder (const QuadraticObject& obj){
            try{
                int n = obj.Q.rows();
                int n_new = n + 1;

                // Creamos la matriz nueva de n+1xn+1
                Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n_new, n_new); 

                // Insertamos c en la posición (0,0)
                H(0,0) = obj.c;

                // Insertamos b/2 en lo que resta de primera fila y columna
                H.block(0,1,1,n) = obj.b.transpose() / 2.0; // INSERTAMOS EN FILA
                H.block(1,0,n,1) = obj.b / 2.0; // INSERTAMOS EN COLUMNA 

                // Insertamos Q en la matriz restante.
                H.block(1,1,n,n) = obj.Q;

                return H;
            } catch (const std::exception& e) {
                std::string mensaje_error = "Error critico en matriz extendida. Causa original: ";
                mensaje_error += e.what(); 
                throw std::runtime_error(mensaje_error);
            }
        }
};


class freeSetGenerator {
    public:
        // función que calcula el gradiente de f(s) = sqrt(s_star^t * H_neg * s_star), se usa en un bucle for
        static Eigen::VectorXd computeGradient(const Eigen::MatrixXd& H_neg, const Eigen::VectorXd& s_star){
            Eigen::VectorXd numerator = H_neg * s_star;
            double inner_prod = s_star.transpose().dot(numerator);

            // Tolerancia restrictiva, para encontrar división por 0
            if (inner_prod < optConfig::TOL_FEASIBILITY) throw std::runtime_error("El punto s_star no activa la parte negativa");
        
            double denominator = std::sqrt(inner_prod);            
            return numerator / denominator;
        }

        // función que evalua si el punto es factible en la restricción cuadrática X
        // Creo que esta función esta demás para los propósitos actuales del programa
        static bool CheckConstraintSatisfaction(const QuadraticObject& qc,const Eigen::VectorXd& s_star, const Eigen::VectorXd& s){
            try {
                Eigen::VectorXd grad = computeGradient(qc.H_neg, s_star);
                
                // RHS, grad f(s*)^T * s
                double linear_val = grad.dot(s);
                double linear_squared = linear_val*linear_val;

                // cierta tolerancia permisiva para que el RHS de la desigualdad sea positivo
                // si es falso , claramente no cumple la restricción
                if (linear_val < optConfig::TOL_FEASIBILITY) {
                    std::cout << "[Invalidez Geométrica]: Falla por negatividad LHS\n";
                    return false;}

                // LHS s^t * H_pos * s
                double convex_val = (s.transpose()* qc.H_pos * s).value();
                
                // slack entre LHS y RHS
                double slack = linear_squared - convex_val;


                if (convex_val > (linear_squared + optConfig::TOL_FEASIBILITY)) {
                    std::cout << "[Solución Infactible]: s infactible sobre innerApprox\n";
                    return false;
                }

                std::cout << "[Restricción Factible]:\n";
                std::cout << "Valor del slack entre RHS y LHS " << slack << '\n';

                return true;
            } catch (const std::exception& e) {
                std::cout << "[Error Análitico]: " << e.what() << '\n';
                return true;}
        }
};

class constraintProcessing{
    public:
        static void procesarQuadraticFO(GRBModel& model, QuadraticObject& qcObj, bool& isNonConvex){
            try{    
                qcObj = GurobiAnalyzer::extractParameters(model);
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_obj(qcObj.Q);

                if (es_obj.info()== Eigen::Success){
                    Eigen::VectorXd obj_lambdas = es_obj.eigenvalues();
                    double minLambda = obj_lambdas.minCoeff();
                    
                    std::cout << "Nombre: " << qcObj.name << '\n';
                    
                    // std::cout << "Espectro (Eigenvalues): " << obj_lambdas.transpose() << '\n';
                    std::cout << "Valor Propio Mínimo: " << minLambda << '\n';

                    if (minLambda <= -optConfig::TOL_EIGENVALUE){
                        std::cout << "-> Estado: expresión de f.o NO CONVEXA" << '\n';
                        std::cout << "Registrando para aplicar truco del epígrafe\n";
                        
                        qcObj.isObjective = true; // marcamos el objeto
                        isNonConvex = true;

                        qcObj.H = GurobiAnalyzer::ExtendedMatrix_Builder(qcObj);
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> H_es(qcObj.H);

                        if (H_es.info() == Eigen::Success) {
                            Eigen::VectorXd H_lambdas = H_es.eigenvalues();
                            Eigen::MatrixXd P = H_es.eigenvectors();
                            
                        

                            // Separación espectral
                            qcObj.H_pos = P * H_lambdas.cwiseMax(0.0).asDiagonal() * P.transpose();
                            qcObj.H_neg = P * (-H_lambdas).cwiseMax(0.0).asDiagonal() * P.transpose();
                            
                            qcObj.M_pos = H_lambdas.cwiseMax(0.0).cwiseSqrt().asDiagonal() * P.transpose();
                            qcObj.M_pos = (qcObj.M_pos.array().abs() > optConfig::TOL_SPECTRAL_SQRT).select(qcObj.M_pos, 0.0);

                            // Guardamos en el vector para procesarlo después
                            //processed.push_back(std::move(qcObj));
                            
                            
                        } else {
                            throw std::runtime_error("Falló diagonalización de H para f.o");
                        }
                    } else {
                        std::cout << "-> Estado: CONVEXA (PSD)" << '\n';
                        isNonConvex = false;
                        return;
                    }
                } else {
                    std::cout << "[Error] Falló la diagonalización de la función objetivo.\n";
                    isNonConvex = false;
                    return;
                }
            } catch (const std::exception& e){
                std::cout << "Nota: " << e.what() << " (Revisar linealidad de la función)\n";
                isNonConvex = false;
            }
        }

        static void procesarQuadraticConstraints(GRBModel& model,GRBQConstr& qc , const int id, std::vector<QuadraticObject>& processed) {
                try{
                    QuadraticObject inst_qc = GurobiAnalyzer::extractParameters(model, qc, id);
                    
                    // Asignamos una handler para la restricción original en el objeto
                    inst_qc.qconstr = qc;

                    std::string originalName = qc.get(GRB_StringAttr_QCName);
                    if (originalName.empty()) { 
                        qc.set(GRB_StringAttr_QCName, inst_qc.name);
                    }

                    std::cout << "\n[Restricción ID " << id << ": " << inst_qc.name << "]" << '\n';

                    
                    // Visualización acotada, solo si numVars menor o igual a 10
                    /*if (numVars <= 10) {
                        std::cout << "Matriz Q:\n" << inst_qc.Q << '\n';
                    } else {
                        std::cout << "Matriz Q extraída (" << numVars << "x" << numVars << ")" << '\n';
                    }
                    */

                    // Diagonalización, usamos SelfAdjointEigenSolver ya que Q es simétrica
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(inst_qc.Q);
                    
                    if (eigensolver.info() != Eigen::Success) {
                        std::cout << "Error: Falló la diagonalización." << '\n';
                        return;
                    }

                    Eigen::VectorXd lambdas = eigensolver.eigenvalues();
                    double minLambda = lambdas.minCoeff();

                    // Corrección warning: Usamos la variable o la eliminamos. Aquí la mostramos.
                    // std::cout << "Espectro (Eigenvalues): " << lambdas.transpose() << '\n';
                    // std::cout << "Valor Propio Mínimo: " << minLambda << '\n';

                    // Diagnóstico Final
                    if (minLambda >= -optConfig::TOL_EIGENVALUE) {
                        std::cout << "-> Estado: CONVEXA (PSD), saltando siguiente iteración..." << '\n';
                        return;

                    } else {
                        std::cout << "-> Estado: NO CONVEXA (Indefinida)\n";
                        // std::cout << "  Candidata para generar cortes de intersección\n";
                    }

                    


                    // std::cout << "Realizando homogeneización, diagonalización y separación espectral.\n";                
                    
                    // Homogeneización
                    inst_qc.H = GurobiAnalyzer::ExtendedMatrix_Builder(inst_qc);

                    
                    // Diagonalización 
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> H_eigensolver(inst_qc.H);
                    
                    if (H_eigensolver.info() != Eigen::Success) {
                        throw std::runtime_error("Falló la diagonalización de la matriz homogeneizada.");
                    }

                    // Separación espectral
                    // Instanciamos los Eigenvalues y los Eigenvectors
                    Eigen::VectorXd H_lambdas = H_eigensolver.eigenvalues();
                    Eigen::MatrixXd P = H_eigensolver.eigenvectors();

                    // Armamos vectores con los eigenvalues positivos y negativos respectivamente
                    Eigen::VectorXd v_pos = H_lambdas.cwiseMax(0.0);
                    Eigen::VectorXd v_neg = (-H_lambdas).cwiseMax(0.0);

                    // Armamos las matrices H+ y H-
                    // checkar como asegurar esto dado los conceptos de precisión de los floating point
                    inst_qc.H_pos = P * v_pos.asDiagonal() * P.transpose();
                    inst_qc.H_neg = P * v_neg.asDiagonal() * P.transpose();

                    inst_qc.M_pos = v_pos.cwiseSqrt().asDiagonal() * P.transpose();
                    inst_qc.M_pos = (inst_qc.M_pos.array().abs() > optConfig::TOL_SPECTRAL_SQRT).select(inst_qc.M_pos, 0.0);

                    processed.push_back(std::move(inst_qc));
                    // Por el continue, si llegamos hasta aqui, la restricción es no convexa
                    std::cout << '\n';


                    } catch (const std::exception& e){
                        std::cerr << ">>> ERROR AL ANALIZAR RESTRICCIÓN ID " << id << ": " << e.what() << '\n';
                        std::cerr << ">>> Saltando a la siguiente restricción..." << '\n';
                    }
            }
        
};


inline void auxModelBuilder(GRBModel& auxModel, GRBVar& nu){ // Se podría agregar processed a la firma de la función para agregar la holgura a solo restricción cuadráticas no convexas
    try{
        std::cout << "Procesando modelo auxiliar para encontrar soluciones interiores...\n";
        int numQConstrs = auxModel.get(GRB_IntAttr_NumQConstrs);
        int numVars = auxModel.get(GRB_IntAttr_NumVars);


        // Continuizamos variables
        std::unique_ptr<GRBVar[]> vars{auxModel.getVars()};
        for(int i{0}; i < numVars;++i){
            if (vars[i].get(GRB_CharAttr_VType)!=GRB_CONTINUOUS){
                vars[i].set(GRB_CharAttr_VType, GRB_CONTINUOUS);
            }
        } 

        // Modificamos restricciones cuadráticas
        // ASUMIMOS QUE EL SENSE DE LA RESTRICCIÓN ES GRB_LESS_EQUAL 
        std::unique_ptr<GRBQConstr[]> qConstrs{auxModel.getQConstrs()};
        for(int i{0}; i < numQConstrs; ++i){
            GRBQuadExpr qcexpr = auxModel.getQCRow(qConstrs[i]);
            double qcRHS = qConstrs[i].get(GRB_DoubleAttr_QCRHS);
            std::string qcname = qConstrs[i].get(GRB_StringAttr_QCName);

            char originalSense = qConstrs[i].get(GRB_CharAttr_QCSense);
            
            if (originalSense == GRB_LESS_EQUAL) {
                qcexpr.addTerm(1.0, nu); // q(x) + nu <= RHS
                auxModel.addQConstr(qcexpr <= qcRHS, qcname + "_auxMod");
            }
            else if (originalSense == GRB_GREATER_EQUAL) {
                qcexpr.addTerm(-1.0, nu); // q(x) - nu >= RHS
                auxModel.addQConstr(qcexpr >= qcRHS, qcname + "_auxMod");
            }

            auxModel.remove(qConstrs[i]);
            
            //auxModel.addQConstr(qcexpr - nu <= qcRHS, name + "_auxMod");
            
        }
        

        // Modificamos función objetivo
        auxModel.setObjective(GRBLinExpr(nu), GRB_MAXIMIZE);
        auxModel.update();

        std::cout << "Modelo procesado con exito...\n";
    } catch (const GRBException& e){
            std::cout << "Error de Gurobi " << e.getMessage() << '\n';
        }
}

inline double EvaluateObj(const Eigen::VectorXd& incumbent, const QuadraticObject& qcObj){
    if (qcObj.H.size()>0) {
        // Obtenemos la matriz relevante para el cálculo de la función objetivo
        return (incumbent.transpose() * qcObj.H * incumbent).value();
    } else {
        int n = qcObj.Q.rows();
        
        // usamos las últimas n entradas del incumbente (ignoramos el 1)
        Eigen::VectorXd s = incumbent.tail(n); 
        
        double quad_part = (s.transpose() * qcObj.Q * s).value();
        double lin_part  = (qcObj.b.transpose() * s).value();
        
        return quad_part + lin_part + qcObj.c;
    }

}


#endif 
