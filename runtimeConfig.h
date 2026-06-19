#ifndef RUNTIME_H
#define RUNTIME_H

struct RuntimeConfig{
    // base
    int max_iter = 250;
    int solution_limit = 5;

    // Modo de ejecución
    int mode = 0; // 0: debug | 1: eval

    // Alineation
    std::string ref_mode = "individual";
    int grad_sense = 1; // 1 STATIC | -1 CORRECCIÓN
    double grad_weight = 1.0; // TODO EL PESO A LA ALINEACIÖN


    std::string beta_policy = "geometric"; // geometric | fixed
    double beta = 0.5;
};

inline RuntimeConfig parseArgs(int argc, char* argv[]) {
    RuntimeConfig base;
    for (int i{2}; i < argc; ++i){
        std::string key = argv[i];
        if (key == "--max-iter" && i +1 < argc) {
            base.max_iter=std::stoi(argv[++i]); // Esta linea nos da el valor y aparte aumento el contador
        }
        else if (key == "--solution-limit" && i +1 < argc) {
            base.solution_limit=std::stoi(argv[++i]); // Esta linea nos da el valor y aparte aumento el contador
        }
       	else if (key == "--mode" && i +1 < argc) {
       	    base.mode = std::stoi(argv[++i]);
       	}
        else if (key == "--ref-mode" && i +1 < argc) {
            base.ref_mode = argv[++i];
    	}
    	else if (key == "--grad-sense" && i +1 < argc) {
    	    base.grad_sense = std::stoi(argv[++i]);
    	}
    	else if (key == "--grad-weight" && i +1 < argc) {
    	    base.grad_weight = std::stod(argv[++i]);
    	}
    	else if (key == "--beta-policy" && i +1 < argc) {
    	    base.beta_policy = argv[++i];
    	}
    	else if (key == "--beta" && i +1 < argc) {
            base.beta = std::stod(argv[++i]);
        } else {
            std::cerr << "[ERROR] formato de argumentos incorrectos " << key << '\n';
        }
    }
    return base;
}

#endif
