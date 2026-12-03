#include "builder.h"
#include "gurobi_c++.h"
#include "runtime_config.h"
#include "spectral_builder.h"
#include <iostream>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cerr << "Use `qcqp-soc --inst <inst-directory>`" << '\n';
        return 1;
    }
    // Runtime parser
    RuntimeConfig cfg;

    try {
        cfg.arg_parser(argc, argv);
        // Set the env
        GRBEnv env = GRBEnv(true);
        env.set("LogFile", "analysis.log");
        env.set(GRB_IntParam_OutputFlag, 0);
        env.set(GRB_IntParam_Threads, 0); // 0 = automático (todos los cores)
        env.start();

        // Create and load the model
        GRBModel model = GRBModel(env, cfg.instance);
        model.update();

        // Parse all instance information
        InstanceData instance(model);

        // for (const auto &qc : instance.quadCons) {
        //     std::cout << "QC " << qc.id << '\n';
        //     for (const auto &indexes : qc.J) {
        //         std::cout << indexes << ',';
        //     }
        //     std::cout << '\n';
        // }

        SpectralData HMatrixInfo = SpectralData(instance);

        for (auto &hm : HMatrixInfo.blocks) {
            std::cout << "Constraint Homogeneized " << hm.id << " is "
                      << hm.norm_error << '\n';
        }

    } catch (const GRBException &e) {
        std::cerr << "[Error Gurobi] Code: " << e.getErrorCode() << " - "
                  << e.getMessage() << '\n';
        return 1;
    } catch (const std::invalid_argument &e) {
        std::cerr << "[Error Arguments] " << e.what() << '\n';
        return 1;
    } catch (const std::exception &e) {
        std::cerr << "[Error C++] " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "[Error] Exception non handled" << '\n';
        return 1;
    }

    return 0;
}
