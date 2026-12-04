#include "runtime_config.h"

void RuntimeConfig::arg_parser(int argc, char *argv[]) {
    for (int i{1}; i < argc; ++i) { // argv[0] is the program name
        std::string_view key = argv[i];
        if (++i >= argc) {
            throw std::invalid_argument("Missing value for '" +
                                        std::string(key) + "'");
        }
        std::string_view val = argv[i];
        if (key == "--inst") {
            assign(instance, val);
        } else if (key == "--max-iter") {
            assign(max_iter, val);
        } else if (key == "--seed-time") {
            assign(seed_time, val);
        } else {
            throw std::invalid_argument("Invalid parameter: '" +
                                        std::string(key) + "'");
        }
    }
    if (instance.empty()) {
        throw std::invalid_argument(
            "Use: qcqp-soc --inst <instance> [--param value ...]");
    }
}
