#ifndef SPECTRAL_BUILDER
#define SPECTRAL_BUILDER

#include "builder.h"
#include <Eigen/Dense>

enum class QC_type { Convex, Redundant, NonConvex };

struct Block {
    std::vector<int> J;
    // H = H+ - H-
    // H+
    Eigen::MatrixXd Mp;
    // H-
    Eigen::MatrixXd Mm;
    QC_type kind{};
    double norm_error{};
    int id{};
};

class SpectralData {
  public:
    std::vector<Block> blocks;
    Block objective;

    // Constructor
    SpectralData(const InstanceData &inst);

  private:
    // Homogeneized matrix builder
    Block homogeneized_builder(const QuadData &qd, std::vector<int> &pos);

    // homogeneized_builder helper
    void fill_helper(const QuadData &qd, std::vector<int> &pos);
};

#endif
