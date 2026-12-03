#ifndef SPECTRAL_BUILDER
#define SPECTRAL_BUILDER

#include "builder.h"
#include "tolerances.h"
#include <Eigen/Dense>
#include <cmath>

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
    SpectralData(const InstanceData &inst) {
        const int &numvars = inst.numvars;

        std::vector<int> pos(numvars, -1);
        // QConstraints Homogeneized info
        for (const auto &qc : inst.quadCons) {
            fill_helper(qc, pos);
            blocks.push_back(homogeneized_builder(qc, pos));
            blocks.back().id = qc.id;
            blocks.back().J = qc.J;
        }

        // Obj Homogeneized info
        fill_helper(inst.objective, pos);
        objective = homogeneized_builder(inst.objective, pos);
        objective.J = inst.objective.J;
        objective.id = -1;
    }

  private:
    // Homogeneized matrix builder
    Block homogeneized_builder(const QuadData &qd, std::vector<int> &pos) {
        Block blc;
        int k = qd.J.size();
        // Local H: (|J| + 1) x (|J| + 1)
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(k + 1, k + 1);
        //  (0.0) entry | constant
        H(0, 0) = qd.c;

        // (0,x), (x,0) | linear
        for (auto &t : qd.lin) {
            int p = pos[t.i];
            H(p, 0) += t.val / 2.0;
            H(0, p) += t.val / 2.0;
        }
        for (auto &t : qd.quad) {
            int p1 = pos[t.i];
            int p2 = pos[t.j];
            if (p1 == p2) {
                H(p1, p2) += t.val;
                continue;
            }

            H(p1, p2) += t.val * 0.5;
            H(p2, p1) += t.val * 0.5;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
        const auto &lam = es.eigenvalues();
        const auto &V = es.eigenvectors();

        // Relative tolerance
        double tau = EIGEN_TOLERANCE * lam.cwiseAbs().maxCoeff();

        int p{};
        int r{};
        for (const auto &i : lam) {
            p += (i > 0) ? 1 : 0;
            r += (i < -tau ? 1 : 0);
        }

        // H+^1/2
        blc.Mp.resize(p, k + 1);
        // H.^1/2
        blc.Mm.resize(r, k + 1);

        int p_counter{};
        int r_counter{};
        for (int i{}; i < lam.size(); ++i) {
            double lambda = lam(i);
            if (lambda > 0) {
                blc.Mp.row(p_counter++) =
                    std::sqrt(lambda) * V.col(i).transpose();
            } else if (lambda < -tau) {
                blc.Mm.row(r_counter++) =
                    std::sqrt(-lambda) * V.col(i).transpose();
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> esQ(
            H.bottomRightCorner(k, k), Eigen::EigenvaluesOnly);
        if (esQ.eigenvalues().minCoeff() >= -tau) {
            blc.kind = QC_type::Convex;
        } else if (blc.Mp.rows() == 0) {
            blc.kind = QC_type::Redundant;
        } else {
            blc.kind = QC_type::NonConvex;
        }

        double norm_diff =
            (blc.Mp.transpose() * blc.Mp - blc.Mm.transpose() * blc.Mm - H)
                .norm();
        blc.norm_error = norm_diff;

        return blc;
    }

    void fill_helper(const QuadData &qd, std::vector<int> &pos) {
        std::fill(pos.begin(), pos.end(), -1);
        for (int t{}; t < static_cast<int>(qd.J.size()); ++t) {
            pos[qd.J[t]] = t + 1;
        }
    }
};

#endif
