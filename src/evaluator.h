#ifndef EVALUATOR_H
#define EVALUATOR_H

#include "builder.h"
#include <algorithm>
#include <vector>

inline double eval_q(const QuadData &qd, const std::vector<double> &x) {
    double v = qd.c;
    for (const auto &t : qd.lin) {
        v += x[t.i] * t.val;
    }
    for (const auto &t : qd.quad) {
        v += x[t.i] * x[t.j] * t.val;
    }
    return v;
}

struct Violation {
    double max_viol = 0.0;
    int argmax = -1;
};

inline Violation max_violation(const InstanceData &inst,
                               const std::vector<double> &x) {
    Violation out;
    for (auto &t : inst.quadCons) {
        double v = eval_q(t, x);
        if (v > out.max_viol) {
            out.max_viol = v;
            out.argmax = t.id;
        }
    }
    return out;
}

#endif
