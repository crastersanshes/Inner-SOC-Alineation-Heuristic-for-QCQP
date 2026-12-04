#pragma once
#include "gurobi_c++.h"
#include <memory>
#include <vector>

template <typename T>
std::vector<T> vector_getter(const std::unique_ptr<T[]> &x_array, int length) {
    std::vector<T> vectorX(x_array.get(), x_array.get() + length);
    return vectorX;
}

std::vector<double> seed(GRBModel &base_model, double seed_time);
