#pragma once

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

class RuntimeConfig {
  private:
    // TODO: Habra que actualizar al agregar enums para los diferentes estados,
    // .Evaluar cambiar la lógica del template a quiza una
    // sobrecarga de funciones. RECUERDA QUE SE DIFERENCIAN por tpo de parametro
    // y cantidad nada mas
    template <typename T> static T parse_value(std::string_view s);
    // helper to deduce type
    template <typename T> static void assign(T &field, std::string_view s);

  public:
    // Here locate the runtime parameters
    int max_iter{100};
    double seed_time{10};
    std::string instance;

    // TODO: Habra que actualizar al agregar parametros
    void arg_parser(int argc, char *argv[]);
};

template <typename T> T RuntimeConfig::parse_value(std::string_view s) {
    if constexpr (std::is_same_v<T, std::string>) {
        return std::string(s);
    } else {
        T out{};                          // value initialization
        auto [ptr, ec] = std::from_chars( // from_chars act as stod or stoi of C
            s.data(), s.data() + s.size(),
            out); // structured binding demands auto type deduction
        if (ec != std::errc{} ||
            ptr != s.data() + s.size()) { // error handling for from_chars
            throw std::invalid_argument("Invalid argument: '" + std::string(s) +
                                        "'");
        }
        return out;
    }
}

template <typename T> void RuntimeConfig::assign(T &field, std::string_view s) {
    field = parse_value<T>(s);
}
