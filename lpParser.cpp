#include <string>
#include <fstream>
#include <utility>

std::pair<double, bool> parseBestKnown(const std::string& filename) {
      std::ifstream file(filename);
      std::string line;
      while (std::getline(file, line)) {
          if (line.rfind("\\ BEST_PRIMAL_BOUND", 0) == 0) {
              auto pos = line.find('=');
              if (pos != std::string::npos)
                  return {std::stod(line.substr(pos + 1)), true};
          }
      }
      return {0.0, false};
  }
