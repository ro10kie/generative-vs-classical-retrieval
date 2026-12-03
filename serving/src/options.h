// Minimal --name value command-line options.
#pragma once

#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace serving {

class Options {
 public:
  Options(int argc, char** argv) {
    for (int i = 1; i < argc; i += 2) {
      const std::string name = argv[i];
      if (name.rfind("--", 0) != 0 || i + 1 >= argc) throw std::invalid_argument("bad option " + name);
      values_[name.substr(2)] = argv[i + 1];
    }
  }
  std::string str(const std::string& name, const std::string& fallback) const {
    used_.insert(name);
    auto it = values_.find(name);
    return it == values_.end() ? fallback : it->second;
  }
  int integer(const std::string& name, int fallback) const {
    used_.insert(name);
    auto it = values_.find(name);
    return it == values_.end() ? fallback : std::stoi(it->second);
  }
  // An integer option that must be at least `min`.
  int integer(const std::string& name, int fallback, int min) const {
    const int value = integer(name, fallback);
    if (value < min) {
      throw std::invalid_argument("--" + name + " must be at least " + std::to_string(min));
    }
    return value;
  }
  std::string required(const std::string& name) const {
    used_.insert(name);
    auto it = values_.find(name);
    if (it == values_.end()) throw std::invalid_argument("--" + name + " is required");
    return it->second;
  }
  // Call after every option has been read: a misspelt option fails instead of being ignored
  // (a load test run with --batch-worker 6 would otherwise use the default).
  void reject_unknown() const {
    for (const auto& [name, value] : values_) {
      if (!used_.count(name)) throw std::invalid_argument("unknown option --" + name);
    }
  }

 private:
  std::map<std::string, std::string> values_;
  mutable std::set<std::string> used_;
};

}  // namespace serving
