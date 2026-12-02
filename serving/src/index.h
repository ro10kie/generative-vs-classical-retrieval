// HNSW index over the normalised item vectors (hnswlib, inner-product space), as saved by
// gvcr.serving_export. Labels are item slots (aid + 1); results are returned as aids.
#pragma once

#include <hnswlib/hnswlib.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace serving {

class Index {
 public:
  Index(const std::string& path, int dim, int ef_search);

  // The k best items (aids, best first) for one normalised query vector of length dim.
  // Safe to call from several threads at once.
  std::vector<int64_t> search(const float* query, int k) const;

 private:
  std::unique_ptr<hnswlib::InnerProductSpace> space_;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_;
};

}  // namespace serving
