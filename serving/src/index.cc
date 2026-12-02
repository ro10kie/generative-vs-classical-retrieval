#include "index.h"

#include <algorithm>

namespace serving {

Index::Index(const std::string& path, int dim, int ef_search)
    : space_(std::make_unique<hnswlib::InnerProductSpace>(dim)),
      hnsw_(std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), path)) {
  // ef is a property of the whole index in hnswlib; it is set once here, before any search,
  // because changing it while other threads search is not safe.
  hnsw_->setEf(ef_search);
}

std::vector<int64_t> Index::search(const float* query, int k) const {
  // searchKnn returns a max-heap on distance (1 - inner product): worst result on top.
  auto heap = hnsw_->searchKnn(query, k);
  std::vector<int64_t> aids(heap.size());
  for (size_t i = heap.size(); i-- > 0;) {
    aids[i] = static_cast<int64_t>(heap.top().second) - 1;  // slot -> aid
    heap.pop();
  }
  return aids;
}

}  // namespace serving
