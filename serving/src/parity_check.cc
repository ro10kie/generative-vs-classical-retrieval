// Offline/online parity (docs/design.md, 6.4): the C++ session vectors and HNSW results against
// the offline model's, on the fixture written by gvcr.serving_export (parity.jsonl).
//
//   parity_check --model data/serving/<export> [--batch 64] [--gru-gemv-rows <model default>]
//
// Prints a JSON summary; exits 1 if a session vector has a value that is not finite or differs
// by more than 1e-4 in any coordinate, or fewer than 99% of the HNSW top-k items agree with the
// offline HNSW results.
#include "index.h"
#include "model.h"
#include "options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>

using nlohmann::json;

namespace {

int run(int argc, char** argv) {
  const serving::Options opt(argc, argv);
  const std::string dir = opt.required("model");
  const int batch_size = opt.integer("batch", 64, 1);
  std::ifstream mf(dir + "/manifest.json");
  const json manifest = json::parse(mf);
  serving::Model model(dir);
  model.set_gemv_rows(opt.integer("gru-gemv-rows", model.gemv_rows(), 1));
  opt.reject_unknown();
  const serving::Index index(dir + "/" + manifest.at("index").at("file").get<std::string>(),
                             model.dim(), manifest.at("ef_search").get<int>());
  const int k = manifest.at("k").get<int>();

  std::vector<json> rows;
  std::ifstream pf(dir + "/" + manifest.at("parity").at("file").get<std::string>());
  for (std::string line; std::getline(pf, line);) rows.push_back(json::parse(line));

  double max_diff = 0, overlap_ann = 0, overlap_exact = 0;
  bool finite = true;  // std::max would pass over a NaN difference
  int64_t identical_ann = 0;
  auto overlap = [k](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    const std::set<int64_t> s(b.begin(), b.end());
    return static_cast<double>(std::count_if(a.begin(), a.end(), [&](int64_t x) { return s.count(x) > 0; })) / k;
  };
  for (size_t start = 0; start < rows.size(); start += batch_size) {
    const size_t end = std::min(rows.size(), start + batch_size);
    std::vector<std::vector<int64_t>> clicks;
    for (size_t i = start; i < end; ++i) clicks.push_back(rows[i].at("clicks").get<std::vector<int64_t>>());
    std::vector<std::span<const int64_t>> sessions(clicks.begin(), clicks.end());
    const serving::RowMatrix vectors = model.session_vectors(sessions);
    for (size_t i = start; i < end; ++i) {
      const auto expected = rows[i].at("vector").get<std::vector<float>>();
      for (int d = 0; d < model.dim(); ++d) {
        finite = finite && std::isfinite(vectors(i - start, d));
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(vectors(i - start, d) - expected[d])));
      }
      const auto got = index.search(vectors.row(i - start).data(), k);
      const auto ann = rows[i].at("ann").get<std::vector<int64_t>>();
      identical_ann += got == ann;
      overlap_ann += overlap(got, ann);
      overlap_exact += overlap(got, rows[i].at("exact").get<std::vector<int64_t>>());
    }
  }
  const double n = static_cast<double>(rows.size());
  const json summary = {{"sessions", rows.size()},
                        {"gru_gemv_rows", model.gemv_rows()},
                        {"all_finite", finite},
                        {"max_abs_diff_session_vector", max_diff},
                        {"identical_ann_lists", identical_ann / n},
                        {"overlap_with_offline_ann", overlap_ann / n},
                        {"overlap_with_offline_exact", overlap_exact / n}};
  std::printf("%s\n", summary.dump(1).c_str());
  return (finite && max_diff <= 1e-4 && overlap_ann / n >= 0.99) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "parity_check: %s\n", e.what());
    return 2;
  }
}
