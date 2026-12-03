#include "model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace serving {
namespace {

RowMatrix read_f32(const std::string& dir, const nlohmann::json& entry, int64_t rows, int64_t cols) {
  const auto shape = entry.at("shape").get<std::vector<int64_t>>();
  const int64_t file_rows = shape.at(0), file_cols = shape.size() > 1 ? shape[1] : 1;
  if (file_rows * file_cols != rows * cols) {
    throw std::runtime_error("unexpected shape for " + entry.at("file").get<std::string>());
  }
  RowMatrix m(rows, cols);
  const std::string path = dir + "/" + entry.at("file").get<std::string>();
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(m.data()), static_cast<std::streamsize>(m.size() * sizeof(float)))) {
    throw std::runtime_error("cannot read " + path);
  }
  return m;  // the files are little-endian float32, as the hosts we build for
}

// Logistic function, element-wise.
template <typename T>
auto sigmoid(const T& x) {
  return (1.0f + (-x.array()).exp()).inverse();
}

}  // namespace

Model::Model(const std::string& dir) {
  std::ifstream mf(dir + "/manifest.json");
  if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
  const auto manifest = nlohmann::json::parse(mf);
  dim_ = manifest.at("dim");
  hidden_ = manifest.at("hidden");
  window_ = manifest.at("window");
  n_items_ = manifest.at("n_items");
  const auto& a = manifest.at("arrays");
  const int g = 3 * hidden_;
  embedding_ = read_f32(dir, a.at("item_embedding"), n_items_, dim_);
  // Stored as PyTorch keeps them ([out, in]); transposed once here so that a batch of row
  // vectors multiplies on the left: gates = x * W^T.
  w_ih_t_ = read_f32(dir, a.at("gru_w_ih"), g, dim_).transpose();
  w_hh_t_ = read_f32(dir, a.at("gru_w_hh"), g, hidden_).transpose();
  b_ih_ = read_f32(dir, a.at("gru_b_ih"), 1, g);
  b_hh_ = read_f32(dir, a.at("gru_b_hh"), 1, g);
  w_out_t_ = read_f32(dir, a.at("out_w"), dim_, hidden_).transpose();
  b_out_ = read_f32(dir, a.at("out_b"), 1, dim_);
}

RowMatrix Model::session_vectors(const std::vector<std::span<const int64_t>>& sessions) const {
  const int64_t batch = static_cast<int64_t>(sessions.size());
  const int h = hidden_;
  // Process the sessions longest first, so the sessions still running at step t are always the
  // first `active` rows and each step is one matrix product over a contiguous block.
  std::vector<int64_t> order(batch);
  std::iota(order.begin(), order.end(), 0);
  auto clipped = [&](int64_t i) {
    return sessions[i].subspan(sessions[i].size() - std::min<size_t>(sessions[i].size(), window_));
  };
  std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
    return clipped(x).size() > clipped(y).size();
  });

  const int64_t steps = batch ? static_cast<int64_t>(clipped(order[0]).size()) : 0;
  // Sessions still running at each step, and where each step's rows start in the time-major
  // input block below.
  std::vector<int64_t> active_at(steps), offset(steps + 1, 0);
  {
    int64_t active = batch;
    for (int64_t t = 0; t < steps; ++t) {
      while (active > 0 && static_cast<int64_t>(clipped(order[active - 1]).size()) <= t) --active;
      active_at[t] = active;
      offset[t + 1] = offset[t] + active;
    }
  }

  // The input half of the gates depends on the clicks only, not on the state, so it is computed
  // for every click of the batch in one product before the recurrence (as cuDNN does). A product
  // per step would pack W_ih again at every step. Rows are time-major: step t's rows are
  // offset[t] .. offset[t + 1], one per running session in sorted order.
  RowMatrix x(offset[steps], dim_);
  for (int64_t t = 0; t < steps; ++t) {
    for (int64_t r = 0; r < active_at[t]; ++r) {
      const int64_t aid = clipped(order[r])[t];
      if (aid < 0 || aid + 1 >= n_items_) throw std::out_of_range("aid out of range");
      x.row(offset[t] + r) = embedding_.row(aid + 1);
    }
  }
  RowMatrix gi_all(offset[steps], 3 * h);
  gi_all.noalias() = x * w_ih_t_;
  gi_all.rowwise() += b_ih_;

  RowMatrix state = RowMatrix::Zero(batch, h);  // GRU state per (sorted) row, zero before any click
  RowMatrix gh_all(batch, 3 * h);
  for (int64_t t = 0; t < steps; ++t) {
    const int64_t active = active_at[t];
    auto gi = gi_all.middleRows(offset[t], active);
    auto hs = state.topRows(active);
    auto gh = gh_all.topRows(active);
    // The state half has to wait for the previous step. A matrix product packs W_hh first, which
    // pays off only over enough rows; below gemv_rows_ each row is a vector-matrix product, which
    // reads W_hh as it is. (Eigen already does this for a single row.)
    if (active >= gemv_rows_) {
      gh.noalias() = hs * w_hh_t_;
    } else {
      for (int64_t r = 0; r < active; ++r) gh.row(r).noalias() = hs.row(r) * w_hh_t_;
    }
    gh.rowwise() += b_hh_;
    // PyTorch GRU, gate order (reset r, update z, new n):
    //   r = sigmoid(x W_ir^T + b_ir + h W_hr^T + b_hr)
    //   z = sigmoid(x W_iz^T + b_iz + h W_hz^T + b_hz)
    //   n = tanh(x W_in^T + b_in + r * (h W_hn^T + b_hn))
    //   h = (1 - z) * n + z * h
    const RowMatrix r = sigmoid(gi.leftCols(h) + gh.leftCols(h));
    const RowMatrix z = sigmoid(gi.middleCols(h, h) + gh.middleCols(h, h));
    const RowMatrix n = (gi.rightCols(h).array() + r.array() * gh.rightCols(h).array()).tanh();
    hs = ((1.0f - z.array()) * n.array() + z.array() * hs.array()).matrix();
  }

  // Projection and normalisation, then back to the caller's order.
  RowMatrix projected = (state * w_out_t_).rowwise() + b_out_;
  projected.rowwise().normalize();
  RowMatrix out(batch, dim_);
  for (int64_t r = 0; r < batch; ++r) out.row(order[r]) = projected.row(r);
  return out;
}

}  // namespace serving
