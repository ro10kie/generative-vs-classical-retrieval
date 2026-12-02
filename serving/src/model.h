// The two-tower session tower, as exported by gvcr.serving_export: item embeddings, a one-layer
// GRU and a linear projection, all float32. Computes the normalised session vector after a
// session's clicks, the same vector the offline model queries with (docs/design.md, 6.1 and 6.4).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace serving {

using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class Model {
 public:
  // Reads manifest.json and the .f32 arrays from an export directory.
  explicit Model(const std::string& dir);

  int dim() const { return dim_; }
  int hidden() const { return hidden_; }
  int window() const { return window_; }
  int64_t n_items() const { return n_items_; }  // index slots: aid + 1, slot 0 is padding

  // Session vectors [batch, dim], one row per session, after all its clicks (aids, oldest
  // first; only the last `window` are used). A session without clicks gets the empty-session
  // vector (projection of a zero state), as offline. Throws std::out_of_range for an aid
  // outside 0 .. n_items - 2.
  RowMatrix session_vectors(const std::vector<std::span<const int64_t>>& sessions) const;

 private:
  int dim_ = 0, hidden_ = 0, window_ = 0;
  int64_t n_items_ = 0;
  RowMatrix embedding_;   // [n_items, dim]; row aid + 1 is the item's GRU input
  RowMatrix w_ih_t_;      // [dim, 3 * hidden]: W_ih transposed, gates (reset, update, new)
  RowMatrix w_hh_t_;      // [hidden, 3 * hidden]
  Eigen::RowVectorXf b_ih_, b_hh_;  // [3 * hidden]
  RowMatrix w_out_t_;     // [hidden, dim]
  Eigen::RowVectorXf b_out_;        // [dim]
};

}  // namespace serving
