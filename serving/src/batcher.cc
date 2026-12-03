#include "batcher.h"

#include <exception>
#include <span>

namespace serving {

Batcher::Batcher(const Model& model, const Index& index, BatcherOptions options)
    : model_(model), index_(index), options_(options) {
  for (int i = 0; i < options_.workers; ++i) threads_.emplace_back([this] { work(); });
}

Batcher::~Batcher() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  cv_.notify_all();
  for (auto& t : threads_) t.join();
}

std::future<std::vector<int64_t>> Batcher::submit(std::vector<int64_t> clicks) {
  Request request{std::move(clicks), {}, std::chrono::steady_clock::now()};
  auto future = request.result.get_future();
  {
    std::lock_guard lock(mutex_);
    queue_.push_back(std::move(request));
  }
  cv_.notify_one();
  return future;
}

std::vector<Batcher::Request> Batcher::take_batch() {
  std::unique_lock lock(mutex_);
  for (;;) {
    cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
    if (queue_.empty()) return {};  // stopping, nothing left
    // Wait for more requests until the batch is full or the oldest request has waited long
    // enough.
    const auto deadline = queue_.front().arrived + std::chrono::microseconds(options_.max_wait_us);
    cv_.wait_until(lock, deadline, [this] {
      return stopping_ || static_cast<int>(queue_.size()) >= options_.max_batch;
    });
    // Several idle workers can wait on the same requests; the first one takes them. The others
    // find the queue empty and wait again: an empty batch tells work() to stop, so it may only
    // be returned when stopping.
    if (!queue_.empty()) break;
  }
  const size_t n = std::min(queue_.size(), static_cast<size_t>(options_.max_batch));
  std::vector<Request> batch;
  batch.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    batch.push_back(std::move(queue_.front()));
    queue_.pop_front();
  }
  if (!queue_.empty()) cv_.notify_one();  // let another worker start on the rest
  return batch;
}

void Batcher::work() {
  for (;;) {
    std::vector<Request> batch = take_batch();
    if (batch.empty()) return;
    try {
      std::vector<std::span<const int64_t>> sessions;
      sessions.reserve(batch.size());
      for (const auto& r : batch) sessions.emplace_back(r.clicks);
      const RowMatrix vectors = model_.session_vectors(sessions);
      for (size_t i = 0; i < batch.size(); ++i) {
        batch[i].result.set_value(index_.search(vectors.row(i).data(), options_.k));
      }
    } catch (...) {
      for (auto& r : batch) {
        try {
          r.result.set_exception(std::current_exception());
        } catch (const std::future_error&) {
          // this request already has its result
        }
      }
    }
  }
}

}  // namespace serving
