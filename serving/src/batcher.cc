#include "batcher.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <span>
#include <stdexcept>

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

namespace {

constexpr int kPerDoubling = 16;
constexpr int kBuckets = kPerDoubling * 40 + 1;

int bucket(double us) {
  if (us < 1) return 0;
  return std::min(static_cast<int>(std::log2(us) * kPerDoubling) + 1, kBuckets - 1);
}

}  // namespace

double ReadStats::percentile_us(double q) const {
  uint64_t n = 0;
  for (uint64_t c : us_histogram) n += c;
  if (n == 0) return 0;
  const auto rank = static_cast<uint64_t>(std::ceil(q * static_cast<double>(n)));
  uint64_t seen = 0;
  for (size_t k = 0; k < us_histogram.size(); ++k) {
    seen += us_histogram[k];
    if (seen >= rank) return std::pow(2.0, static_cast<double>(k) / kPerDoubling);
  }
  return std::pow(2.0, static_cast<double>(us_histogram.size() - 1) / kPerDoubling);
}

std::future<std::vector<int64_t>> Batcher::submit(std::vector<int64_t> clicks) {
  return enqueue(Request{std::move(clicks), {}, std::chrono::steady_clock::now(), {}, {}});
}

std::future<std::vector<int64_t>> Batcher::submit_session(int64_t session,
                                                          std::optional<Click> click) {
  return enqueue(Request{{}, {}, std::chrono::steady_clock::now(), session, click});
}

ReadStats Batcher::read_stats() const {
  std::lock_guard lock(stats_mutex_);
  ReadStats out = stats_;
  if (out.us_histogram.empty()) out.us_histogram.assign(kBuckets, 0);
  return out;
}

void Batcher::record_read(size_t keys, double us, bool failed) {
  std::lock_guard lock(stats_mutex_);
  if (stats_.us_histogram.empty()) stats_.us_histogram.assign(kBuckets, 0);
  if (failed) {
    ++stats_.failed;
    return;
  }
  ++stats_.batches;
  stats_.keys += keys;
  ++stats_.us_histogram[bucket(us)];
}

std::future<std::vector<int64_t>> Batcher::enqueue(Request request) {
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

void Batcher::read_sessions(Store& store, std::vector<Request>& batch) {
  std::vector<int64_t> sessions;
  for (const auto& r : batch) {
    if (r.session) sessions.push_back(*r.session);
  }
  if (sessions.empty()) return;
  std::vector<std::optional<std::string>> values;
  try {
    values = store.mget(sessions);
  } catch (...) {
    record_read(sessions.size(), 0, true);
    for (auto& r : batch) {
      if (r.session) r.result.set_exception(std::current_exception());
    }
    std::erase_if(batch, [](const Request& r) { return r.session.has_value(); });
    return;
  }
  record_read(sessions.size(), store.last_read_us(), false);
  size_t i = 0;
  std::vector<Request> kept;
  kept.reserve(batch.size());
  for (Request& r : batch) {
    if (r.session) {
      const auto& value = values[i++];
      try {
        std::optional<StoredWindow> stored;
        if (value) stored = decode_window(*value, model_.n_items());
        r.clicks = merge_click(stored, r.click);
      } catch (...) {  // a malformed stored window fails this request only
        r.result.set_exception(std::current_exception());
        continue;
      }
    }
    kept.push_back(std::move(r));
  }
  batch = std::move(kept);
}

void Batcher::work() {
  std::optional<Store> store;  // this worker's connection, opened on its first read
  for (;;) {
    std::vector<Request> batch = take_batch();
    if (batch.empty()) return;
    const bool by_session =
        std::any_of(batch.begin(), batch.end(), [](const Request& r) { return r.session; });
    if (by_session) {
      try {
        if (!has_store()) throw std::runtime_error("no store configured (--valkey)");
        if (!store) store.emplace(options_.store_host, options_.store_port,
                                  options_.store_timeout_ms);
        read_sessions(*store, batch);
      } catch (...) {  // no store, or it cannot be reached: fail the requests by session only
        if (has_store()) record_read(0, 0, true);
        for (auto& r : batch) {
          if (!r.session) continue;
          try {
            r.result.set_exception(std::current_exception());
          } catch (const std::future_error&) {
            // read_sessions already answered this request
          }
        }
        std::erase_if(batch, [](const Request& r) { return r.session.has_value(); });
      }
      if (batch.empty()) continue;
    }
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
