// Request batching (docs/design.md, 6.4-b). HTTP threads submit requests and wait on a future;
// batch workers take whatever is queued (up to max_batch requests, waiting at most max_wait_us
// after the first one for more), compute the session vectors as one batch and search the index
// for each. A request by session (6.5-h) gets its clicks from the online store first: one MGET
// per batch, over a connection that belongs to the batch worker.
#pragma once

#include "index.h"
#include "model.h"
#include "store.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace serving {

struct BatcherOptions {
  int max_batch = 32;
  int max_wait_us = 200;
  int workers = 1;
  int k = 20;
  std::string store_host;  // empty: no store, and requests by session are refused
  int store_port = 6379;
  int store_timeout_ms = 1000;
};

// Store reads per batch: how many and how long, in a histogram of 16 buckets per doubling from
// 1 us (bucket k >= 1 holds [2^((k-1)/16), 2^(k/16)) us), as streaming's latency histogram.
struct ReadStats {
  uint64_t batches = 0;
  uint64_t keys = 0;
  uint64_t failed = 0;
  std::vector<uint64_t> us_histogram;
  double percentile_us(double q) const;  // upper bucket edge; 0 without reads
};

class Batcher {
 public:
  Batcher(const Model& model, const Index& index, BatcherOptions options);
  ~Batcher();  // stops the workers; requests still queued are answered first

  // Clicks are aids, oldest first, already validated. The future holds the top-k aids.
  std::future<std::vector<int64_t>> submit(std::vector<int64_t> clicks);
  // A session's stored window, with the request's click merged in (merge_click). The future
  // fails with StoreUnavailable if the store cannot be read, and with std::runtime_error if it
  // holds a malformed window for this session.
  std::future<std::vector<int64_t>> submit_session(int64_t session, std::optional<Click> click);

  bool has_store() const { return !options_.store_host.empty(); }
  ReadStats read_stats() const;

 private:
  struct Request {
    std::vector<int64_t> clicks;
    std::promise<std::vector<int64_t>> result;
    std::chrono::steady_clock::time_point arrived;
    std::optional<int64_t> session;  // set: clicks come from the store
    std::optional<Click> click;
  };

  std::future<std::vector<int64_t>> enqueue(Request request);
  void work();
  std::vector<Request> take_batch();
  // Fills the clicks of the batch's requests by session; drops (and fails) those it cannot.
  void read_sessions(Store& store, std::vector<Request>& batch);
  void record_read(size_t keys, double us, bool failed);

  const Model& model_;
  const Index& index_;
  const BatcherOptions options_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Request> queue_;
  bool stopping_ = false;
  std::vector<std::thread> threads_;
  mutable std::mutex stats_mutex_;
  ReadStats stats_;
};

}  // namespace serving
