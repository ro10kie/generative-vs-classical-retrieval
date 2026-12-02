// Request batching (docs/design.md, 6.4-b). HTTP threads submit requests and wait on a future;
// batch workers take whatever is queued (up to max_batch requests, waiting at most max_wait_us
// after the first one for more), compute the session vectors as one batch and search the index
// for each.
#pragma once

#include "index.h"
#include "model.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace serving {

struct BatcherOptions {
  int max_batch = 32;
  int max_wait_us = 200;
  int workers = 1;
  int k = 20;
};

class Batcher {
 public:
  Batcher(const Model& model, const Index& index, BatcherOptions options);
  ~Batcher();  // stops the workers; requests still queued are answered first

  // Clicks are aids, oldest first, already validated. The future holds the top-k aids.
  std::future<std::vector<int64_t>> submit(std::vector<int64_t> clicks);

 private:
  struct Request {
    std::vector<int64_t> clicks;
    std::promise<std::vector<int64_t>> result;
    std::chrono::steady_clock::time_point arrived;
  };

  void work();
  std::vector<Request> take_batch();

  const Model& model_;
  const Index& index_;
  const BatcherOptions options_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Request> queue_;
  bool stopping_ = false;
  std::vector<std::thread> threads_;
};

}  // namespace serving
