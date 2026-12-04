// Session windows in the online store (docs/design.md, 6.5-a and 6.5-h). One Valkey key per
// session, "s:<session>", holding the value the Flink job writes
// (streaming/src/gvcr_stream/window.py): little-endian int64 time of the last click at offset 0,
// int32 click count at offset 8, then up to kStreamWindow int32 aids from offset 12, oldest first.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct redisContext;

namespace serving {

// The window the streaming job keeps (gvcr_stream.window.WINDOW); the served model must use the
// same one, which serve checks at startup.
constexpr int kStreamWindow = 51;

struct StoredWindow {
  int64_t last_ts = -1;
  int32_t count = 0;
  std::vector<int64_t> aids;
};

// The click a request was sent for: its item, and its position in the session as the session's
// click count with it included (1 for the first click).
struct Click {
  int64_t aid = 0;
  int64_t count = 1;
};

// The store cannot be reached or did not answer in time (serve answers 503).
struct StoreUnavailable : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Parses a stored value. Throws std::runtime_error unless it holds min(count, kStreamWindow)
// aids, each a catalogue aid (0 .. n_items - 2), and a last time of -1 exactly when it has no
// clicks.
StoredWindow decode_window(std::string_view value, int64_t n_items);

// The clicks a request is served with (6.5-h). A stored window that already counts the request's
// click (stored count >= the click's count) is used as it is; if it counts more, it also holds
// clicks after this one, the latest state rather than the window at this click. Otherwise the
// click is appended. Only the last kStreamWindow clicks are kept. No stored window: the click
// alone; no click: the stored window.
std::vector<int64_t> merge_click(const std::optional<StoredWindow>& stored,
                                 const std::optional<Click>& click);

// One connection to the store, for one thread.
class Store {
 public:
  Store(std::string host, int port, int timeout_ms);
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  // The values of the sessions' keys, in one MGET; nullopt where the store has no key. A
  // connection the store closed (a restart, an idle timeout) is reopened and the MGET sent once
  // more. Throws StoreUnavailable when the store cannot be reached or times out; after a failed
  // connection it fails at once for a second rather than wait for every batch's timeout.
  // std::runtime_error for an error reply.
  std::vector<std::optional<std::string>> mget(const std::vector<int64_t>& sessions);

  double last_read_us() const { return last_read_us_; }  // the successful MGET's round trip

 private:
  void connect();
  void close();

  std::string host_;
  int port_;
  int timeout_ms_;
  redisContext* ctx_ = nullptr;
  std::chrono::steady_clock::time_point retry_after_{};
  double last_read_us_ = 0;
};

}  // namespace serving
