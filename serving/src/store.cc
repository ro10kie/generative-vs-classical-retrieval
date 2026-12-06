#include "store.h"

#include <hiredis.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <sys/time.h>

namespace serving {

namespace {

constexpr size_t kHeader = 12;  // int64 last time + int32 count
constexpr auto kRetryAfter = std::chrono::seconds(1);

// Little-endian reads through memcpy: no alignment or aliasing assumptions about the buffer.
// The service targets little-endian x86-64 and arm64.
template <typename T>
T read_le(const char* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

}  // namespace

StoredWindow decode_window(std::string_view value, int64_t n_items) {
  if (value.size() < kHeader || (value.size() - kHeader) % 4 != 0) {
    throw std::runtime_error("not a window value: " + std::to_string(value.size()) + " bytes");
  }
  StoredWindow w;
  w.last_ts = read_le<int64_t>(value.data());
  w.count = read_le<int32_t>(value.data() + 8);
  const size_t n = (value.size() - kHeader) / 4;
  if (w.count < 0 || n != static_cast<size_t>(std::min<int64_t>(w.count, kStreamWindow)) ||
      (w.count == 0) != (w.last_ts == -1)) {
    throw std::runtime_error("not a window value: count " + std::to_string(w.count) +
                             ", last time " + std::to_string(w.last_ts) + ", " +
                             std::to_string(n) + " aids");
  }
  w.aids.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const int64_t aid = read_le<int32_t>(value.data() + kHeader + 4 * i);
    if (aid < 0 || aid >= n_items - 1) {
      throw std::runtime_error("stored window has unknown aid " + std::to_string(aid));
    }
    w.aids.push_back(aid);
  }
  return w;
}

std::vector<int64_t> merge_click(const std::optional<StoredWindow>& stored,
                                 const std::optional<Click>& click) {
  std::vector<int64_t> clicks;
  if (stored) clicks = stored->aids;
  if (click && (!stored || stored->count < click->count)) clicks.push_back(click->aid);
  if (static_cast<int>(clicks.size()) > kStreamWindow) {
    clicks.erase(clicks.begin(), clicks.end() - kStreamWindow);
  }
  return clicks;
}

Store::Store(std::string host, int port, int timeout_ms)
    : host_(std::move(host)), port_(port), timeout_ms_(timeout_ms) {}

Store::~Store() { close(); }

void Store::close() {
  if (ctx_) redisFree(ctx_);
  ctx_ = nullptr;
}

void Store::connect() {
  close();
  if (std::chrono::steady_clock::now() < retry_after_) {
    throw StoreUnavailable("the store at " + host_ + ":" + std::to_string(port_) +
                           " was unreachable less than a second ago");
  }
  const timeval tv{timeout_ms_ / 1000, (timeout_ms_ % 1000) * 1000};
  ctx_ = redisConnectWithTimeout(host_.c_str(), port_, tv);
  std::string why;
  if (!ctx_) {
    why = "cannot allocate a context";
  } else if (ctx_->err) {
    why = ctx_->errstr;
  } else if (redisSetTimeout(ctx_, tv) != REDIS_OK) {  // for replies too, not only connecting
    why = "cannot set the reply timeout";
  }
  if (!why.empty()) {
    close();
    retry_after_ = std::chrono::steady_clock::now() + kRetryAfter;
    throw StoreUnavailable("cannot connect to the store at " + host_ + ":" +
                           std::to_string(port_) + ": " + why);
  }
}

std::vector<std::optional<std::string>> Store::mget(const std::vector<int64_t>& sessions) {
  if (sessions.empty()) return {};
  std::vector<std::string> keys;
  keys.reserve(sessions.size() + 1);
  keys.emplace_back("MGET");
  for (int64_t s : sessions) keys.push_back("s:" + std::to_string(s));
  std::vector<const char*> argv;
  std::vector<size_t> argvlen;
  for (const auto& k : keys) {
    argv.push_back(k.data());
    argvlen.push_back(k.size());
  }
  redisReply* reply = nullptr;
  for (int attempt = 0; attempt < 2 && !reply; ++attempt) {
    if (!ctx_) connect();
    const auto t0 = std::chrono::steady_clock::now();
    reply = static_cast<redisReply*>(
        redisCommandArgv(ctx_, static_cast<int>(argv.size()), argv.data(), argvlen.data()));
    last_read_us_ =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (reply) break;
    // MGET can be sent again: once more on a connection the store closed, not after a timeout.
    // hiredis 1.5.1 reports a reply timeout as REDIS_ERR_TIMEOUT only on Windows; elsewhere
    // recv() fails with EAGAIN and it sets REDIS_ERR_IO with strerror(errno) (net.c,
    // redisNetRead; its test.c checks that message).
    const int err = ctx_->err;
    const std::string why = ctx_->errstr;
    const bool timed_out =
        err == REDIS_ERR_TIMEOUT ||
        (err == REDIS_ERR_IO && (why == std::strerror(EAGAIN) || why == std::strerror(EWOULDBLOCK)));
    close();
    if (timed_out || attempt == 1 || (err != REDIS_ERR_EOF && err != REDIS_ERR_IO)) {
      throw StoreUnavailable("store read failed: " + why);
    }
  }
  std::vector<std::optional<std::string>> out;
  const bool ok = reply->type == REDIS_REPLY_ARRAY && reply->elements == sessions.size();
  if (ok) {
    out.reserve(sessions.size());
    for (size_t i = 0; i < reply->elements; ++i) {
      const redisReply* e = reply->element[i];
      if (e->type == REDIS_REPLY_STRING) {
        out.emplace_back(std::string(e->str, e->len));
      } else {
        out.emplace_back(std::nullopt);  // REDIS_REPLY_NIL: no such key
      }
    }
  }
  const std::string error =
      reply->type == REDIS_REPLY_ERROR ? std::string(reply->str, reply->len) : "";
  freeReplyObject(reply);
  if (!ok) throw std::runtime_error("unexpected MGET reply " + error);
  return out;
}

}  // namespace serving
