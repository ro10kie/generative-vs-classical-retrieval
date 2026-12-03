// HTTP front end of the online retrieval path (docs/design.md, 6.4).
//
//   serve --model data/serving/<export> [--host 0.0.0.0] [--port 8080] [--threads 8]
//         [--max-batch 32] [--max-wait-us 200] [--batch-workers 1] [--ef <manifest ef_search>]
//         [--tcp-nodelay 1] [--gru-gemv-rows <model default>] [--keep-alive-max 1000000]
//
//   POST /recommend  {"clicks": [aid, ...]}  (oldest first)  ->  {"items": [aid x k]}
//                    400 unless every aid is a JSON integer in the catalogue; 413 over 64 KiB
//   GET  /health     -> "ok"
#include "batcher.h"
#include "index.h"
#include "model.h"
#include "options.h"

// cpp-httplib asks the kernel for a queue of 5 connections waiting to be accepted. A client that
// opens many connections at once (wrk2 opens all of its connections at the start of a run)
// overflows it: the kernel drops the handshakes that do not fit (TcpExtListenOverflows) and the
// client retries them about a second later, which shows up as one-second latencies. The kernel
// caps this at net.core.somaxconn.
#define CPPHTTPLIB_LISTEN_BACKLOG 1024
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;

namespace {

// A request carries a session's recent clicks; 64 KiB is thousands of aids.
constexpr size_t kMaxBodyBytes = 64 * 1024;

// The clicks of a request body. Returns an error message for a 400, or "" if the body is valid.
std::string parse_clicks(const std::string& body, int64_t n_items, std::vector<int64_t>& clicks) {
  json doc;
  try {
    doc = json::parse(body);
  } catch (const json::exception&) {
    return "the body is not JSON";
  }
  if (!doc.is_object() || !doc.contains("clicks") || !doc.at("clicks").is_array()) {
    return "expected {\"clicks\": [aid, ...]}";
  }
  const json& list = doc.at("clicks");
  clicks.reserve(list.size());
  for (const json& value : list) {
    // JSON integers only: reading 1.9 as an integer would silently answer for aid 1.
    if (!value.is_number_integer()) return "aids must be integers";
    const int64_t aid = value.get<int64_t>();  // an unsigned value above INT64_MAX turns negative
    // Item slots are aid + 1 < n_items, tested as aid < n_items - 1 so that no aid overflows.
    if (aid < 0 || aid >= n_items - 1) return "unknown aid " + std::to_string(aid);
    clicks.push_back(aid);
  }
  return "";
}

int run(int argc, char** argv) {
  const serving::Options opt(argc, argv);
  const std::string dir = opt.required("model");
  const std::string host = opt.str("host", "0.0.0.0");
  const int port = opt.integer("port", 8080, 1);
  const int threads = opt.integer("threads", 8, 1);
  serving::BatcherOptions bo;
  bo.max_batch = opt.integer("max-batch", 32, 1);
  bo.max_wait_us = opt.integer("max-wait-us", 200, 0);
  bo.workers = opt.integer("batch-workers", 1, 1);
  const bool nodelay = opt.integer("tcp-nodelay", 1) != 0;
  const int keep_alive_max = opt.integer("keep-alive-max", 1000000, 1);

  std::ifstream mf(dir + "/manifest.json");
  if (!mf) throw std::runtime_error("cannot open " + dir + "/manifest.json");
  const json manifest = json::parse(mf);
  const int ef = opt.integer("ef", manifest.at("ef_search").get<int>(), 1);
  bo.k = manifest.at("k").get<int>();

  const auto t0 = std::chrono::steady_clock::now();
  serving::Model model(dir);
  model.set_gemv_rows(opt.integer("gru-gemv-rows", model.gemv_rows(), 1));
  opt.reject_unknown();
  const serving::Index index(dir + "/" + manifest.at("index").at("file").get<std::string>(),
                             model.dim(), ef);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  serving::Batcher batcher(model, index, bo);

  httplib::Server server;
  server.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
  // cpp-httplib leaves Nagle's algorithm on and writes a response in more than one send(); the
  // later part then waits for the client's ACK of the first, which a delayed-ACK client holds
  // for up to 40 ms. TCP_NODELAY (Nagle off) by default here; --tcp-nodelay 0 restores the
  // library's behaviour.
  server.set_tcp_nodelay(nodelay);
  // The library closes a keep-alive connection after 100 requests, so a client sending thousands
  // of requests per second reconnects tens of times per second, and connections opened together
  // reach the limit together. Here a connection stays open for --keep-alive-max requests.
  server.set_keep_alive_max_count(static_cast<size_t>(keep_alive_max));
  // The library's default listening-socket option is SO_REUSEPORT, which lets a second server
  // listen on the same port and take a share of the connections (a stale server during a load
  // test). SO_REUSEADDR allows a restart while old connections wait in TIME_WAIT, and a second
  // listener fails to bind.
  server.set_socket_options([](socket_t sock) {
    int one = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  });
  server.set_payload_max_length(kMaxBodyBytes);

  server.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("ok", "text/plain");
  });
  server.Post("/recommend", [&](const httplib::Request& req, httplib::Response& res) {
    std::vector<int64_t> clicks;
    if (const std::string error = parse_clicks(req.body, model.n_items(), clicks); !error.empty()) {
      res.status = 400;
      res.set_content(json{{"error", error}}.dump(), "application/json");
      return;
    }
    try {
      const auto items = batcher.submit(std::move(clicks)).get();
      res.set_content(json{{"items", items}}.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
  });

  std::printf("loaded %s in %.1f s (ef %d); http threads %d, max batch %d, max wait %d us, "
              "batch workers %d, tcp nodelay %d, gru gemv rows %d, keep-alive max %d, "
              "listen backlog %d; listening on %s:%d\n",
              manifest.at("checkpoint").get<std::string>().c_str(), load_s, ef, threads,
              bo.max_batch, bo.max_wait_us, bo.workers, nodelay ? 1 : 0, model.gemv_rows(),
              keep_alive_max, CPPHTTPLIB_LISTEN_BACKLOG, host.c_str(), port);
  std::fflush(stdout);
  if (!server.listen(host, port)) {
    std::fprintf(stderr, "cannot listen on %s:%d\n", host.c_str(), port);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {  // bad options, a missing or broken export
    std::fprintf(stderr, "serve: %s\n", e.what());
    return 2;
  }
}
