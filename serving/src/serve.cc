// HTTP front end of the online retrieval path (docs/design.md, 6.4).
//
//   serve --model data/serving/<export> [--port 8080] [--threads 8] [--max-batch 32]
//         [--max-wait-us 200] [--batch-workers 1] [--ef <manifest ef_search>] [--tcp-nodelay 1]
//         [--gru-gemv-rows <model default>]
//
//   POST /recommend  {"clicks": [aid, ...]}  (oldest first)  ->  {"items": [aid x k]}
//   GET  /health     -> "ok"
#include "batcher.h"
#include "index.h"
#include "model.h"
#include "options.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>

using nlohmann::json;

int main(int argc, char** argv) {
  const serving::Options opt(argc, argv);
  const std::string dir = opt.required("model");
  std::ifstream mf(dir + "/manifest.json");
  const json manifest = json::parse(mf);

  const auto t0 = std::chrono::steady_clock::now();
  serving::Model model(dir);
  model.set_gemv_rows(opt.integer("gru-gemv-rows", model.gemv_rows()));
  const int ef = opt.integer("ef", manifest.at("ef_search").get<int>());
  const serving::Index index(dir + "/" + manifest.at("index").at("file").get<std::string>(),
                             model.dim(), ef);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  serving::BatcherOptions bo;
  bo.max_batch = opt.integer("max-batch", 32);
  bo.max_wait_us = opt.integer("max-wait-us", 200);
  bo.workers = opt.integer("batch-workers", 1);
  bo.k = manifest.at("k").get<int>();
  serving::Batcher batcher(model, index, bo);

  httplib::Server server;
  const int threads = opt.integer("threads", 8);
  server.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
  // cpp-httplib leaves Nagle's algorithm on and writes a response in more than one send(); the
  // later part then waits for the client's ACK of the first, which a delayed-ACK client holds
  // for up to 40 ms. TCP_NODELAY (Nagle off) by default here; --tcp-nodelay 0 restores the
  // library's behaviour.
  const bool nodelay = opt.integer("tcp-nodelay", 1) != 0;
  server.set_tcp_nodelay(nodelay);

  server.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content("ok", "text/plain");
  });
  server.Post("/recommend", [&](const httplib::Request& req, httplib::Response& res) {
    std::vector<int64_t> clicks;
    try {
      clicks = json::parse(req.body).at("clicks").get<std::vector<int64_t>>();
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(json{{"error", "expected {\"clicks\": [aid, ...]}"}}.dump(), "application/json");
      return;
    }
    for (const int64_t aid : clicks) {
      if (aid < 0 || aid + 1 >= model.n_items()) {
        res.status = 400;
        res.set_content(json{{"error", "unknown aid " + std::to_string(aid)}}.dump(), "application/json");
        return;
      }
    }
    try {
      const auto items = batcher.submit(std::move(clicks)).get();
      res.set_content(json{{"items", items}}.dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 500;
      res.set_content(json{{"error", e.what()}}.dump(), "application/json");
    }
  });

  const std::string host = opt.str("host", "0.0.0.0");
  const int port = opt.integer("port", 8080);
  std::printf("loaded %s in %.1f s (ef %d); http threads %d, max batch %d, max wait %d us, "
              "batch workers %d, tcp nodelay %d, gru gemv rows %d; listening on %s:%d\n",
              manifest.at("checkpoint").get<std::string>().c_str(), load_s, ef, threads,
              bo.max_batch, bo.max_wait_us, bo.workers, nodelay ? 1 : 0, model.gemv_rows(),
              host.c_str(), port);
  std::fflush(stdout);
  return server.listen(host, port) ? 0 : 1;
}
