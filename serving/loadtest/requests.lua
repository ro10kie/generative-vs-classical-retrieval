-- wrk2 script: POST request bodies read from a file, one JSON body per line (written by
-- gvcr.loadtest), to REQUEST_PATH (default /recommend). Each wrk2 thread starts at a different
-- offset and cycles through the file. Set REQUESTS to the file's path.
local bodies = {}
local next_body = 1
local path_ = os.getenv("REQUEST_PATH") or "/recommend"

function init(args)
  local path = os.getenv("REQUESTS") or "/data/requests.jsonl"
  for line in io.lines(path) do
    bodies[#bodies + 1] = line
  end
  next_body = (id or 0) * 7919 % #bodies + 1
end

function setup(thread)
  thread:set("id", (id_counter or 0))
  id_counter = (id_counter or 0) + 1
end

function request()
  local body = bodies[next_body]
  next_body = next_body % #bodies + 1
  return wrk.format("POST", path_, {["Content-Type"] = "application/json"}, body)
end
