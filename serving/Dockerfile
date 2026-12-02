# The C++ online path and the wrk2 load generator (docs/design.md, 6.4).
#   docker build -t gvcr-serving -f serving/Dockerfile serving            # from the repository root
#   add --build-arg NATIVE=ON to optimise for the building machine's CPU (on the load-test host)
# wrk2 bundles a LuaJIT without arm64 support, so the image is built for x86-64; on an arm64
# laptop use --platform linux/amd64 (emulated: fine to check the harness, not for timings).
FROM ubuntu:24.04 AS build
ARG NATIVE=OFF
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates libssl-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
RUN cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSERVING_NATIVE=${NATIVE} \
    && cmake --build /build
# wrk2 (Apache-2.0), pinned to its last commit.
RUN git clone https://github.com/giltene/wrk2.git /wrk2 \
    && cd /wrk2 && git checkout 44a94c17d8e6a0bac8559b53da76848e430cb7a7 && make -j"$(nproc)"

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libssl3 zlib1g curl util-linux \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/serve /build/parity_check /usr/local/bin/
COPY --from=build /wrk2/wrk /usr/local/bin/wrk2
COPY loadtest/requests.lua /usr/local/share/gvcr/requests.lua
COPY loadtest/run.sh /usr/local/bin/loadtest.sh
EXPOSE 8080
ENTRYPOINT []
