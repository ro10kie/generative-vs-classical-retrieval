# Flink 2.3.0 with PyFlink and this project's streaming package (docs/design.md, 6.5-j).
#   docker build -t gvcr-flink -f streaming/docker/flink/Dockerfile streaming   # from the repo root
# The official image was rebuilt on 2026-11-20 with a JDK that fixes CVE-2026-114938; pull it
# fresh (docker build --pull). PyFlink has no Linux arm64 wheel, so on arm64 it builds from
# source here, which needs a JDK's headers (for pemja) and a C compiler; x86-64 uses wheels.
FROM flink:2.3.0
# The image's entrypoint drops to the flink user when it starts as root.
USER root

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv build-essential openjdk-17-jdk-headless \
    && rm -rf /var/lib/apt/lists/*

# The Kafka connector (Flink 2.2 and 2.3), checked against Maven Central's SHA-1.
ARG KAFKA_CONNECTOR=flink-sql-connector-kafka-5.1.0-2.3.jar
ARG KAFKA_CONNECTOR_SHA1=233845d42da533e613f4cb15f759858481cf3bfe
RUN wget -q -O /opt/flink/lib/${KAFKA_CONNECTOR} \
      https://repo1.maven.org/maven2/org/apache/flink/flink-sql-connector-kafka/5.1.0-2.3/${KAFKA_CONNECTOR} \
    && echo "${KAFKA_CONNECTOR_SHA1}  /opt/flink/lib/${KAFKA_CONNECTOR}" | sha1sum -c -

# The locked environment of streaming/ (PyFlink, the Kafka and Valkey clients, gvcr_stream).
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON=/usr/bin/python3 UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /opt/gvcr
COPY pyproject.toml uv.lock ./
RUN JAVA_HOME=/usr/lib/jvm/java-17-openjdk-$(dpkg --print-architecture) \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable \
    && chown -R flink:flink /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Checkpoints and savepoints go to volumes shared by the job and task managers; a new named
# volume takes these directories' owner.
RUN mkdir -p /checkpoints /savepoints && chown flink:flink /checkpoints /savepoints
