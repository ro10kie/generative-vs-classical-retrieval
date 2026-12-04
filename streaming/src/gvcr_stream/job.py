"""The Flink job that keeps each session's click window in the online store (docs/design.md,
6.5-c and 6.5-d).

    Kafka (JSON events keyed by session) -> keep the clicks -> key by session -> WindowWriter

The window lives in Flink keyed state, checkpointed together with the Kafka offsets (Flink's
default exactly-once mode). Every click writes the whole window to Valkey, and the write is
acknowledged before the next click is processed: the writes lie outside the checkpoints, so after
a restore the clicks since the last checkpoint are processed again and write the same windows
again (at-least-once, and each write replaces a whole window).

The writer also measures event-to-feature latency (6.5-f): from the event's send time, stamped by
the producer, to the acknowledgement of its write. Each writer keeps a histogram and writes it
to the store as `stats:<run>:<writer>` one second after a click finds no write pending (a
processing-time timer, so the last clicks of a run are written out too) and when it closes.
`<writer>` is a random id per writer instance: PyFlink's thread mode does not give a Python
function its subtask index (Flink 2.3.0; `get_index_of_this_subtask` fails there). A writer that
is restarted starts a new histogram under a new id.

    flink run -py <this file> -- --topic events --run smoke-1 [--bounded] [--conf key=value ...]
"""

from __future__ import annotations

import argparse
import json
import time
import uuid

import valkey
from pyflink.common import Configuration, Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import (
    CheckpointingMode,
    KeyedProcessFunction,
    RuntimeContext,
    StreamExecutionEnvironment,
)
from pyflink.datastream.connectors.kafka import KafkaOffsetsInitializer, KafkaSource
from pyflink.datastream.state import ValueStateDescriptor

from gvcr_stream.latency import Histogram
from gvcr_stream.window import CLICK, add_click, decode, encode, store_key

# session, aid, ts (ms), send time (us), warm-up (1: written but left out of the latency figures)
CLICK_TYPE = Types.TUPLE([Types.LONG(), Types.INT(), Types.LONG(), Types.LONG(), Types.INT()])
STATS_AFTER_MS = 1_000


def parse_click(value: str):
    """One event as the producer writes it; only clicks go on."""
    e = json.loads(value)
    if e["type"] == CLICK:
        yield e["session"], e["aid"], e["ts"], e["sent_us"], e.get("w", 0)


def stats_key(run: str, writer: str) -> str:
    return f"stats:{run}:{writer}"


class WindowWriter(KeyedProcessFunction):
    def __init__(self, host: str, port: int, run: str):
        self.host, self.port, self.run = host, port, run

    def open(self, runtime_context: RuntimeContext):
        # The encoded window (bytes), pickled: PyFlink 2.3.0's thread mode cannot read an empty
        # byte-array state (its ArrayDataConverter turns None into tuple(None)).
        self.window = runtime_context.get_state(
            ValueStateDescriptor("window", Types.PICKLED_BYTE_ARRAY())
        )
        self.store = valkey.Valkey(host=self.host, port=self.port)
        self.writer = uuid.uuid4().hex[:12]
        self.latency = Histogram()
        self.clicks = 0
        self.first_write_us = self.last_write_us = None
        self.stats_due = False

    def process_element(self, click, ctx: KeyedProcessFunction.Context):
        session, aid, ts, sent_us, warm_up = click
        stored = self.window.value()
        window = add_click(decode(bytes(stored)) if stored is not None else None, aid, ts)
        value = encode(window)
        self.window.update(value)
        self.store.set(store_key(session), value)  # returns once Valkey has acknowledged it
        now_us = time.time_ns() // 1000
        if not warm_up:
            self.latency.add(now_us - sent_us)
        self.clicks += 1
        if self.first_write_us is None:
            self.first_write_us = now_us
        self.last_write_us = now_us
        if not self.stats_due:
            timers = ctx.timer_service()
            timers.register_processing_time_timer(timers.current_processing_time() + STATS_AFTER_MS)
            self.stats_due = True
        return ()  # no output; thread mode iterates over the result, so not None

    def on_timer(self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext):
        # After a restore, a timer saved in the checkpoint fires in a new instance that may not
        # have written anything yet.
        if self.clicks:
            self.write_stats()
        self.stats_due = False
        return ()

    def close(self):
        if self.clicks:
            self.write_stats()

    def write_stats(self) -> None:
        self.store.hset(
            stats_key(self.run, self.writer),
            mapping={
                "clicks": self.clicks,
                "first_write_us": self.first_write_us,
                "last_write_us": self.last_write_us,
                "negative": self.latency.negative,
                "hist": json.dumps(self.latency.counts),
            },
        )
        self.stats_due = False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--run", required=True, help="label of the run's latency statistics")
    parser.add_argument("--bootstrap", default="kafka:19092")
    parser.add_argument("--valkey-host", default="valkey")
    parser.add_argument("--valkey-port", type=int, default=6379)
    parser.add_argument("--parallelism", type=int)
    parser.add_argument("--checkpoint-ms", type=int, default=60_000)
    parser.add_argument("--bounded", action="store_true", help="stop at the topic's current end")
    parser.add_argument("--conf", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    config = Configuration()
    for item in args.conf:
        key, value = item.split("=", 1)
        config.set_string(key, value)
    env = StreamExecutionEnvironment.get_execution_environment(config)
    if args.parallelism:
        env.set_parallelism(args.parallelism)
    env.enable_checkpointing(args.checkpoint_ms, CheckpointingMode.EXACTLY_ONCE)

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(args.bootstrap)
        .set_topics(args.topic)
        .set_group_id(f"gvcr-{args.run}")
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(SimpleStringSchema())
    )
    if args.bounded:
        source = source.set_bounded(KafkaOffsetsInitializer.latest())
    # The source's uid names its topic: restoring a savepoint onto a fresh topic then leaves the
    # old topic's offsets behind (with non-restored state allowed), and keeps the windows.
    (
        env.from_source(source.build(), WatermarkStrategy.no_watermarks(), "events")
        .uid(f"source-{args.topic}")
        .flat_map(parse_click, output_type=CLICK_TYPE)
        .uid("clicks")
        .key_by(lambda c: c[0], key_type=Types.LONG())
        .process(WindowWriter(args.valkey_host, args.valkey_port, args.run))
        .uid("windows")
    )
    env.execute(f"gvcr session windows {args.run}")


if __name__ == "__main__":
    main()
