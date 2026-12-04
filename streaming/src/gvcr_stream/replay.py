"""Replay the time-ordered events into Kafka (docs/design.md, 6.5-e).

Reads a replay file written by the main project (`scripts/stream_data.py replay`), whose rows are
in (time, session, position) order, and sends one JSON event per row, keyed by session, so that
a session's events stay in order inside one partition. Idempotence is on: without it librdkafka's
retries can reorder messages.

Open-loop: with a rate, event i is due at start + i / rate and is stamped with that scheduled time
(`sent_us`), whatever the pipeline does; a sender that falls behind its schedule shows up in the
`late` figures, and such a run does not count. Without a rate it sends as fast as it can and
stamps the actual send time.

    python -m gvcr_stream.replay --file /data/stream/replay-before_cut.parquet --topic events
"""

from __future__ import annotations

import argparse
import json
import time

import pyarrow.parquet as pq
from confluent_kafka import KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

COLUMNS = ["session", "aid", "ts", "type"]


def create_topic(bootstrap: str, topic: str, partitions: int) -> None:
    """Create the topic, kept without a time limit; refuse one that exists already."""
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        raise ValueError(f"topic {topic} exists: every replay gets a fresh topic")
    new = NewTopic(
        topic, num_partitions=partitions, replication_factor=1, config={"retention.ms": "-1"}
    )
    for future in admin.create_topics([new]).values():
        future.result()


def event_value(session: int, aid: int, ts: int, typ: int, sent_us: int) -> bytes:
    return json.dumps(
        {"session": session, "aid": aid, "ts": ts, "type": typ, "sent_us": sent_us},
        separators=(",", ":"),
    ).encode()


def replay(
    path: str,
    bootstrap: str,
    topic: str,
    rate: float | None = None,
    limit: int | None = None,
    linger_ms: float = 5,
) -> dict:
    errors = []

    def delivered(err, _msg):
        if err is not None:
            errors.append(str(err))

    producer = Producer(
        {
            "bootstrap.servers": bootstrap,
            "enable.idempotence": True,
            "linger.ms": linger_ms,
        }
    )
    sent = 0
    max_late_us = 0
    late_over_1ms = 0
    start_us = time.time_ns() // 1000
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65_536, columns=COLUMNS):
        cols = [batch.column(c).to_pylist() for c in COLUMNS]
        for session, aid, ts, typ in zip(*cols, strict=True):
            if limit is not None and sent >= limit:
                break
            if rate:
                due_us = start_us + int(sent * 1e6 / rate)
                now_us = time.time_ns() // 1000
                if now_us < due_us:
                    time.sleep((due_us - now_us) / 1e6)
                else:
                    max_late_us = max(max_late_us, now_us - due_us)
                    late_over_1ms += now_us - due_us > 1_000
                stamp = due_us
            else:
                stamp = time.time_ns() // 1000
            value = event_value(session, aid, ts, typ, stamp)
            while True:
                try:
                    producer.produce(topic, value=value, key=b"%d" % session, on_delivery=delivered)
                    break
                except BufferError:  # the local queue is full: let deliveries drain
                    producer.poll(0.01)
            producer.poll(0)
            sent += 1
        if limit is not None and sent >= limit:
            break
    send_end_us = time.time_ns() // 1000
    if producer.flush(60):
        raise KafkaException("messages still undelivered after 60 s")
    if errors:
        raise KafkaException(f"{len(errors)} delivery errors, first: {errors[0]}")
    seconds = (send_end_us - start_us) / 1e6
    return {
        "file": path,
        "topic": topic,
        "events": sent,
        "offered_rate": rate,
        "seconds": seconds,
        "achieved_rate": sent / seconds if seconds else None,
        "max_late_ms": max_late_us / 1000,
        "late_over_1ms": late_over_1ms,
        "linger_ms": linger_ms,
        "start_us": start_us,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--bootstrap", default="kafka:19092")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--rate", type=float, help="events per second; none: as fast as possible")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--linger-ms", type=float, default=5)
    parser.add_argument(
        "--topic-exists", action="store_true", help="send to a topic made by an earlier --limit 0"
    )
    args = parser.parse_args(argv)
    if not args.topic_exists:
        create_topic(args.bootstrap, args.topic, args.partitions)
    if args.limit == 0:  # only the topic, so that a job can start on it before the events
        return
    out = replay(args.file, args.bootstrap, args.topic, args.rate, args.limit, args.linger_ms)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
