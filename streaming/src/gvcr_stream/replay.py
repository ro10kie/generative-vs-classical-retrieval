"""Replay the time-ordered events into Kafka, and tell how far a job has read them
(docs/design.md, 6.5-e).

Reads a replay file written by the main project (`scripts/stream_data.py replay`), whose rows are
in (time, session, position) order, and sends one JSON event per row, keyed by session, so that
a session's events stay in order inside one partition. Idempotence is on: without it librdkafka's
retries can reorder messages.

Open-loop: with a rate, event i is due at start + i / rate and is stamped with that scheduled time
(`sent_us`), whatever the pipeline does. How late the sender itself was against its schedule is
reported (`late_us` percentiles); a run whose sender fell behind does not count. Without a rate it
sends as fast as it can and stamps the actual send time.

    python -m gvcr_stream.replay send --file /data/stream/replay-before_cut.parquet --topic a
    python -m gvcr_stream.replay lag --topic a --group gvcr-<run>   # events not yet committed
"""

from __future__ import annotations

import argparse
import json
import time

import pyarrow.parquet as pq
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from gvcr_stream.latency import Histogram

COLUMNS = ["session", "aid", "ts", "type"]
COORDINATOR_ERRORS = {
    KafkaError.NOT_COORDINATOR,
    KafkaError.COORDINATOR_NOT_AVAILABLE,
    KafkaError.COORDINATOR_LOAD_IN_PROGRESS,
}
BATCH = 8_192  # rows converted at a time: small, so that a conversion barely delays the schedule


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


def event_value(
    session: int, aid: int, ts: int, typ: int, sent_us: int, warm_up: bool = False
) -> bytes:
    e = {"session": session, "aid": aid, "ts": ts, "type": typ, "sent_us": sent_us}
    if warm_up:
        e["w"] = 1  # the job writes it but leaves it out of the latency figures
    return json.dumps(e, separators=(",", ":")).encode()


def rows(path: str):
    """The replay file's rows as (session, aid, ts, type), a small batch at a time."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=COLUMNS):
        yield from zip(*(batch.column(c).to_numpy().tolist() for c in COLUMNS), strict=True)


def send(
    path: str,
    bootstrap: str,
    topic: str,
    rate: float | None = None,
    limit: int | None = None,
    linger_ms: float = 5,
    warmup_s: float = 0,
) -> dict:
    """Send the file's events (the first `limit`). With a rate, the events due in the first
    `warmup_s` seconds are marked as warm-up."""
    errors = []

    def delivered(err, _msg):
        if err is not None:
            errors.append(str(err))

    producer = Producer(
        {"bootstrap.servers": bootstrap, "enable.idempotence": True, "linger.ms": linger_ms}
    )
    events = rows(path)
    first = next(events, None)  # open the file before the clock starts
    late = Histogram()
    sent = clicks = measured_clicks = 0
    start_us = time.time_ns() // 1000
    row = first
    while row is not None and (limit is None or sent < limit):
        session, aid, ts, typ = row
        if rate:
            due_us = start_us + int(sent * 1e6 / rate)
            now_us = time.time_ns() // 1000
            if now_us < due_us:
                time.sleep((due_us - now_us) / 1e6)
                now_us = time.time_ns() // 1000
            late.add(max(now_us - due_us, 0))
            stamp = due_us
        else:
            stamp = time.time_ns() // 1000
        warm_up = bool(rate) and sent < warmup_s * rate
        value = event_value(session, aid, ts, typ, stamp, warm_up)
        if typ == 0:
            clicks += 1
            measured_clicks += not warm_up
        while True:
            try:
                producer.produce(topic, value=value, key=b"%d" % session, on_delivery=delivered)
                break
            except BufferError:  # the local queue is full: let deliveries drain
                producer.poll(0.01)
        producer.poll(0)
        if errors:
            raise KafkaException(f"delivery error after {sent} events: {errors[0]}")
        sent += 1
        row = next(events, None)
    send_end_us = time.time_ns() // 1000
    if producer.flush(60):
        raise KafkaException("messages still undelivered after 60 s")
    if errors:
        raise KafkaException(f"{len(errors)} delivery errors, first: {errors[0]}")
    seconds = (send_end_us - start_us) / 1e6
    out = {
        "file": path,
        "topic": topic,
        "events": sent,
        "clicks": clicks,
        "measured_clicks": measured_clicks,
        "warmup_s": warmup_s if rate else 0,
        "offered_rate": rate,
        "seconds": seconds,
        "achieved_rate": sent / seconds if seconds else None,
        "linger_ms": linger_ms,
        "start_us": start_us,
    }
    if rate:
        out["late_us"] = {q: late.percentile(q) for q in (0.5, 0.99, 0.999, 1.0)}
    return out


def lag(bootstrap: str, topic: str, group: str, tries: int = 10) -> dict:
    """Events in `topic` past the offsets `group` has committed. A Flink Kafka source commits
    at each completed checkpoint, so 0 means every event was processed before a checkpoint.
    Retries errors Kafka marks as retriable (a group coordinator that is still loading)."""
    for attempt in range(tries):
        try:
            return _lag(bootstrap, topic, group)
        except KafkaException as e:
            # A new group's coordinator answers "not coordinator" for a moment after the group
            # appears; librdkafka does not mark that one retriable.
            transient = e.args[0].retriable() or e.args[0].code() in COORDINATOR_ERRORS
            if not transient or attempt == tries - 1:
                raise
            time.sleep(2)
    raise AssertionError("unreachable")


def _lag(bootstrap: str, topic: str, group: str) -> dict:
    consumer = Consumer(
        {"bootstrap.servers": bootstrap, "group.id": group, "enable.auto.commit": False}
    )
    try:
        partitions = consumer.list_topics(topic, timeout=10).topics[topic].partitions
        tps = [TopicPartition(topic, p) for p in partitions]
        end = {tp.partition: consumer.get_watermark_offsets(tp, timeout=10)[1] for tp in tps}
        committed = {tp.partition: max(tp.offset, 0) for tp in consumer.committed(tps, timeout=10)}
    finally:
        consumer.close()
    return {
        "events": sum(end.values()),
        "committed": sum(committed.values()),
        "lag": sum(end[p] - committed[p] for p in end),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["send", "lag"])
    parser.add_argument("--topic", required=True)
    parser.add_argument("--bootstrap", default="kafka:19092")
    parser.add_argument("--file", help="send: the replay file")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--rate", type=float, help="send: events per second; none: at once")
    parser.add_argument("--limit", type=int, help="send: 0 makes the topic only")
    parser.add_argument("--linger-ms", type=float, default=5)
    parser.add_argument("--topic-exists", action="store_true", help="send: no new topic")
    parser.add_argument("--warmup-s", type=float, default=0, help="send: warm-up seconds")
    parser.add_argument("--group", help="lag: the job's consumer group (gvcr-<run>)")
    args = parser.parse_args(argv)
    if args.task == "lag":
        print(json.dumps(lag(args.bootstrap, args.topic, args.group)))
        return
    if not args.topic_exists:
        create_topic(args.bootstrap, args.topic, args.partitions)
    if args.limit == 0:  # only the topic, so that a job can start on it before the events
        return
    out = send(
        args.file, args.bootstrap, args.topic, args.rate, args.limit, args.linger_ms, args.warmup_s
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
