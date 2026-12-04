"""WindowWriter with stand-ins for Flink's state, timers and the store (no cluster)."""

import json

from gvcr_stream import job
from gvcr_stream.window import Window, decode, store_key


class State:
    def __init__(self):
        self.v = None

    def value(self):
        return self.v

    def update(self, v):
        self.v = v


class Store:
    def __init__(self):
        self.kv, self.hashes = {}, {}

    def set(self, k, v):
        self.kv[k] = v

    def hset(self, k, mapping):
        assert all(v is not None for v in mapping.values()), mapping
        self.hashes[k] = mapping


class Timers:
    def __init__(self):
        self.registered = []

    def current_processing_time(self):
        return 1_000

    def register_processing_time_timer(self, t):
        self.registered.append(t)


class Ctx:
    def __init__(self):
        self.timers = Timers()

    def timer_service(self):
        return self.timers


class RuntimeContext:
    def __init__(self):
        self.descriptors = []

    def get_state(self, descriptor):
        self.descriptors.append(descriptor)
        return State()


def writer():
    """A writer opened through its own open(), with the store replaced."""
    w = job.WindowWriter("unused", 0, "t")
    ctx = RuntimeContext()
    w.open(ctx)
    assert [d.name for d in ctx.descriptors] == ["window"]
    w.store, w.writer = Store(), "w0"
    return w


def test_each_click_writes_the_whole_window_and_one_timer_is_pending():
    w, ctx = writer(), Ctx()
    assert tuple(w.process_element((7, 10, 100, 0, 0), ctx)) == ()  # iterable, no output
    w.process_element((7, 11, 200, 0, 0), ctx)
    assert decode(w.store.kv[store_key(7)]) == Window(2, 200, (10, 11))
    assert decode(bytes(w.window.value())) == Window(2, 200, (10, 11))
    assert ctx.timers.registered == [1_000 + job.STATS_AFTER_MS]
    assert tuple(w.on_timer(2_000, ctx)) == ()
    stats = w.store.hashes[job.stats_key("t", "w0")]
    assert stats["clicks"] == 2 and sum(json.loads(stats["hist"])) == 2
    w.process_element((8, 12, 300, 0, 0), ctx)  # a new timer after the last one fired
    assert len(ctx.timers.registered) == 2


def test_a_timer_restored_before_any_click_writes_nothing():
    w, ctx = writer(), Ctx()
    assert tuple(w.on_timer(2_000, ctx)) == ()
    assert w.store.hashes == {} and not w.stats_due
    w.close()
    assert w.store.hashes == {}


def test_parse_click_keeps_clicks_only():
    click = b'{"session":1,"aid":2,"ts":3,"type":0,"sent_us":4}'.decode()
    cart = click.replace('"type":0', '"type":1')
    assert list(job.parse_click(click)) == [(1, 2, 3, 4, 0)]
    warm = click.replace("}", ',"w":1}')
    assert list(job.parse_click(warm)) == [(1, 2, 3, 4, 1)]
    assert list(job.parse_click(cart)) == []


def test_warm_up_clicks_are_written_but_not_measured():
    w, ctx = writer(), Ctx()
    w.process_element((7, 10, 100, 0, 1), ctx)
    w.process_element((7, 11, 200, 0, 0), ctx)
    assert decode(w.store.kv[store_key(7)]) == Window(2, 200, (10, 11))
    assert w.clicks == 2 and w.latency.n == 1
