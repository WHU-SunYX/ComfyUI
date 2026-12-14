import json
import logging
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import comfy.model_prefetch


_OUTPUT = os.environ.get("I2V_AIMDO_PROFILE_LOG")
_ACTIVE_GRAPH = ContextVar("h3_aimdo_profile_graph", default=None)
_SCOPES = ("other", "attention", "mlp", "adaln", "input", "output")
_SCOPE_IDS = {name: index for index, name in enumerate(_SCOPES)}
_NO_PROFILE = nullcontext()


@lru_cache(maxsize=4)
def _warn(message):
    logging.warning("H3 Aimdo profile: %s", message)


def _write_snapshot(snapshot, device, started_ns, finished):
    scope_id = snapshot.peak_scope & 0xff
    block_index = (snapshot.peak_scope >> 8) - 1
    complete = (
        finished and snapshot.allocations > 0 and snapshot.allocations == snapshot.frees
        and not (snapshot.missed_events or snapshot.escaped_allocations or snapshot.live_at_end.allocations)
    )
    record = {
        "event": "h3_aimdo_malloc_graph_forward",
        "version": 1,
        "status": "success" if finished else "error",
        "complete": complete,
        "pid": os.getpid(),
        "tid": threading.get_native_id(),
        "device": str(device),
        "forward_index": snapshot.forward_index,
        "start_time_ns": started_ns,
        "end_time_ns": time.time_ns(),
        "peak": {
            **snapshot.peak.as_dict(),
            "time_ns": snapshot.peak_time_ns or None,
            "trigger_scope": _SCOPES[scope_id],
            "trigger_block_index": block_index if block_index >= 0 else None,
            "trigger_requested_bytes": snapshot.trigger_requested_bytes,
            "physical_bytes": snapshot.physical_bytes_at_peak,
            "by_scope": {name: snapshot.groups[index].as_dict() for index, name in enumerate(_SCOPES)},
        },
        "physical_bytes_at_end": snapshot.physical_bytes_at_end,
        "graph_used_high_water_bytes": snapshot.graph_used_high_water_bytes,
        "allocation_count": snapshot.allocations,
        "free_count": snapshot.frees,
        "replay_allocation_count": snapshot.replay_allocations,
        "missed_event_count": snapshot.missed_events,
        "escaped_allocation_count": snapshot.escaped_allocations,
        "live_at_end": snapshot.live_at_end.as_dict(),
    }
    path = Path(_OUTPUT)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError as exc:
        _warn(f"could not write {path}: {exc}")


@contextmanager
def _forward(device, compile_allocations):
    graph = comfy.model_prefetch.MALLOC_GRAPHS.get(threading.get_ident()) if compile_allocations else None
    if graph is None:
        _warn("no active Aimdo allocation graph. Enable the Comfy model compiler on CUDA.")
        yield
        return
    begin = getattr(graph, "profile_begin", None)
    if begin is None or not begin():
        _warn("could not start allocation tracing. Check that both the Aimdo Python package and its native library include the profiling patch.")
        yield
        return

    started_ns = time.time_ns()
    token = _ACTIVE_GRAPH.set(graph)
    finished = False
    try:
        yield
        finished = True
    finally:
        _ACTIVE_GRAPH.reset(token)
        snapshot = graph.profile_end()
        if snapshot is not None:
            _write_snapshot(snapshot, device, started_ns, finished)
        else:
            _warn("could not read the allocation snapshot. Check the Aimdo profiling ABI.")


def forward(device, compile_allocations):
    return _forward(device, compile_allocations) if _OUTPUT else _NO_PROFILE


def scope(name, block_index=-1):
    graph = _ACTIVE_GRAPH.get() if _OUTPUT else None
    if graph is None:
        return _NO_PROFILE
    return graph.profile_scope(((block_index + 1) << 8) | _SCOPE_IDS[name])
