"""Tests for negotiated lossless remote chunk and parameter broadcast compression."""
from __future__ import annotations

from multiprocessing.connection import Client, Listener
import queue
import threading
import time

import numpy as np
import pytest

from ballrain.env import EnvConfig
from ballrain.train import remote as R
from ballrain.train.remote import (
    COMPRESS_MAGIC,
    PROTOCOL,
    RemoteBridge,
    RemoteHub,
    decode_message,
    encode_message,
    negotiate_codec,
    supported_codecs,
)


class _ThreadCtrlQueue(queue.Queue):
    def cancel_join_thread(self):
        pass


def _assert_bit_exact(a, b):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray)
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        if a.flags.writeable:
            assert b.flags.writeable
        assert b.flags.c_contiguous
        if a.dtype.hasobject:
            assert np.array_equal(a, b)
        else:
            a_c = a if (a.ndim == 0 or a.flags.c_contiguous) else np.ascontiguousarray(a)
            b_c = b if (b.ndim == 0 or b.flags.c_contiguous) else np.ascontiguousarray(b)
            assert np.array_equal(
                np.frombuffer(a_c, dtype=np.uint8),
                np.frombuffer(b_c, dtype=np.uint8),
            )
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys())
        for k in a:
            _assert_bit_exact(a[k], b[k])
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b):
            _assert_bit_exact(x, y)
    elif isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            _assert_bit_exact(x, y)
    else:
        assert a == b


def _make_l01_chunk(T: int = 256, n_obs: int = 349, seed: int = 7) -> dict:
    """Realistic L01 f8 (256 x 349 float32) rollout chunk matching worker.py layout."""
    rng = np.random.default_rng(seed)
    raw = np.zeros((T, n_obs), dtype=np.float32)
    raw[:, 0] = 1.0  # valid
    raw[:, 1] = 1.0  # wood ball
    raw[:, 4:44] = np.cumsum(rng.normal(0, 0.01, size=(T, 40)).astype(np.float32), axis=0)
    hg = np.full((T, 49), -1.0, dtype=np.float32)
    hg[:, 15:35] = np.float32(-0.125) + np.round(np.linspace(0, 0.05, T, dtype=np.float32)[:, None], 4)
    raw[:, 44:93] = hg
    raw[:, 93:101] = np.where(rng.random((1, 8)) < 0.6, 1.0, 0.35).astype(np.float32)
    raw[:, 101:111] = np.cumsum(rng.normal(0, 0.005, size=(T, 10)).astype(np.float32), axis=0)
    raw[:, 141:175] = np.round(
        np.clip(np.cumsum(rng.normal(0, 0.003, size=(T, 34)).astype(np.float32), axis=0), -1, 1), 3
    )
    raw[:, 175:200] = np.where(rng.random((T, 25)) < 0.7, 0.0, 1.0).astype(np.float32)
    active = rng.random((T, n_obs - 200)) < 0.15
    raw[:, 200:] = np.where(active, rng.normal(0, 0.3, (T, n_obs - 200)).astype(np.float32), 0.0)

    term = np.zeros(T, dtype=bool)
    trunc = np.zeros(T, dtype=bool)
    tv = np.zeros(T, dtype=np.float32)
    end_reasons = {}
    if T >= 10:
        term[T // 2] = True
        end_reasons[T // 2] = "death"
    if T >= 4:
        trunc[T - 1] = True
        tv[T - 1] = 2.5
        end_reasons[T - 1] = "cap"

    return {
        "obs": None,
        "raw": raw,
        "actions": rng.integers(0, 9, size=T, dtype=np.int64),
        "logp": rng.normal(-1.5, 0.5, size=T).astype(np.float32),
        "values": np.cumsum(rng.normal(0, 0.02, size=T).astype(np.float32)),
        "rewards": rng.normal(0.05, 0.02, size=T).astype(np.float32),
        "terminated": term,
        "truncated": trunc,
        "trunc_values": tv,
        "episode_id": np.where(np.arange(T) <= T // 2, 1, 2).astype(np.int64),
        "end_reasons": end_reasons,
        "start_tags": [{"kind": "spawn", "frame": 0, "sector": 1, "source": "spawn"}],
        "start_ref": np.zeros(T, dtype=np.int16),
        "past_cp": np.zeros(T, dtype=bool),
        "last_value": 1.25,
        "wid": 0,
        "copy": "hl-00",
        "version": 42,
        "episodes": [{"ep": 1, "ret": 12.5, "end": "death"}],
        "runs": [],
        "errors": [],
        "backend": "headless",
        "t_chunk": 0.25,
        "t_reset": 0.01,
        "frames": T * 2,
    }


def _make_params(version: int = 10, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "version": version,
        "model": {
            "pi.0.weight": rng.normal(0, 0.05, size=(256, 349)).astype(np.float32),
            "pi.0.bias": np.zeros(256, dtype=np.float32),
            "pi.2.weight": rng.normal(0, 0.05, size=(256, 256)).astype(np.float32),
            "pi.2.bias": np.zeros(256, dtype=np.float32),
            "pi.4.weight": rng.normal(0, 0.05, size=(27, 256)).astype(np.float32),
            "pi.4.bias": np.zeros(27, dtype=np.float32),
            "vf.0.weight": rng.normal(0, 0.05, size=(256, 349)).astype(np.float32),
            "vf.0.bias": np.zeros(256, dtype=np.float32),
        },
        "rms": {
            "mean": rng.normal(0, 1.0, size=349).astype(np.float64),
            "var": rng.uniform(0.1, 4.0, size=349).astype(np.float64),
            "count": 123456.0,
        },
        "curriculum": {"frontier": 0.45, "weighted": True},
    }


@pytest.mark.parametrize("codec", ["zstd", "zlib"])
def test_bit_exact_roundtrip_all_dtypes_shapes_and_tails(codec):
    rng = np.random.default_rng(11)
    # Construct special IEEE-754 bit patterns: -0.0, subnormals, +/-inf, custom NaN payload
    special_f32 = np.array(
        [0.0, -0.0, np.inf, -np.inf, np.nextafter(0.0, 1.0, dtype=np.float32), 1.0, -3.5],
        dtype=np.float32,
    )
    special_bits = special_f32.view(np.uint32).copy()
    special_bits[-1] = 0x7FC01234  # NaN with non-canonical payload
    special_f32 = np.repeat(special_bits.view(np.float32), 256)  # > 4 KiB

    struct_dt = np.dtype([("ckid", "<i4"), ("pos", "<f4", (3,)), ("flag", "?")], align=True)
    struct_arr = np.zeros(200, dtype=struct_dt)
    struct_arr["ckid"] = np.arange(200)
    struct_arr["pos"] = rng.normal(0, 1, size=(200, 3)).astype(np.float32)
    struct_arr["flag"] = (np.arange(200) % 2) == 0

    non_contig = np.arange(4000, dtype=np.float64).reshape(40, 100)[::-2, ::3]
    big_endian = np.linspace(-10, 10, 1500, dtype=np.dtype(">f4"))

    payload = {
        "f16": np.linspace(-1, 1, 3000, dtype=np.float16),
        "f32": special_f32,
        "f64": non_contig,
        "be_f4": big_endian,
        "i8": np.arange(-128, 128, dtype=np.int8),
        "u8": np.arange(256, dtype=np.uint8),
        "i16": np.arange(-1000, 1000, dtype=np.int16),
        "u16": np.arange(2000, dtype=np.uint16),
        "i32": np.arange(-1000, 1000, dtype=np.int32),
        "u32": np.arange(2000, dtype=np.uint32),
        "i64": np.arange(-1000, 1000, dtype=np.int64),
        "u64": np.arange(2000, dtype=np.uint64),
        "bool": (np.arange(500) % 3) == 0,
        "c64": (np.arange(600, dtype=np.float32) + 1j * np.arange(600, dtype=np.float32)).astype(np.complex64),
        "scalar_neg0": np.array(-0.0, dtype=np.float32),
        "empty_2d": np.zeros((0, 349), dtype=np.float32),
        "empty_1d": np.zeros((0,), dtype=np.int64),
        "struct": struct_arr,
        "nested": [{"a": np.ones((8, 8), dtype=np.float32)}, (np.zeros(4, dtype=np.int32), "ok")],
        "obj_arr": np.array(["x", "y"], dtype=object),
    }

    wire = encode_message(payload, codec)
    assert wire[:4] == COMPRESS_MAGIC
    out = decode_message(wire)
    _assert_bit_exact(payload, out)

    # Partial chunks and episode tails (T=1, T=17, T=63)
    for t in (1, 17, 63):
        chunk = _make_l01_chunk(T=t)
        raw_wire = encode_message(chunk, codec)
        back = decode_message(raw_wire)
        _assert_bit_exact(chunk, back)


def test_threshold_and_incompressible_fallback():
    # <= 4 KiB stays uncompressed raw pickle
    small = {"type": "data", "msg": {"wid": 0, "small": np.arange(64, dtype=np.float32)}}
    wire_small = encode_message(small, "zstd")
    assert wire_small[:4] != COMPRESS_MAGIC
    _assert_bit_exact(small, decode_message(wire_small))

    # > 4 KiB incompressible random bytes falls back seamlessly to raw pickle
    rng = np.random.default_rng(99)
    incompressible = {
        "type": "data",
        "msg": {"noise": np.frombuffer(rng.bytes(32 * 1024), dtype=np.uint8).copy()},
    }
    wire_noise = encode_message(incompressible, "zstd")
    assert wire_noise[:4] != COMPRESS_MAGIC
    _assert_bit_exact(incompressible, decode_message(wire_noise))

    # > 4 KiB compressible non-array payload uses compressed framing (flags=0)
    big_text = {"type": "data", "msg": {"errors": [f"repeated error line {i:04d}: " + "ab" * 120 for i in range(40)]}}
    wire_text = encode_message(big_text, "zstd")
    assert wire_text[:4] == COMPRESS_MAGIC
    assert len(wire_text) < len(encode_message(big_text, None))
    assert decode_message(wire_text) == big_text


def test_codec_negotiation_and_kill_switch(monkeypatch):
    monkeypatch.delenv("BALLRAIN_REMOTE_COMPRESS", raising=False)
    codecs = supported_codecs()
    assert "zstd" in codecs and "zlib" in codecs
    assert codecs.index("zstd") < codecs.index("zlib")
    assert negotiate_codec(codecs, ["zlib", "zstd"]) == "zstd"
    assert negotiate_codec(codecs, ["zlib"]) == "zlib"
    assert negotiate_codec(codecs, []) is None
    assert negotiate_codec(codecs, None) is None

    # Fallback preference when higher codecs are unavailable
    monkeypatch.setattr(R, "_probe_codecs", lambda: {"lz4_frame": (None, None), "zlib": (None, None)})
    assert supported_codecs() == ["lz4_frame", "zlib"]

    # Kill switch BALLRAIN_REMOTE_COMPRESS=0
    monkeypatch.setenv("BALLRAIN_REMOTE_COMPRESS", "0")
    assert supported_codecs() == []


def test_end_to_end_kill_switch_and_zlib_fallback(monkeypatch):
    # 1. Kill switch on bridge disables compression end-to-end
    data_q: queue.Queue = queue.Queue()
    template = {"env": EnvConfig(level=1), "seed": 1, "run": "ks", "worker": {}}
    hub = RemoteHub(("127.0.0.1", 0), b"ks-key", data_q, template, log=lambda *_: None)
    try:
        monkeypatch.setenv("BALLRAIN_REMOTE_COMPRESS", "0")
        br = RemoteBridge(
            hub._listener.address, b"ks-key", ["c0"], "headless", lambda c: f"out/{c}",
            host="ks-host", log=lambda *_: None,
        )
        assert br.connect(timeout_s=5.0)
        assert br._codec is None
        pq = _ThreadCtrlQueue()
        br.ctrl_qs = [pq]
        threading.Thread(target=br._recv_loop, daemon=True).start()
        params = _make_params(version=11)
        hub.publish(params)
        _assert_bit_exact(params, pq.get(timeout=5.0))
        ch = _make_l01_chunk(T=32)
        br._forward(ch)
        got = data_q.get(timeout=5.0)
        _assert_bit_exact(ch["raw"], got["raw"])
        br.shutdown(wait_s=0.5)

        # 2. Fallback negotiation to zlib when BALLRAIN_REMOTE_COMPRESS=zlib on bridge
        monkeypatch.setenv("BALLRAIN_REMOTE_COMPRESS", "zlib")
        br2 = RemoteBridge(
            hub._listener.address, b"ks-key", ["c0"], "headless", lambda c: f"out/{c}",
            host="zlib-host", log=lambda *_: None,
        )
        assert br2.connect(timeout_s=5.0)
        assert br2._codec == "zlib"
        pq2 = _ThreadCtrlQueue()
        br2.ctrl_qs = [pq2]
        threading.Thread(target=br2._recv_loop, daemon=True).start()
        _assert_bit_exact(params, pq2.get(timeout=5.0))  # receives latest published snapshot on connect
        params2 = _make_params(version=12)
        hub.publish(params2)
        _assert_bit_exact(params2, pq2.get(timeout=5.0))
        ch2 = _make_l01_chunk(T=64)
        br2._forward(ch2)
        got2 = data_q.get(timeout=5.0)
        _assert_bit_exact(ch2["raw"], got2["raw"])
        br2.shutdown(wait_s=0.5)
    finally:
        hub.close()


def test_backward_compat_new_hub_with_legacy_bridge():
    data_q: queue.Queue = queue.Queue()
    template = {"env": EnvConfig(level=1), "seed": 1, "run": "compat", "worker": {}}
    hub = RemoteHub(("127.0.0.1", 0), b"compat-key", data_q, template, log=lambda *_: None)
    try:
        params = _make_params(version=5)
        hub.publish(params)

        c = Client(hub._listener.address, authkey=b"compat-key")
        try:
            # Legacy hello has no "codecs" key
            c.send({"type": "hello", "protocol": PROTOCOL, "host": "legacy-node", "session": 1,
                    "backend": "headless", "n_workers": 1, "features_f8": True})
            cfg = c.recv()
            assert cfg["type"] == "config"
            assert cfg.get("codec") is None and cfg.get("codecs") == []

            # Receives standard uncompressed pickle params via c.recv()
            m = c.recv()
            assert m["type"] == "params"
            _assert_bit_exact(params, m["msg"])

            # Sends standard uncompressed pickle chunk via c.send()
            chunk = _make_l01_chunk(T=32)
            c.send({"type": "data", "msg": chunk})
            got = data_q.get(timeout=5.0)
            assert got["wid"] == cfg["wid_base"] and got["remote"] is True
            _assert_bit_exact(chunk["raw"], got["raw"])
            c.send({"type": "bye"})
        finally:
            c.close()
    finally:
        hub.close()


def test_backward_compat_new_bridge_with_legacy_hub():
    received_data: list = []
    srv_ready = threading.Event()
    listener = Listener(("127.0.0.1", 0), authkey=b"compat-key")
    params = _make_params(version=9)
    chunk = _make_l01_chunk(T=32)

    def legacy_hub():
        srv_ready.set()
        conn = listener.accept()
        try:
            hello = conn.recv()
            assert "codecs" in hello
            # Legacy hub omits "codec" and "codecs" from config
            conn.send({"type": "config", "template": {"env": EnvConfig(level=1), "seed": 1, "run": "r", "worker": {}},
                       "template_id": "tid-1", "wid_base": 200})
            # Legacy hub sends uncompressed params
            conn.send({"type": "params", "msg": params})
            # Legacy hub expects uncompressed data via conn.recv()
            msg = conn.recv()
            received_data.append(msg)
            try:
                bye = conn.recv()
                assert bye["type"] == "bye"
            except (EOFError, ConnectionResetError):
                pass
        finally:
            conn.close()

    th = threading.Thread(target=legacy_hub, daemon=True)
    th.start()
    srv_ready.wait(timeout=5.0)

    br = RemoteBridge(listener.address, b"compat-key", ["c0"], "headless", lambda c: f"out/{c}", log=lambda *_: None)
    try:
        assert br.connect(timeout_s=5.0)
        assert br._codec is None
        q = _ThreadCtrlQueue()
        br.ctrl_qs = [q]
        t_rx = threading.Thread(target=br._recv_loop, daemon=True)
        t_rx.start()
        got_params = q.get(timeout=5.0)
        _assert_bit_exact(params, got_params)

        br._forward(chunk)
        br.shutdown(wait_s=1.0)
        th.join(timeout=5.0)
        assert len(received_data) == 1
        assert received_data[0]["type"] == "data"
        _assert_bit_exact(chunk["raw"], received_data[0]["msg"]["raw"])
    finally:
        br.stop = True
        listener.close()


def test_concurrent_multi_bridge_chunks_and_shared_broadcast(monkeypatch):
    monkeypatch.delenv("BALLRAIN_REMOTE_COMPRESS", raising=False)
    data_q: queue.Queue = queue.Queue()
    template = {"env": EnvConfig(level=1), "seed": 1, "run": "multi", "worker": {}}
    hub = RemoteHub(("127.0.0.1", 0), b"multi-key", data_q, template, log=lambda *_: None)
    bridges: list[RemoteBridge] = []
    param_qs: list[queue.Queue] = []
    try:
        for i in range(3):
            br = RemoteBridge(
                hub._listener.address, b"multi-key", [f"c{i}-0", f"c{i}-1"],
                "headless", lambda c: f"out/{c}", host=f"host-{i}", log=lambda *_: None,
            )
            assert br.connect(timeout_s=5.0)
            assert br._codec == "zstd"
            pq: queue.Queue = _ThreadCtrlQueue()
            br.ctrl_qs = [pq]
            threading.Thread(target=br._recv_loop, daemon=True).start()
            bridges.append(br)
            param_qs.append(pq)

        # Broadcast parameters once -> compressed once and shared across all 3 bridges
        params = _make_params(version=77)
        hub.publish(params)
        for pq in param_qs:
            got = pq.get(timeout=5.0)
            _assert_bit_exact(params, got)

        assert hub._latest_bytes is not None and hub._latest_bytes[0] is params
        cached_zstd = hub._latest_bytes[1]["zstd"]
        raw_params_size = len(encode_message({"type": "params", "msg": params}, None))
        assert len(cached_zstd) < raw_params_size
        assert hub.stats["bytes_params"] == 3 * len(cached_zstd)

        # Concurrent chunk forwarding across all 3 bridges
        sent_chunks = {i: [_make_l01_chunk(T=256, seed=100 + i * 10 + j) for j in range(4)] for i in range(3)}
        errs = []

        def sender(idx: int):
            try:
                for j, ch in enumerate(sent_chunks[idx]):
                    ch["wid"] = j % 2
                    bridges[idx]._forward(ch)
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        threads = [threading.Thread(target=sender, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errs

        received = [data_q.get(timeout=5.0) for _ in range(12)]
        assert len(received) == 12
        by_host = {f"host-{i}": [] for i in range(3)}
        for m in received:
            assert m["remote"] is True
            by_host[m["host"]].append(m)
        for i in range(3):
            assert len(by_host[f"host-{i}"]) == 4
            expected_by_seq = {int(c["raw"][0, 4] * 1e6): c for c in sent_chunks[i]}
            for m in by_host[f"host-{i}"]:
                key = int(m["raw"][0, 4] * 1e6)
                _assert_bit_exact(expected_by_seq[key]["raw"], m["raw"])
                _assert_bit_exact(expected_by_seq[key]["actions"], m["actions"])
        assert hub.stats["bytes_chunks"] > 0
    finally:
        for br in bridges:
            br.shutdown(wait_s=0.5)
        hub.close()


def test_l01_chunk_compression_ratio_latency_and_sps_ceiling():
    chunk = _make_l01_chunk(T=256, n_obs=349)
    raw_wire = encode_message({"type": "data", "msg": chunk}, None)
    # Warm up
    comp_wire = encode_message({"type": "data", "msg": chunk}, "zstd")
    dec = decode_message(comp_wire)
    _assert_bit_exact(chunk, dec["msg"])

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        comp_wire = encode_message({"type": "data", "msg": chunk}, "zstd")
    enc_ms = (time.perf_counter() - t0) / iters * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters):
        decode_message(comp_wire)
    dec_ms = (time.perf_counter() - t0) / iters * 1000.0

    ratio = len(raw_wire) / len(comp_wire)
    assert len(raw_wire) > 350 * 1024  # ~359 KiB raw L01 chunk
    assert ratio > 2.0, f"expected >2x compression on L01 chunk, got {ratio:.2f}x"
    assert enc_ms < 25.0 and dec_ms < 25.0

    # Sustained wire SPS ceiling = 256 steps/chunk * (link_bps / 8) / len(comp_wire)
    def sps_for_mbps(mbps: float) -> float:
        return 256.0 * (mbps * 1e6 / 8.0) / len(comp_wire)

    wifi_100m = sps_for_mbps(100.0)
    lan_1g = sps_for_mbps(1000.0)
    lan_2g5 = sps_for_mbps(2500.0)
    print(
        f"\n[L01 256x349 f32] raw={len(raw_wire)/1024:.1f} KiB, zstd={len(comp_wire)/1024:.1f} KiB "
        f"({ratio:.2f}x), enc={enc_ms:.3f} ms, dec={dec_ms:.3f} ms | "
        f"wire ceiling: 100M WiFi={wifi_100m/1e3:.1f}k sps, 1G={lan_1g/1e3:.1f}k sps, 2.5G={lan_2g5/1e3:.1f}k sps"
    )
    assert lan_1g > 180_000 and lan_2g5 > 450_000
