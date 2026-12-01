"""Small websocket client for the StarVLA msgpack/NumPy policy protocol.

This module is intentionally independent of the StarVLA repository so it can be
installed beside ``XPolicyLab/policy/starVLA_eef/model.py`` on the remote
RoboDojo/4090 client.  It speaks the same protocol as
``deployment/model_server/tools/websocket_policy_client.py``.
"""
from __future__ import annotations

import functools
import logging
import os
import time
from typing import Any, Dict, Tuple

import msgpack
import numpy as np
import websockets.sync.client


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported ndarray dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj: Any) -> Any:
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        )
    if isinstance(obj, dict) and b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_pack = functools.partial(msgpack.packb, default=_pack_array)
_unpack = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class StarVLAWebSocketClient:
    """Blocking websocket client with the StarVLA policy-server handshake."""

    def __init__(self, host: str, port: int, timeout: float = 300.0) -> None:
        if host in ("", "0.0.0.0"):
            raise ValueError("Use a reachable StarVLA server host, not 0.0.0.0")
        # Direct policy traffic must not be routed through an ambient HTTP proxy.
        for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)
        self._uri = f"ws://{host}:{int(port)}"
        self._timeout = float(timeout)
        self._metadata: Dict[str, Any] = {}
        self._ws = self._connect()

    def _connect(self):
        logging.info("Waiting for StarVLA policy server at %s", self._uri)
        started = time.monotonic()
        last_error: Exception | None = None
        while time.monotonic() - started < self._timeout:
            try:
                # The StarVLA server does not enable websocket compression.
                connection = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=150,
                    ping_interval=None,
                    ping_timeout=60,
                )
                first = connection.recv()
                if isinstance(first, str):
                    raise RuntimeError(f"StarVLA server sent a text error before handshake: {first}")
                metadata = _unpack(first)
                if not isinstance(metadata, dict):
                    raise RuntimeError(f"Invalid StarVLA handshake metadata: {type(metadata).__name__}")
                self._metadata = metadata
                logging.info("Connected to StarVLA policy server; metadata=%s", metadata)
                return connection
            except (ConnectionRefusedError, OSError, TimeoutError) as exc:
                last_error = exc
                logging.info("Still waiting for StarVLA policy server %s ...", self._uri)
                time.sleep(2.0)
        raise TimeoutError(f"Could not connect to StarVLA policy server at {self._uri}") from last_error

    def get_server_metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def predict_action(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._ws.send(_pack(request))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"StarVLA policy server error:\n{response}")
        result = _unpack(response)
        if not isinstance(result, dict):
            raise RuntimeError(f"Invalid StarVLA response: {type(result).__name__}")
        if not result.get("ok", False):
            raise RuntimeError(f"StarVLA inference failed: {result.get('error', result)}")
        return result

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass