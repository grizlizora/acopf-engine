"""Thin Python wrapper over Rust `libacopf` C ABI (or optional PyO3 extension). Zero hot loops."""
from __future__ import annotations

import ctypes
import json
import os
import platform
from pathlib import Path
from typing import Any


def _find_library() -> Path:
    override = os.environ.get("ACOPF_LIB")
    if override:
        p = Path(override)
        if p.exists():
            return p
    root = Path(__file__).resolve().parents[2]
    sys_name = platform.system()
    lib_name = {"Darwin": "libacopf.dylib", "Windows": "acopf.dll"}.get(sys_name, "libacopf.so")
    for profile in ("release", "debug"):
        cand = root / "target" / profile / lib_name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate {lib_name} under {root / 'target'}. Run `cargo build --release`.")


class _NativeAcOpf:
    def __init__(self) -> None:
        self._lib = ctypes.CDLL(str(_find_library()))
        self._lib.acopf_solve_matpower_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.acopf_solve_matpower_file.restype = ctypes.c_void_p
        self._lib.acopf_solve_string.argtypes = [ctypes.c_char_p, ctypes.c_bool, ctypes.c_char_p]
        self._lib.acopf_solve_string.restype = ctypes.c_void_p
        self._lib.acopf_verify_matpower_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.acopf_verify_matpower_file.restype = ctypes.c_void_p
        self._lib.acopf_certify_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.acopf_certify_file.restype = ctypes.c_void_p
        self._lib.acopf_screen_n1_file.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
        self._lib.acopf_screen_n1_file.restype = ctypes.c_void_p
        self._lib.acopf_solve_series_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.acopf_solve_series_json.restype = ctypes.c_void_p
        self._lib.acopf_gpu_capabilities.argtypes = []
        self._lib.acopf_gpu_capabilities.restype = ctypes.c_void_p
        self._lib.acopf_free_string.argtypes = [ctypes.c_void_p]
        self._lib.acopf_free_string.restype = None

    def _consume_json(self, ptr: int) -> dict[str, Any]:
        if not ptr:
            raise RuntimeError("libacopf returned null pointer")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return json.loads(raw.decode("utf-8"))
        finally:
            self._lib.acopf_free_string(ptr)

    def solve_file(self, path: str | Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg_b = json.dumps(config, allow_nan=False).encode("utf-8") if config else None
        return self._consume_json(self._lib.acopf_solve_matpower_file(str(path).encode("utf-8"), cfg_b))

    def solve_str(self, text: str, *, is_json: bool = False, config: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg_b = json.dumps(config, allow_nan=False).encode("utf-8") if config else None
        return self._consume_json(self._lib.acopf_solve_string(text.encode("utf-8"), is_json, cfg_b))

    def verify_file(self, path: str | Path, solution: dict[str, Any]) -> dict[str, Any]:
        return self._consume_json(self._lib.acopf_verify_matpower_file(str(path).encode("utf-8"), json.dumps(solution, allow_nan=False).encode("utf-8")))

    def certify_file(self, path: str | Path, solution: dict[str, Any]) -> dict[str, Any]:
        return self._consume_json(self._lib.acopf_certify_file(str(path).encode("utf-8"), json.dumps(solution, allow_nan=False).encode("utf-8")))

    def screen_n1(self, path: str | Path, limit: int = 5, config: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg_b = json.dumps(config, allow_nan=False).encode("utf-8") if config else None
        return self._consume_json(self._lib.acopf_screen_n1_file(str(path).encode("utf-8"), limit, cfg_b))

    def solve_series(
        self, paths: list[str | Path], *, storages: list[dict[str, Any]] | None = None,
        damped_kolafa: bool = True, config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req = {"paths": [str(p) for p in paths], "storages": storages, "damped_kolafa": damped_kolafa}
        cfg_b = json.dumps(config, allow_nan=False).encode("utf-8") if config else None
        return self._consume_json(self._lib.acopf_solve_series_json(json.dumps(req, allow_nan=False).encode("utf-8"), cfg_b))


_SINGLETON: _NativeAcOpf | None = None


def _native() -> _NativeAcOpf:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = _NativeAcOpf()
    return _SINGLETON


def gpu_capabilities() -> dict[str, Any]:
    return _native()._consume_json(_native()._lib.acopf_gpu_capabilities())


def solve_matpower(path: str | Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _native().solve_file(path, config=config)


def solve_string(text: str, *, is_json: bool = False, config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _native().solve_str(text, is_json=is_json, config=config)


def verify_matpower(path: str | Path, solution: dict[str, Any]) -> dict[str, Any]:
    return _native().verify_file(path, solution)


def certify(path: str | Path, solution: dict[str, Any]) -> dict[str, Any]:
    return _native().certify_file(path, solution)


def screen_n1(path: str | Path, limit: int = 5, config: dict[str, Any] | None = None) -> dict[str, Any]:
    return _native().screen_n1(path, limit=limit, config=config)


def solve_series(
    paths: list[str | Path], *, storages: list[dict[str, Any]] | None = None,
    damped_kolafa: bool = True, config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _native().solve_series(paths, storages=storages, damped_kolafa=damped_kolafa, config=config)
