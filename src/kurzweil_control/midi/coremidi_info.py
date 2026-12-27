"""Zero-dependency ctypes macOS CoreMIDI endpoint metadata helper."""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass
from typing import Literal

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_MAX_CFSTRING_BUFFER_BYTES = 65536  # 64 KiB cap


@dataclass(frozen=True)
class CoreMidiEndpoint:
    """Metadata for a single macOS CoreMIDI source or destination endpoint."""

    index: int
    direction: Literal["input", "output"]
    name: str
    display_name: str
    model: str
    manufacturer: str
    unique_id: int | None
    offline: bool


class _CoreMidiBindings:
    """Lazy ctypes bindings for CoreMIDI and CoreFoundation on macOS."""

    def __init__(self) -> None:
        self.cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        self.cm = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreMIDI.framework/CoreMIDI"
        )

        # CoreFoundation helpers
        self.cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p

        self.cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
        self.cf.CFStringGetLength.restype = ctypes.c_long

        self.cf.CFStringGetMaximumSizeForEncoding.argtypes = [
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long

        self.cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.cf.CFStringGetCString.restype = ctypes.c_bool

        self.cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cf.CFRelease.restype = None

        # CoreMIDI endpoint enumeration & property queries
        self.cm.MIDIGetNumberOfSources.argtypes = []
        self.cm.MIDIGetNumberOfSources.restype = ctypes.c_size_t

        self.cm.MIDIGetSource.argtypes = [ctypes.c_size_t]
        self.cm.MIDIGetSource.restype = ctypes.c_uint32

        self.cm.MIDIGetNumberOfDestinations.argtypes = []
        self.cm.MIDIGetNumberOfDestinations.restype = ctypes.c_size_t

        self.cm.MIDIGetDestination.argtypes = [ctypes.c_size_t]
        self.cm.MIDIGetDestination.restype = ctypes.c_uint32

        self.cm.MIDIObjectGetStringProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.cm.MIDIObjectGetStringProperty.restype = ctypes.c_int32

        self.cm.MIDIObjectGetIntegerProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.cm.MIDIObjectGetIntegerProperty.restype = ctypes.c_int32

    def _cf_str(self, text: str) -> int:
        ref = self.cf.CFStringCreateWithCString(
            None, text.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8
        )
        return int(ref or 0)

    def _cf_to_py_str(self, cf_ref: int) -> str:
        if not cf_ref:
            return ""
        length = int(self.cf.CFStringGetLength(cf_ref))
        if length <= 0:
            return ""
        max_bytes = int(
            self.cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8)
        )
        if max_bytes < 0:
            return ""
        buf_size = min(max_bytes + 1, _MAX_CFSTRING_BUFFER_BYTES)
        buf = ctypes.create_string_buffer(buf_size)
        ok = self.cf.CFStringGetCString(cf_ref, buf, buf_size, _K_CF_STRING_ENCODING_UTF8)
        if not ok:
            return ""
        return buf.value.decode("utf-8", errors="replace")

    def get_string_property(self, obj: int, prop_name: str) -> str:
        key = self._cf_str(prop_name)
        if not key:
            return ""
        out_ref = ctypes.c_void_p(0)
        try:
            err = self.cm.MIDIObjectGetStringProperty(obj, key, ctypes.byref(out_ref))
            if err != 0 or not out_ref.value:
                return ""
            try:
                return self._cf_to_py_str(int(out_ref.value))
            finally:
                self.cf.CFRelease(out_ref.value)
        finally:
            self.cf.CFRelease(key)

    def get_int_property(self, obj: int, prop_name: str) -> int | None:
        key = self._cf_str(prop_name)
        if not key:
            return None
        out_val = ctypes.c_int32(0)
        try:
            err = self.cm.MIDIObjectGetIntegerProperty(obj, key, ctypes.byref(out_val))
            if err != 0:
                return None
            return int(out_val.value)
        finally:
            self.cf.CFRelease(key)


_BINDINGS: _CoreMidiBindings | None = None
_BINDINGS_LOCK = threading.Lock()


def _get_bindings() -> _CoreMidiBindings | None:
    global _BINDINGS
    if sys.platform != "darwin":
        return None
    if _BINDINGS is None:
        with _BINDINGS_LOCK:
            if _BINDINGS is None:
                try:
                    _BINDINGS = _CoreMidiBindings()
                except OSError:
                    return None
    return _BINDINGS


def list_coremidi_endpoints(
    direction: Literal["input", "output", "all"] = "all",
) -> list[CoreMidiEndpoint]:
    """Return CoreMIDI endpoint metadata on macOS (empty list on other OSes)."""
    bindings = _get_bindings()
    if bindings is None:
        return []

    results: list[CoreMidiEndpoint] = []

    def _collect(
        dir_label: Literal["input", "output"],
        count: int,
        getter: object,
    ) -> None:
        for idx in range(count):
            endpoint = int(getter(idx))  # type: ignore[operator]
            if endpoint == 0:
                continue
            name = bindings.get_string_property(endpoint, "name")
            display_name = bindings.get_string_property(endpoint, "displayName") or name
            model = bindings.get_string_property(endpoint, "model")
            manufacturer = bindings.get_string_property(endpoint, "manufacturer")
            unique_id = bindings.get_int_property(endpoint, "uniqueID")
            offline_val = bindings.get_int_property(endpoint, "offline")
            results.append(
                CoreMidiEndpoint(
                    index=idx,
                    direction=dir_label,
                    name=name,
                    display_name=display_name,
                    model=model,
                    manufacturer=manufacturer,
                    unique_id=unique_id,
                    offline=bool(offline_val),
                )
            )

    if direction in ("input", "all"):
        _collect("input", int(bindings.cm.MIDIGetNumberOfSources()), bindings.cm.MIDIGetSource)
    if direction in ("output", "all"):
        _collect(
            "output",
            int(bindings.cm.MIDIGetNumberOfDestinations()),
            bindings.cm.MIDIGetDestination,
        )
    return results


def find_kurzweil_endpoints(
    direction: Literal["input", "output", "all"] = "all",
) -> list[CoreMidiEndpoint]:
    """Filter CoreMIDI endpoints that match Kurzweil hardware."""
    tokens = ("kurzweil", "pc4", "k2700", "forte", "pc3", "k2600", "k2500", "k2000")
    matched: list[CoreMidiEndpoint] = []
    for ep in list_coremidi_endpoints(direction=direction):
        haystack = " ".join((ep.name, ep.display_name, ep.model, ep.manufacturer)).lower()
        if any(tok in haystack for tok in tokens):
            matched.append(ep)
    return matched
