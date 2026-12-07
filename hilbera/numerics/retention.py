"""Bound retained numerical payloads independently of operation workspace."""

from collections import OrderedDict
from threading import RLock
from weakref import ref


class ByteLRU:
    def __init__(self, max_bytes, max_entries, *, weak_keys=False):
        self.weak_keys = weak_keys
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._lock = RLock()
        self.bytes = 0
        self.entries = OrderedDict()

    def _discard(self, key):
        with self._lock:
            previous = self.entries.pop(key, None)
            if previous is not None:
                self.bytes -= previous[1]

    def get(self, key):
        if self.weak_keys:
            key = ref(key)
        with self._lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return entry[0]
            return None

    def put(self, key, value, nbytes, *, owners=()):
        with self._lock:
            if self.weak_keys:
                key = ref(key, self._discard)
            self._discard(key)
            if nbytes <= self.max_bytes and self.max_entries:
                while self.bytes + nbytes > self.max_bytes or len(self.entries) >= self.max_entries:
                    self.bytes -= self.entries.popitem(last=False)[1][1]
                # Composite mathematical keys can outlive their weakly
                # referenced operands. Remove the payload when any operand dies.
                watches = tuple(ref(owner, lambda _, key=key: self._discard(key)) for owner in owners)
                self.entries[key] = value, nbytes, watches
                self.bytes += nbytes
        return value
