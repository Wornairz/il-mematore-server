"""Pictures sent to the server ahead of the tool call, through a one-time link.

Kept in memory for a short while, never written to disk. It is the way in for clients that have the user's file but
cannot pass it to a tool, like Claude: they upload it from their code sandbox and then pass the id to the tool.
"""
import secrets
import threading
import time

TTL = 30 * 60
MAX_LINKS = 100
MAX_TOTAL = 200 * 1024 * 1024

_lock = threading.Lock()
_links = {}   # token -> (when it was made, the picture or None while it is awaited)


def _clean():
    now = time.monotonic()
    for token in [t for t, (made, _) in _links.items() if now - made > TTL]:
        del _links[token]
    # Too many: forget the oldest ones.
    while len(_links) > MAX_LINKS or sum(len(d or b"") for _, d in _links.values()) > MAX_TOTAL:
        del _links[next(iter(_links))]


def new_link():
    token = secrets.token_urlsafe(16)
    with _lock:
        _links[token] = time.monotonic(), None
        _clean()
    return token


def awaited(token):
    with _lock:
        _clean()
        return token in _links and _links[token][1] is None


def put(token, data):
    """False if the link does not exist, is expired or was already used."""
    with _lock:
        _clean()
        if token not in _links or _links[token][1] is not None:
            return False
        _links[token] = _links[token][0], bytes(data)
        _clean()
    return True


def get(token):
    """The picture, or None."""
    with _lock:
        _clean()
        return _links.get(token, (0, None))[1]
