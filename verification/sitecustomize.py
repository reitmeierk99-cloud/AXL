"""Record attempted internet socket operations from Python tests and child interpreters."""
import json
import os
import sys
import traceback

def guard(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"):
        if event in ("socket.connect", "socket.sendto") and getattr(args[0], "family", None) == 1:
            return
        with open(os.environ["AXL_NETWORK_LOG"], "a", encoding="utf8") as log:
            log.write(json.dumps(dict(event=event, test=os.getenv("AXL_ACTIVE_TEST"),
                                      stack=traceback.format_stack(limit=7))) + "\n")
        raise PermissionError("Network disabled for the AXL verification suite")

_installed = False

def install():
    global _installed
    if not _installed:
        sys.addaudithook(guard)
        _installed = True

if os.getenv("AXL_NETWORK_LOG"):
    install()
