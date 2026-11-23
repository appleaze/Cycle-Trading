"""
Safe Streamlit Launcher for Cycles-Trading on Windows (Python 3.11 / OpenSSL 3).
Bypasses corrupted Windows Certificate Store entries by defaulting `ssl.create_default_context`
to `certifi.where()` before Tornado / Streamlit are imported.

Usage:
    & "C:\\Users\\timot\\miniconda3\\envs\\quant\\python.exe" run_app.py
"""

import ssl
import sys

try:
    import certifi

    _orig_create_default_context = ssl.create_default_context

    def _safe_create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH, *, cafile=None, capath=None, cadata=None
    ):
        if cafile is None and capath is None and cadata is None:
            cafile = certifi.where()
        return _orig_create_default_context(
            purpose=purpose, cafile=cafile, capath=capath, cadata=cadata
        )

    ssl.create_default_context = _safe_create_default_context
except Exception:
    pass

from streamlit.web import cli as stcli

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", "app.py"] + sys.argv[1:]
    sys.exit(stcli.main())
