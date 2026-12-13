"""Module entrypoint for `python -m medjudge.audit`."""

from __future__ import annotations

from medjudge.audit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
