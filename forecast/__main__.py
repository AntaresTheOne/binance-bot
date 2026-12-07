"""python -m forecast fetch | build | check | study | evaluate | holdout | fit"""

import sys
import warnings

warnings.filterwarnings("ignore")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "fetch":
        from .sources import fetch_all
        fetch_all(sys.argv[2:] or None)
    elif command == "build":
        from .features import build
        data = build()
        print(f"Таблица признаков: {len(data):,} строк, {data.shape[1]} колонок, "
              f"{data['date'].min():%Y-%m-%d} — {data['date'].max():%Y-%m-%d}")
    elif command == "check":
        from .research import leakage_check
        return 0 if leakage_check() else 1
    elif command in ("study", "evaluate", "holdout", "fit"):
        from . import research
        getattr(research, command)()
    elif command == "universe":
        from .research import universe_check
        universe_check()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
