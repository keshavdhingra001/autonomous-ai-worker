"""Run the simulated company application:  python -m company_app [--port 8765] [--db var/company.db]"""

import argparse
from pathlib import Path

import uvicorn

from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=Path("var/company.db"))
    args = parser.parse_args()
    # Single worker, no reload: the smallest, most predictable footprint.
    uvicorn.run(create_app(args.db), host=args.host, port=args.port, log_level="warning", workers=1)


if __name__ == "__main__":
    main()
