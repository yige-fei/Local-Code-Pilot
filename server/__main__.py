"""Launch the LocalCodePilot web interface on 127.0.0.1 only.

    .venv/bin/python -B -m server            # http://127.0.0.1:8765
    .venv/bin/python -B -m server --port 8800
"""

import argparse
import sys

sys.dont_write_bytecode = True

import uvicorn  # noqa: E402

from .api import DEFAULT_PORT, create_app  # noqa: E402

HOST = "127.0.0.1"  # never configurable: the API must not be reachable from the network


def main() -> None:
    parser = argparse.ArgumentParser(description="LocalCodePilot local web interface")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    app = create_app(port=args.port)
    print(f"LocalCodePilot: http://{HOST}:{args.port}  (chat history: {app.state.store.path})", flush=True)
    uvicorn.run(app, host=HOST, port=args.port, access_log=False, log_level="warning",
                server_header=False)


if __name__ == "__main__":
    main()
