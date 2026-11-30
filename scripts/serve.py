"""DentaIA API startup script.

Usage:
    .venv\\Scripts\\python.exe scripts/serve.py [--host HOST] [--port PORT] [--reload]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import uvicorn


def main():
    p = argparse.ArgumentParser(description="DentaIA Kids ML API server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()
    uvicorn.run(
        "dentaia_api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
