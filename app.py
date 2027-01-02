"""
Customer Churn & CLV Intelligence Platform
Application Server Entry Point
"""

import os
import sys
# pyrefly: ignore [missing-import]
from src.config import DEFAULT_PORT
# pyrefly: ignore [missing-import]
from src.server import run_server


def get_port(argv=None) -> int:
    """Returns port from CLI arg, PORT env var, or DEFAULT_PORT."""
    args = sys.argv if argv is None else argv
    if len(args) > 1:
        return int(args[1])
    return int(os.environ.get("PORT", DEFAULT_PORT))


if __name__ == "__main__":
    run_server(port=get_port())
