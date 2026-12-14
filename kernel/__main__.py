"""CLI entrypoint for launching the headless Yui-Core v2 server."""

from __future__ import annotations

import logging
import uvicorn

from kernel.config import load_config


def main() -> None:
    cfg = load_config()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(
        "kernel.app:app",
        host=cfg.host,
        port=cfg.port,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
