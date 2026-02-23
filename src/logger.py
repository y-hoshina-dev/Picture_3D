from __future__ import annotations

import logging


def setup_logger(level: str = "INFO") -> logging.Logger:
    normalized = level.upper()
    logging.basicConfig(
        level=getattr(logging, normalized, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    return logging.getLogger("picture_3d")

