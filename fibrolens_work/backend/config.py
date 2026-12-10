"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    ALLOWED_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ]

    DATABASE_PATH: Path = Path(
        os.getenv("DATABASE_PATH", str(BASE_DIR / "fibrolens_backend.db"))
    ).resolve()

    SUITABILITY_MODEL_PATH: Path = Path(
        os.getenv(
            "SUITABILITY_MODEL_PATH",
            str(BASE_DIR / "deployment_models" / "Ultrasound_Suitability_Checker.keras"),
        )
    ).resolve()

    HYBRID_MODEL_PATH: Path = Path(
        os.getenv(
            "HYBRID_MODEL_PATH",
            str(BASE_DIR / "deployment_models" / "Hybrid_UNet_Swin_Final.keras"),
        )
    ).resolve()

    EVALUATION_RESULTS_DIR: Path = Path(
        os.getenv("EVALUATION_RESULTS_DIR", str(BASE_DIR / "evaluation_results"))
    ).resolve()

    SUITABILITY_PREPROCESS_MODE: str = os.getenv("SUITABILITY_PREPROCESS_MODE", "auto")
    HYBRID_PREPROCESS_MODE: str = os.getenv("HYBRID_PREPROCESS_MODE", "auto")

    SUITABILITY_THRESHOLD: float = float(os.getenv("SUITABILITY_THRESHOLD", "0.5"))
    SUITABILITY_POSITIVE_CLASS_INDEX: int = int(
        os.getenv("SUITABILITY_POSITIVE_CLASS_INDEX", "1")
    )

    HYBRID_THRESHOLD: float = float(os.getenv("HYBRID_THRESHOLD", "0.5"))
    HYBRID_FIBROID_CLASS_INDEX: int = int(
        os.getenv("HYBRID_FIBROID_CLASS_INDEX", "1")
    )
    HYBRID_INVERT_BINARY_LABEL: bool = _as_bool(
        os.getenv("HYBRID_INVERT_BINARY_LABEL"), default=False
    )

    GRADCAM_LAYER_NAME: str = os.getenv("GRADCAM_LAYER_NAME", "auto")
    GRADCAM_OVERLAY_ALPHA: float = float(os.getenv("GRADCAM_OVERLAY_ALPHA", "0.42"))

    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
    MAX_UPLOAD_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    STORE_HISTORY_THUMBNAIL: bool = _as_bool(
        os.getenv("STORE_HISTORY_THUMBNAIL"), default=True
    )


settings = Settings()
