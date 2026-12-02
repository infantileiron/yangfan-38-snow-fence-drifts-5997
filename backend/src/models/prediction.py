from datetime import datetime

from sqlalchemy import JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, utcnow


class PredictionCache(Base):
    """Prediction intervals shared by every threshold tried on the same observations.

    ``key`` is a digest of the measured readings, the candidate coordinates and the
    surface variant (the control surface or one with a fitted transect withdrawn).
    It never includes the drift threshold, so two runs that only differ in their
    threshold reuse the exact same intervals.  Editing any reading or candidate
    coordinate produces a new key; the old rows are left untouched rather than
    being reused.
    """

    __tablename__ = "prediction_cache"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    variant: Mapped[str] = mapped_column(String(200), index=True)
    intervals: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
