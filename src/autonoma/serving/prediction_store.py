"""Storage for predictions and delayed true-label ingestion."""

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    create_engine,
    select,
    update,
)

_metadata = MetaData()

predictions = Table(
    "prediction_log",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("record_index", Integer, nullable=False, index=True),
    Column("features", JSON, nullable=False),
    Column("prediction", Integer, nullable=False),
    Column("confidence", Float, nullable=False),
    Column("true_label", Integer, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("label_received_at", DateTime(timezone=True), nullable=True),
)


class PredictionStore:
    """Persist model predictions and ingest true labels."""

    def __init__(self, database_url: str):
        # Explicitly use psycopg2, which is already installed
        # through the project's psycopg2-binary dependency.
        database_url = database_url.replace(
            "postgresql://",
            "postgresql+psycopg2://",
            1,
        )

        self._engine = create_engine(database_url)
        _metadata.create_all(self._engine)

    def log_prediction(
        self,
        record_index: int,
        features: dict,
        prediction: int,
        confidence: float,
    ) -> None:
        """Store a prediction before its true label becomes available."""

        with self._engine.begin() as connection:
            connection.execute(
                predictions.insert().values(
                    record_index=record_index,
                    features=features,
                    prediction=prediction,
                    confidence=confidence,
                    true_label=None,
                    created_at=datetime.now(timezone.utc),
                    label_received_at=None,
                )
            )

    def ingest_label(self, record_index: int, true_label: int) -> bool:
        """Attach a true label to its corresponding prediction."""

        with self._engine.begin() as connection:
            result = connection.execute(
                update(predictions)
                .where(predictions.c.record_index == record_index)
                .where(predictions.c.true_label.is_(None))
                .values(
                    true_label=true_label,
                    label_received_at=datetime.now(timezone.utc),
                )
            )

        return result.rowcount > 0

    def get_prediction(self, record_index: int) -> dict | None:
        """Retrieve a prediction by its record index."""

        with self._engine.connect() as connection:
            result = (
                connection.execute(
                    select(predictions).where(
                        predictions.c.record_index == record_index
                    )
                )
                .mappings()
                .first()
            )

        return dict(result) if result else None

    def close(self) -> None:
        """Dispose of the database connection pool."""

        self._engine.dispose()