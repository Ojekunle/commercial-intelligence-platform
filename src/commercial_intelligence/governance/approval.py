import json
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from commercial_intelligence.pricing.engine import (
    PricingRecommendation,
)


class PricingApprovalService:
    """Persistent human approval and audit workflow."""

    def __init__(
        self,
        database_path="artifacts/governance/approvals.db",
    ):

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    @staticmethod
    def timestamp() -> str:

        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def connection(self):

        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        try:

            with connection:
                yield connection

        finally:

            connection.close()

    def initialize(self):

        with self.connection() as connection:

            connection.executescript("""
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    market_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    recommendation_json TEXT NOT NULL,
                    policy_documents_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN (
                            'pending',
                            'approved',
                            'rejected'
                        )
                    ),
                    requested_by TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    reviewed_by TEXT,
                    reviewed_at TEXT,
                    review_reason TEXT
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    approval_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    FOREIGN KEY (approval_id)
                        REFERENCES approvals(approval_id)
                );

                CREATE INDEX IF NOT EXISTS idx_approval_status
                ON approvals(status);

                CREATE INDEX IF NOT EXISTS idx_audit_approval
                ON audit_events(approval_id);
            """)

    def record_event(
        self,
        connection,
        approval_id: str,
        event_type: str,
        actor: str,
        details: dict,
    ):

        connection.execute(
            """
            INSERT INTO audit_events (
                event_id,
                approval_id,
                event_type,
                actor,
                timestamp,
                details_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                approval_id,
                event_type,
                actor,
                self.timestamp(),
                json.dumps(details),
            ),
        )

    def submit(
        self,
        recommendation: PricingRecommendation,
        requested_by: str,
        policy_document_ids: list[str],
    ) -> dict:

        if not requested_by.strip():

            raise ValueError(
                "Requester identity is required"
            )

        if recommendation.status != "recommendation":

            raise ValueError(
                "Only actionable recommendations "
                "can be submitted for approval"
            )

        if recommendation.proposed_price_eur is None:

            raise ValueError(
                "Recommendation has no proposed price"
            )

        if recommendation.requires_approval is not True:

            raise ValueError(
                "Human approval must be required"
            )

        required_policies = {
            "POLICY-001",
            "POLICY-002",
            "POLICY-003",
            "POLICY-004",
        }

        if not required_policies.issubset(
            policy_document_ids
        ):

            raise ValueError(
                "Mandatory policy evidence is missing"
            )

        approval_id = str(uuid4())

        with self.connection() as connection:

            connection.execute(
                """
                INSERT INTO approvals (
                    approval_id,
                    product_id,
                    market_id,
                    channel,
                    recommendation_json,
                    policy_documents_json,
                    status,
                    requested_by,
                    requested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    recommendation.product_id,
                    recommendation.market_id,
                    recommendation.channel,
                    recommendation.model_dump_json(),
                    json.dumps(policy_document_ids),
                    "pending",
                    requested_by.strip(),
                    self.timestamp(),
                ),
            )

            self.record_event(
                connection=connection,
                approval_id=approval_id,
                event_type="recommendation_submitted",
                actor=requested_by.strip(),
                details={
                    "current_price_eur": (
                        recommendation.current_price_eur
                    ),
                    "proposed_price_eur": (
                        recommendation.proposed_price_eur
                    ),
                    "policy_id": recommendation.policy_id,
                    "policy_version": (
                        recommendation.policy_version
                    ),
                    "policy_documents": policy_document_ids,
                },
            )

        return self.get(approval_id)

    def decide(
        self,
        approval_id: str,
        decision: str,
        reviewed_by: str,
        reason: str,
    ) -> dict:

        if decision not in {
            "approved",
            "rejected",
        }:

            raise ValueError(
                "Decision must be approved or rejected"
            )

        if not reviewed_by.strip():

            raise ValueError(
                "Reviewer identity is required"
            )

        if not reason.strip():

            raise ValueError(
                "Review justification is required"
            )

        with self.connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            existing = connection.execute(
                """
                SELECT *
                FROM approvals
                WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()

            if existing is None:

                raise KeyError(
                    f"Unknown approval: {approval_id}"
                )

            if existing["status"] != "pending":

                raise ValueError(
                    "Recommendation has already been reviewed"
                )

            if (
                existing["requested_by"].casefold()
                == reviewed_by.strip().casefold()
            ):

                raise ValueError(
                    "Requester cannot approve or reject "
                    "their own recommendation"
                )

            cursor = connection.execute(
                """
                UPDATE approvals
                SET
                    status = ?,
                    reviewed_by = ?,
                    reviewed_at = ?,
                    review_reason = ?
                WHERE approval_id = ?
                AND status = 'pending'
                """,
                (
                    decision,
                    reviewed_by.strip(),
                    self.timestamp(),
                    reason.strip(),
                    approval_id,
                ),
            )

            if cursor.rowcount != 1:

                raise RuntimeError(
                    "Approval state changed unexpectedly"
                )

            self.record_event(
                connection=connection,
                approval_id=approval_id,
                event_type=f"recommendation_{decision}",
                actor=reviewed_by.strip(),
                details={
                    "reason": reason.strip(),
                    "price_executed": False,
                },
            )

        return self.get(approval_id)

    @staticmethod
    def deserialize(row) -> dict:

        result = dict(row)

        result["recommendation"] = json.loads(
            result.pop("recommendation_json")
        )

        result["policy_document_ids"] = json.loads(
            result.pop("policy_documents_json")
        )

        return result

    def get(self, approval_id: str) -> dict:

        with self.connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM approvals
                WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()

        if row is None:

            raise KeyError(
                f"Unknown approval: {approval_id}"
            )

        return self.deserialize(row)

    def list_approvals(
        self,
        status: str | None = None,
    ) -> list[dict]:

        if status is not None and status not in {
            "pending",
            "approved",
            "rejected",
        }:

            raise ValueError("Invalid approval status")

        with self.connection() as connection:

            if status is None:

                rows = connection.execute(
                    """
                    SELECT *
                    FROM approvals
                    ORDER BY requested_at DESC
                    """
                ).fetchall()

            else:

                rows = connection.execute(
                    """
                    SELECT *
                    FROM approvals
                    WHERE status = ?
                    ORDER BY requested_at DESC
                    """,
                    (status,),
                ).fetchall()

        return [
            self.deserialize(row)
            for row in rows
        ]

    def get_audit_trail(
        self,
        approval_id: str,
    ) -> list[dict]:

        self.get(approval_id)

        with self.connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM audit_events
                WHERE approval_id = ?
                ORDER BY timestamp, rowid
                """,
                (approval_id,),
            ).fetchall()

        events = []

        for row in rows:

            event = dict(row)

            event["details"] = json.loads(
                event.pop("details_json")
            )

            events.append(event)

        return events