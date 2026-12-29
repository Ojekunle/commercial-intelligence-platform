from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class PricingPolicy(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    policy_id: str = "DEFAULT"

    market_id: str | None = None
    channel: str | None = None

    strategy: Literal[
        "match",
        "undercut",
        "premium",
    ] = "match"

    price_adjustment_pct: float = Field(
        default=0,
        ge=0,
        lt=1,
    )

    min_margin_pct: float = Field(
        default=0.15,
        ge=0,
        lt=1,
    )

    max_price_change_pct: float = Field(
        default=0.10,
        gt=0,
        lt=1,
    )

    min_valid_competitors: int = Field(
        default=2,
        ge=1,
    )

    min_stock_quantity: int = Field(
        default=1,
        ge=0,
    )

    requires_approval: Literal[True] = True

    priority: int = 0


class PricingPolicyLoader:

    def __init__(
        self,
        path="configs/pricing/policies.yaml",
    ):

        self.path = Path(path)

        with self.path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.version = str(config["version"])
        self.currency = config["currency"]

        if self.currency != "EUR":
            raise ValueError("Only EUR is supported")

        defaults = config["defaults"]

        self.default_policy = PricingPolicy(
            **defaults
        )

        self.policies = []

        for override in config["policies"]:

            policy = PricingPolicy.model_validate({
                **defaults,
                **override,
            })

            if not policy.market_id or not policy.channel:
                raise ValueError(
                    "Explicit policies require market and channel"
                )

            self.policies.append(policy)

        ids = [
            policy.policy_id
            for policy in self.policies
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate policy IDs")

        keys = [
            (
                policy.market_id,
                policy.channel,
                policy.priority,
            )
            for policy in self.policies
        ]

        if len(keys) != len(set(keys)):
            raise ValueError(
                "Ambiguous policies with equal priority"
            )

    def resolve(
        self,
        market_id: str,
        channel: str,
    ) -> PricingPolicy:

        candidates = [
            policy
            for policy in self.policies
            if policy.market_id == market_id
            and policy.channel == channel
        ]

        if not candidates:
            return self.default_policy

        return max(
            candidates,
            key=lambda policy: policy.priority,
        )