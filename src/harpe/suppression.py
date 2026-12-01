"""Dynamic Interaction Fit and Suppression Controls for Harpe.

Allows temporary damping or muting of specific memory or context clusters when dialogue context
or user steering indicates they are stale, distracting, or contradictory, without mutating permanent storage.
"""

from __future__ import annotations

import functools
import re
import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, PrivateAttr

from .models import ContextItem, _detached_copy


@functools.lru_cache(maxsize=512)
def _compile_regex(pattern: str) -> Optional[re.Pattern[str]]:
    """Compile and cache case-insensitive suppression regexes; invalid patterns return None."""
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None


class SuppressionScope(str, Enum):
    """Scope of entity targeting for suppression rules."""
    EXACT_ID = "exact_id"
    CATEGORY = "category"
    KEY_SUBSTRING = "key_substring"
    REGEX = "regex"
    METADATA_TAG = "metadata_tag"


class SuppressionRule(BaseModel):
    """A rule defining conditions under which context items are suppressed or damped."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    scope: SuppressionScope
    target: str = Field(description="Target pattern, category name, key substring, or tag.")
    reason: str = Field(description="Operational rationale for suppression.")
    discount_factor: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Utility multiplier when soft-suppressed (e.g. 0.05 = 95% discount).",
    )
    hard_mute: bool = Field(
        default=False,
        description="If True, completely excludes matching items from context synthesis.",
    )
    expires_at: Optional[float] = Field(
        default=None,
        description="Unix timestamp when rule expires. None = persistent until explicitly revoked.",
    )
    created_at: float = Field(default_factory=time.time)
    _compiled_pattern: Optional[re.Pattern[str]] = PrivateAttr(default=None)
    _compiled_target: Optional[str] = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        if self.scope == SuppressionScope.REGEX:
            self._compiled_target = self.target
            self._compiled_pattern = _compile_regex(self.target)

    def _get_regex(self) -> Optional[re.Pattern[str]]:
        if self._compiled_target != self.target:
            self._compiled_target = self.target
            self._compiled_pattern = _compile_regex(self.target)
        return self._compiled_pattern

    def is_expired(self, now: Optional[float] = None) -> bool:
        """Check if the suppression rule has expired."""
        if self.expires_at is None:
            return False
        current = time.time() if now is None else now
        return current > self.expires_at

    def matches(self, item: ContextItem, now: Optional[float] = None) -> bool:
        """Evaluate if this suppression rule matches a given ContextItem."""
        if self.is_expired(now):
            return False

        if self.scope == SuppressionScope.EXACT_ID:
            return item.id == self.target

        elif self.scope == SuppressionScope.CATEGORY:
            item_cat = item.metadata.get("category", "")
            return str(item_cat).lower() == self.target.lower()

        elif self.scope == SuppressionScope.KEY_SUBSTRING:
            item_key = item.metadata.get("key", item.id)
            return self.target.lower() in str(item_key).lower()

        elif self.scope == SuppressionScope.REGEX:
            pattern = self._get_regex()
            if pattern is None:
                return False
            return bool(pattern.search(item.content))

        elif self.scope == SuppressionScope.METADATA_TAG:
            tags = item.metadata.get("tags", [])
            if isinstance(tags, list):
                return self.target in tags
            return False

        return False


class SuppressionController:
    """Manages dynamic context suppression rules and applies interaction-fit damping."""

    def __init__(self):
        self._rules: Dict[str, SuppressionRule] = {}

    def add_rule(
        self,
        scope: SuppressionScope,
        target: str,
        reason: str,
        discount_factor: float = 0.05,
        hard_mute: bool = False,
        ttl_seconds: Optional[float] = None,
    ) -> SuppressionRule:
        """Register a new suppression rule."""
        expires = (time.time() + ttl_seconds) if ttl_seconds is not None else None
        rule = SuppressionRule(
            scope=scope,
            target=target,
            reason=reason,
            discount_factor=discount_factor,
            hard_mute=hard_mute,
            expires_at=expires,
        )
        self._rules[rule.id] = rule
        return rule

    def revoke_rule(self, rule_id: str) -> bool:
        """Revoke a suppression rule by id."""
        if rule_id in self._rules:
            del self._rules[rule_id]
            return True
        return False

    def list_active_rules(self, now: Optional[float] = None) -> List[SuppressionRule]:
        """Return all active, non-expired suppression rules."""
        current = time.time() if now is None else now
        return [r for r in self._rules.values() if not r.is_expired(current)]

    def evaluate_item(
        self,
        item: ContextItem,
        now: Optional[float] = None,
    ) -> Tuple[bool, float, Optional[str]]:
        """Evaluate an item against every active rule that matches it, so the order rules were added in does not
        change the outcome: a matching hard mute always mutes (factor 0.0); otherwise the strongest soft rule (the
        smallest ``discount_factor``) applies. Among equally strong rules the reason is the one added first.

        Returns:
            (is_suppressed, effective_discount_factor, suppression_reason)
        """
        current = time.time() if now is None else now
        best: Optional[Tuple[float, str]] = None
        for rule in self.list_active_rules(current):
            if rule.matches(item, current):
                factor = 0.0 if rule.hard_mute else rule.discount_factor
                if best is None or factor < best[0]:
                    best = (factor, rule.reason)
        if best is None:
            return False, 1.0, None
        return True, best[0], best[1]

    def filter_and_damp(
        self,
        items: List[ContextItem],
        now: Optional[float] = None,
    ) -> Tuple[List[ContextItem], List[ContextItem]]:
        """Separate hard-muted items and apply utility damping metadata to soft-suppressed items.

        Returns:
            (retained_items, hard_muted_items)
        """
        current = time.time() if now is None else now
        retained: List[ContextItem] = []
        hard_muted: List[ContextItem] = []

        for item in items:
            suppressed, factor, reason = self.evaluate_item(item, current)
            if suppressed:
                if factor == 0.0:
                    hard_muted.append(item)
                else:
                    # Soft damp: attach suppression metadata on a detached copy so caller dicts are never aliased
                    damped_item = _detached_copy(item)
                    damped_item.metadata["suppression_discount"] = factor
                    damped_item.metadata["suppression_reason"] = reason
                    retained.append(damped_item)
            else:
                retained.append(item)

        return retained, hard_muted
