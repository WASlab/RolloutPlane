from __future__ import annotations

import pytest

from rolloutplane.models import EventType, RolloutEvent
from rolloutplane.registry import SQLiteStore


def _event(
    event_id: str,
    occurred_at_ns: int,
    event_type: EventType = EventType.CUSTOM,
) -> RolloutEvent:
    return RolloutEvent(
        event_id=event_id,
        event_type=event_type,
        occurred_at_ns=occurred_at_ns,
    )


def test_cursor_cannot_be_reused_with_different_filters() -> None:
    with SQLiteStore() as store:
        store.append_events(
            [
                _event("a-1", 100),
                _event("a-2", 200),
                _event("b-1", 300, EventType.POLICY_PUBLISHED),
            ]
        )
        first = store.list_events_page(event_type=EventType.CUSTOM, limit=1)
        assert first.next_cursor is not None
        with pytest.raises(ValueError, match="does not match this query"):
            store.list_events_page(
                event_type=EventType.POLICY_PUBLISHED,
                limit=1,
                cursor=first.next_cursor,
            )


def test_event_pages_hold_an_ingestion_highwater_mark() -> None:
    with SQLiteStore() as store:
        store.append_events(
            [
                _event("original-1", 100),
                _event("original-2", 300),
            ]
        )
        first = store.list_events_page(limit=1)
        assert [item.event_id for item in first.items] == ["original-1"]
        assert first.next_cursor is not None

        # This event has an older event timestamp than original-2 but a newer
        # ingestion identity. It must not leak into an in-progress traversal.
        store.append_events([_event("delayed", 200)])
        second = store.list_events_page(
            limit=10,
            cursor=first.next_cursor,
        )
        assert [item.event_id for item in second.items] == ["original-2"]

        fresh = store.list_events_page(limit=10)
        assert [item.event_id for item in fresh.items] == [
            "original-1",
            "original-2",
            "delayed",
        ]
