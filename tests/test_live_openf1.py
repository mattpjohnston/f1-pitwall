"""Tests for live OpenF1 session status, auth handling, incremental normalizer, and scenarios."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
from litestar.testing import TestClient

from f1_core.ingest.openf1_live import (
    IncrementalRaceNormalizer,
    OpenF1AuthManager,
    OpenF1LiveClient,
)
from f1_core.ingest.schemas import (
    RawDriverPayload,
    RawLapPayload,
    RawPitPayload,
    RawRaceControlPayload,
    RawStintPayload,
    RawWeatherPayload,
)
from f1_core.server.app import create_app


def _mock_transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_live_status_auth_required_during_active_session() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Session in progress"})

    client = OpenF1LiveClient(
        auth=OpenF1AuthManager(username="", password="", static_token=""),
        transport=_mock_transport(handler),
    )
    status = asyncio.run(client.get_live_status(bypass_cache=True))
    assert status.state == "live_auth_required"
    assert not status.openf1_authenticated


def test_live_status_active_session_detected() -> None:
    now = datetime(2026, 6, 14, 13, 30, 0, tzinfo=UTC)

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "session_key": 10555,
                    "meeting_key": 1300,
                    "session_name": "Race",
                    "session_type": "Race",
                    "circuit_short_name": "Montreal",
                    "country_name": "Canada",
                    "location": "Montreal",
                    "year": 2026,
                    "date_start": "2026-06-14T13:00:00+00:00",
                    "date_end": "2026-06-14T15:00:00+00:00",
                }
            ],
        )

    demo_token = "openf1-demo-credential"  # noqa: S105
    client = OpenF1LiveClient(
        auth=OpenF1AuthManager(static_token=demo_token),
        transport=_mock_transport(handler),
    )
    status = asyncio.run(client.get_live_status(now_utc=now, bypass_cache=True))
    assert status.state == "live_active"
    assert status.active_session is not None
    assert status.active_session.circuit == "Montreal"
    assert status.active_session.scheduled_laps == 70


def test_live_status_idle_computes_next_session() -> None:
    now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("session_key") == "latest":
            return httpx.Response(
                200,
                json=[
                    {
                        "session_key": 10400,
                        "session_name": "Race",
                        "session_type": "Race",
                        "circuit_short_name": "Jeddah",
                        "country_name": "Saudi Arabia",
                        "year": 2026,
                        "date_start": "2026-04-19T17:00:00+00:00",
                        "date_end": "2026-04-19T19:00:00+00:00",
                    }
                ],
            )
        return httpx.Response(
            200,
            json=[
                {
                    "session_key": 10410,
                    "session_name": "Race",
                    "session_type": "Race",
                    "circuit_short_name": "Miami",
                    "country_name": "USA",
                    "year": 2026,
                    "date_start": "2026-05-03T20:00:00+00:00",
                    "date_end": "2026-05-03T22:00:00+00:00",
                }
            ],
        )

    client = OpenF1LiveClient(
        auth=OpenF1AuthManager(username="", password="", static_token=""),
        transport=_mock_transport(handler),
    )
    status = asyncio.run(client.get_live_status(now_utc=now, bypass_cache=True))
    assert status.state == "idle"
    assert status.next_session is not None
    assert status.next_session.circuit == "Miami"


def test_incremental_normalizer_deduplicates_and_orders_causally() -> None:
    norm = IncrementalRaceNormalizer()
    norm.ingest_drivers(
        [RawDriverPayload(driver_number=81, name_acronym="PIA", team_name="McLaren")]
    )
    norm.ingest_stints(
        [RawStintPayload(driver_number=81, stint_number=1, lap_start=1, compound="SOFT")]
    )
    t1 = datetime(2026, 4, 13, 15, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 4, 13, 15, 11, 35, tzinfo=UTC)

    batch = norm.ingest_batch(
        laps=[
            RawLapPayload(driver_number=81, lap_number=2, date_start=t1, lap_duration=95.0),
            RawLapPayload(driver_number=81, lap_number=2, date_start=t1, lap_duration=95.0),
        ],
        pits=[RawPitPayload(driver_number=81, lap_number=2, date=t2, lane_duration=22.4)],
        race_control=[
            RawRaceControlPayload(
                date=t1,
                lap_number=2,
                category="SafetyCar",
                flag="YELLOW",
                message="SAFETY CAR DEPLOYED",
            )
        ],
        weather=[
            RawWeatherPayload(date=t1, track_temperature=33.5, air_temperature=25.0, rainfall=0)
        ],
    )
    # 1 weather + 1 race_control + 1 unique lap + 1 pit = 4 events in causal timestamp order
    assert len(batch) == 4
    assert [ev.event_ts for ev in batch] == sorted(ev.event_ts for ev in batch)
    assert norm.max_lap == 2


def test_server_live_status_and_scenario_endpoints() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline test")

    live_client = OpenF1LiveClient(
        auth=OpenF1AuthManager(username="", password="", static_token=""),
        transport=_mock_transport(handler),
    )
    app = create_app(live_client=live_client)
    case_path = Path(__file__).resolve().parents[1] / "web/public/bundles/case_2025_sakhir.json"
    case_data = json.loads(case_path.read_text(encoding="utf-8"))

    with TestClient(app=app) as client:
        st_resp = client.get("/api/live/status")
        assert st_resp.status_code == 200
        assert st_resp.json()["state"] == "offline"

        sc_resp = client.post(
            "/api/live/scenario",
            json={
                "trigger": "sc_now",
                "grid": case_data["sim_grid"],
                "ego_driver_number": case_data["target_driver_number"],
                "next_compound": "HARD",
                "n_rollouts": 60,
            },
        )
        assert sc_resp.status_code == 200
        body = sc_resp.json()
        assert body["trigger"] == "sc_now"
        assert body["regret_curve"] is not None
        assert body["call_stamp"]

        pr_resp = client.get("/api/practice/2025_sakhir")
        assert pr_resp.status_code == 200
        pr_body = pr_resp.json()
        assert pr_body["session_name"] == "Practice 2"
        assert len(pr_body["standings"]) >= 18
        assert len(pr_body["long_runs"]) >= 5
        assert len(pr_body["timeline"]) >= 5
