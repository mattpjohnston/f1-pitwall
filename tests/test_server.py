"""HTTP + WebSocket replay tests for the Litestar StrategyEngine streaming server."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from litestar.testing import TestClient

from f1_core.core.snapshot import RaceSnapshot
from f1_core.server.app import create_app


def _write_synthetic_race_dir(root: Path, *, session_key: int = 99999, n_laps: int = 6) -> None:
    race_dir = root / f"2025_{session_key}_TestCircuit"
    race_dir.mkdir(parents=True, exist_ok=True)
    t0 = datetime(2025, 5, 1, 14, 0, 0, tzinfo=UTC)

    (race_dir / "meta.json").write_text(
        json.dumps(
            {
                "session_key": session_key,
                "year": 2025,
                "circuit": "TestCircuit",
                "date": "2025-05-01",
                "notes": "Synthetic server test fixture",
            }
        ),
        encoding="utf-8",
    )

    drivers = [
        {"driver_number": 1, "name_acronym": "VER", "team_name": "TeamA"},
        {"driver_number": 81, "name_acronym": "PIA", "team_name": "TeamB"},
        {"driver_number": 4, "name_acronym": "NOR", "team_name": "TeamB"},
    ]
    (race_dir / "drivers.json").write_text(json.dumps(drivers), encoding="utf-8")

    stints = [
        {
            "driver_number": d["driver_number"],
            "stint_number": 1,
            "lap_start": 1,
            "compound": "MEDIUM",
            "tyre_age_at_start": 0,
        }
        for d in drivers
    ]
    stints.append(
        {
            "driver_number": 81,
            "stint_number": 2,
            "lap_start": 4,
            "compound": "HARD",
            "tyre_age_at_start": 0,
        }
    )
    (race_dir / "stints.json").write_text(json.dumps(stints), encoding="utf-8")

    laps: list[dict[str, object]] = []
    for lap in range(1, n_laps + 1):
        for idx, d in enumerate(drivers):
            dn = d["driver_number"]
            pit_extra = 21.5 if (dn == 81 and lap == 3) else 0.0
            lap_dur = 90.0 + 0.25 * idx + 0.05 * lap + pit_extra
            start_dt = t0 + timedelta(seconds=(lap - 1) * 90.0 + idx * 0.4)
            laps.append(
                {
                    "driver_number": dn,
                    "lap_number": lap,
                    "date_start": start_dt.isoformat(),
                    "lap_duration": lap_dur,
                    "is_pit_out_lap": bool(dn == 81 and lap == 4),
                    "st_speed": 318.0 + idx,
                }
            )
    (race_dir / "laps.json").write_text(json.dumps(laps), encoding="utf-8")

    pits = [
        {
            "driver_number": 81,
            "lap_number": 3,
            "date": (t0 + timedelta(seconds=3 * 90.0)).isoformat(),
            "lane_duration": 21.5,
            "pit_duration": 21.5,
            "stop_duration": 2.4,
        }
    ]
    (race_dir / "pit.json").write_text(json.dumps(pits), encoding="utf-8")
    (race_dir / "race_control.json").write_text("[]", encoding="utf-8")
    (race_dir / "weather.json").write_text(
        json.dumps(
            [
                {
                    "date": t0.isoformat(),
                    "track_temperature": 33.0,
                    "air_temperature": 24.0,
                    "rainfall": 0,
                    "wind_speed": 2.1,
                }
            ]
        ),
        encoding="utf-8",
    )


def test_http_and_websocket_causal_replay_endpoints(tmp_path: Path) -> None:
    """Litestar HTTP and WebSocket endpoints stream validated causal RaceSnapshots."""
    race_root = tmp_path / "data"
    web_root = tmp_path / "web"
    web_root.mkdir(parents=True)
    (web_root / "index.html").write_text(
        "<!doctype html><html><head><title>f1</title></head><body>ok</body></html>",
        encoding="utf-8",
    )
    (web_root / "app.js").write_text("console.log('ready');\n", encoding="utf-8")
    _write_synthetic_race_dir(race_root, session_key=99999, n_laps=6)

    with TestClient(app=create_app(data_dir=race_root, web_dir=web_root)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["cached_races"] == 1

        races = client.get("/api/races")
        assert races.status_code == 200
        assert len(races.json()) == 1
        assert races.json()[0]["session_key"] == 99999

        snap_resp = client.get("/api/replay/99999/lap/5")
        assert snap_resp.status_code == 200
        snap = RaceSnapshot.model_validate(snap_resp.json())
        assert snap.leader_lap == 5
        assert len(snap.cars) == 3

        assert client.get("/api/replay/77777/lap/2").status_code == 404
        assert client.get("/api/replay/99999/lap/0").status_code == 400

        frames: list[RaceSnapshot] = []
        with client.websocket_connect("/ws/replay/99999?start_lap=2&max_laps=3&delay_ms=0") as ws:
            for _ in range(3):
                payload = ws.receive_json()
                frames.append(RaceSnapshot.model_validate(payload))
        assert [f.leader_lap for f in frames] == [2, 3, 4]

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert '<meta name="f1-pitwall-live-server" content="true" />' in index_resp.text

        asset_resp = client.get("/app.js")
        assert asset_resp.status_code == 200
        assert "ready" in asset_resp.text

        assert client.get("/../secret.txt").status_code == 404
