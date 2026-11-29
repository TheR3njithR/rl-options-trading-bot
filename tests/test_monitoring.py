from __future__ import annotations

import json

from rl_options_bot.monitoring.alerts import AlertSink


def test_alert_writes_file(tmp_path):
    path = tmp_path / "alerts.jsonl"
    sink = AlertSink(path=path, webhook_url="")
    sink.kill_switch(480000, "unit")
    sink.daily_limit(490000, "unit")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["kind"] == "kill_switch"
    assert len(sink.history()) == 2
