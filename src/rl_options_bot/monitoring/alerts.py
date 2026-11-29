"""Alert sink: always records locally; optionally POSTs to a webhook."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request

from rl_options_bot.monitoring.logging_setup import get_logger

log = get_logger("alerts")


class AlertSink:
    def __init__(self, path: str | Path | None = None, webhook_url: str | None = None):
        self.path = Path(path) if path else None
        self.webhook_url = webhook_url if webhook_url is not None else (os.environ.get("ALERT_WEBHOOK_URL") or "").strip()
        self._history: list[dict[str, Any]] = []

    def emit(self, kind: str, message: str, **payload: Any) -> dict[str, Any]:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "message": message,
            **payload,
        }
        self._history.append(rec)
        log.warning("ALERT %s %s", kind, message)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.webhook_url:
            self._post(rec)
        return rec

    def _post(self, rec: dict) -> None:
        data = json.dumps({"text": f"[{rec['kind']}] {rec['message']}", "record": rec}).encode()
        req = request.Request(self.webhook_url, data=data, headers={"Content-Type": "application/json"})
        try:
            request.urlopen(req, timeout=5).read()
        except Exception as exc:  # noqa: BLE001
            log.error("webhook failed: %s", exc)

    def kill_switch(self, equity: float | None, where: str) -> dict:
        return self.emit("kill_switch", f"Kill switch fired in {where}; equity={equity}", equity=equity, where=where)

    def daily_limit(self, equity: float | None, where: str) -> dict:
        return self.emit("daily_loss_limit", f"Daily loss limit hit in {where}; equity={equity}", equity=equity, where=where)

    def loop_error(self, err: str, where: str) -> dict:
        return self.emit("loop_error", f"Loop error in {where}: {err}", error=err, where=where)

    def heartbeat(self, equity: float | None, step: int) -> dict:
        return self.emit("heartbeat", f"Heartbeat step={step} equity={equity}", equity=equity, step=step)

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)
