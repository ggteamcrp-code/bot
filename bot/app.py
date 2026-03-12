import asyncio
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import subprocess

# --- ADB helpers ---

def adb_cmd(serial: str, args):
    cmd = ["adb", "-s", serial] + args
    return subprocess.run(cmd, capture_output=True)


def adb_connect(serial: str) -> bool:
    result = subprocess.run(["adb", "connect", serial], capture_output=True, text=True)
    return result.returncode == 0


def adb_screencap(serial: str) -> Optional[np.ndarray]:
    try:
        proc = subprocess.run(
            ["adb", "-s", serial, "exec-out", "screencap", "-p"],
            capture_output=True,
            check=True,
        )
        data = proc.stdout
        if not data:
            return None
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except subprocess.CalledProcessError:
        return None


def adb_tap(serial: str, x: int, y: int):
    adb_cmd(serial, ["shell", "input", "tap", str(x), str(y)])


def adb_swipe(serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 150):
    adb_cmd(serial, ["shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)])


# --- Templates & constants ---
TEMPLATE_NAMES = ["play_button.png", "proceed_button.png", "exit_button.png"]
JOYSTICK_BASE = (0.18, 0.75)
JOYSTICK_SWEEP = (0.30, 0.75)
SWIPE_INTERVAL = 5.0


def load_templates(base_dir: Path) -> Dict[str, Optional[np.ndarray]]:
    templates: Dict[str, Optional[np.ndarray]] = {}
    for name in TEMPLATE_NAMES:
        path = base_dir / name
        templates[name] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
    return templates


@dataclass
class InstanceController:
    serial: str
    templates: Dict[str, Optional[np.ndarray]]
    status: str = field(default="idle", init=False)
    running: bool = field(default=False, init=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _last_swipe: float = field(default=0.0, init=False)

    def start(self):
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self.running = True
        self._thread.start()

    def stop(self):
        if not self.running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.running = False
        self.status = "stopped"

    def _run_loop(self):
        self.status = "connecting"
        if not adb_connect(self.serial):
            self.status = "adb connect failed"
            self.running = False
            return
        self.status = "running"

        while not self._stop_event.is_set():
            frame = adb_screencap(self.serial)
            if frame is None:
                self.status = "no frame"
                time.sleep(2)
                continue

            if self._try_click(frame, "proceed_button.png"):
                self.status = "clicked proceed"
                time.sleep(1)
                continue
            if self._try_click(frame, "exit_button.png"):
                self.status = "clicked exit"
                time.sleep(1)
                continue
            if self._try_click(frame, "play_button.png"):
                self.status = "clicked play"
                time.sleep(1)
                continue

            now = time.time()
            if now - self._last_swipe >= SWIPE_INTERVAL:
                h, w, _ = frame.shape
                x1 = int(w * JOYSTICK_BASE[0])
                y1 = int(h * JOYSTICK_BASE[1])
                x2 = int(w * JOYSTICK_SWEEP[0])
                y2 = int(h * JOYSTICK_SWEEP[1])
                adb_swipe(self.serial, x1, y1, x2, y2)
                self._last_swipe = now
                self.status = "swipe"
            else:
                self.status = "running"
            time.sleep(0.8)

        self.status = "stopped"

    def _try_click(self, frame: np.ndarray, template_name: str, threshold: float = 0.85) -> bool:
        template = self.templates.get(template_name)
        if template is None:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < threshold:
            return False
        h, w = template.shape[:2]
        x = int(max_loc[0] + w / 2)
        y = int(max_loc[1] + h / 2)
        adb_tap(self.serial, x, y)
        return True


# --- FastAPI app ---

templates_cache = load_templates(Path(__file__).parent)
controllers: Dict[str, InstanceController] = {}
lock = threading.Lock()

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!doctype html>
<html lang='ru'>
<head>
  <meta charset='utf-8'>
  <title>Brawl Stars Panel</title>
  <style>
    body { font-family: sans-serif; max-width: 720px; margin: 24px auto; }
    table { width: 100%; border-collapse: collapse; }
    td, th { padding: 6px; border-bottom: 1px solid #ddd; }
    input { width: 180px; }
    button { padding: 4px 10px; }
    #rows { margin-top: 12px; }
  </style>
</head>
<body>
  <h2>Панель инстансов</h2>
  <div>
    <input id="serial" value="127.0.0.1:5555" placeholder="ip:port" />
    <button onclick="startInstance()">Play</button>
  </div>
  <table id="rows">
    <thead><tr><th>Serial</th><th>Статус</th><th>Действие</th></tr></thead>
    <tbody id="body"></tbody>
  </table>

<script>
async function startInstance() {
  const serial = document.getElementById('serial').value.trim();
  if (!serial) return alert('Укажите ip:port');
  const res = await fetch('/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({serial})});
  if (!res.ok) alert(await res.text());
  refresh();
}
async function stopInstance(serial) {
  await fetch('/stop', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({serial})});
  refresh();
}
async function refresh() {
  const res = await fetch('/status');
  const data = await res.json();
  const body = document.getElementById('body');
  body.innerHTML = '';
  data.forEach(row => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${row.serial}</td><td>${row.status}</td>`;
    const tdBtn = document.createElement('td');
    const btn = document.createElement('button');
    btn.textContent = row.running ? 'Stop' : 'Play';
    btn.onclick = () => row.running ? stopInstance(row.serial) : startInstanceFromRow(row.serial);
    tdBtn.appendChild(btn);
    tr.appendChild(tdBtn);
    body.appendChild(tr);
  });
}
async function startInstanceFromRow(serial) {
  await fetch('/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({serial})});
  refresh();
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
    """


@app.post("/start")
def start(data: Dict[str, str]):
    serial = data.get("serial", "").strip()
    if not serial:
        raise HTTPException(400, "serial required")
    with lock:
        ctrl = controllers.get(serial)
        if ctrl is None:
            ctrl = InstanceController(serial=serial, templates=templates_cache)
            controllers[serial] = ctrl
        ctrl.start()
    return {"ok": True}


@app.post("/stop")
def stop(data: Dict[str, str]):
    serial = data.get("serial", "").strip()
    with lock:
        ctrl = controllers.get(serial)
        if ctrl:
            ctrl.stop()
    return {"ok": True}


@app.get("/status")
def status():
    rows = []
    with lock:
        for serial, ctrl in controllers.items():
            rows.append({
                "serial": serial,
                "status": ctrl.status,
                "running": ctrl.running,
            })
    return JSONResponse(rows)


# Convenience: run with `python app.py`
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
