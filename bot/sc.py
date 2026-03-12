import argparse
import datetime
import subprocess
from pathlib import Path


def capture(serial: str, out_path: Path):
    result = subprocess.run(
        ["adb", "-s", serial, "exec-out", "screencap", "-p"],
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(result.stderr.decode() or "screencap failed")
    out_path.write_bytes(result.stdout)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Take a screenshot from an ADB device")
    parser.add_argument("serial", nargs="?", default="127.0.0.1:5555", help="ip:port of the instance (default: 127.0.0.1:5555)")
    parser.add_argument("--out", dest="out", default=None, help="output file path (optional)")
    args = parser.parse_args()

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = Path(args.out) if args.out else Path(f"screenshot-{ts}.png")

    try:
        path = capture(args.serial, out_path)
        print(f"Saved screenshot to {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"Failed: {exc}")


if __name__ == "__main__":
    main()
