"""Check a Virdim manifest using the benchmark runner's command capture."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import call, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkout", type=Path, help="prepared disposable checkout")
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    checkout = args.checkout.resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    if revision != manifest["revision"]:
        raise SystemExit(f"Unexpected starting revision: {revision}")
    if subprocess.check_output(["git", "diff", "HEAD", "--"], cwd=checkout):
        raise SystemExit("Starting checkout has tracked changes")

    acceptance = manifest["acceptance"]
    destination = checkout / acceptance["target"]
    fixture = args.manifest.parent / acceptance["fixture"]
    if sha(fixture) != acceptance["sha256"]:
        raise SystemExit("Acceptance fixture hash mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fixture_bytes = fixture.read_bytes()
    if destination.exists():
        if destination.read_bytes() != fixture_bytes:
            raise SystemExit("Acceptance target already exists with different content")
    else:
        destination.write_bytes(fixture_bytes)

    code, _, stdout, stderr = call(acceptance["argv"], checkout, 120)
    output = stdout + stderr
    with args.log.open("x") as log:
        log.write(output)
    expected = acceptance["baseline"]
    if code != expected["exit"] or any(
        marker not in output for marker in expected["markers"]
    ):
        raise SystemExit(f"Unexpected baseline result (exit {code}): {args.log}")
    print(f"{manifest['id']}: observed expected baseline failure (exit {code})")


if __name__ == "__main__":
    main()
