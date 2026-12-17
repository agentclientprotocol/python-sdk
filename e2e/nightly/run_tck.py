"""Run the pinned ACP TCK against a Python agent mode."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from e2e.nightly.tck_agent import CANCEL_PROMPT, MODES
from e2e.nightly.wire_recorder import HERE, PYTHON, check_exit, check_stderr, require

TCK = "git+https://github.com/agentclientprotocol/acp-tck@v0.5.0"


def run(mode: str, output: Path, tck: str = TCK) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Keep launches from earlier runs available without including them in this audit.
    run_dir = Path(mkdtemp(prefix=f"{mode}-", dir=output))
    report = run_dir / "report.json"
    stderr = run_dir / "tck.stderr.log"
    version = mode[1]
    with stderr.open("wb") as diagnostics:
        result = subprocess.run(  # noqa: S603
            [  # noqa: S607
                "uvx",
                "--from",
                tck,
                "acp-tck",
                "--protocol-version",
                version,
                "--timeout",
                "4",
                "--cancel-prompt",
                CANCEL_PROMPT,
                "--report-json",
                str(report),
                "--",
                *PYTHON,
                str(HERE / "tck_agent.py"),
                mode,
                "--stderr-dir",
                str(run_dir),
            ],
            stderr=diagnostics,
            check=False,
        )
    check_stderr(stderr)
    logs = sorted(run_dir.glob("agent-*.stderr.log"))
    require(logs, f"{mode}: no agent stderr logs in {run_dir}")
    for log in logs:
        check_stderr(log, empty=version == "2")
    check_exit(result.returncode, f"{mode} (diagnostics in {run_dir})")
    require(json.loads(report.read_text())["verdict"]["conformant"] is True, f"{report}: expected CONFORMANT")
    print(f"{mode}: CONFORMANT ({len(logs)} agent launches, diagnostics in {run_dir})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tck", default=TCK, help="uvx --from spec for acp-tck")
    args = parser.parse_args()
    run(args.mode, args.output, tck=args.tck)
