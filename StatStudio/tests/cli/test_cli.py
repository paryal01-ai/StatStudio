from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from statstudio.cli import main
from statstudio.core.project import Project


def test_cli_runs_script_without_gui(tmp_path, capsys):
    script = tmp_path / "script.py"
    script.write_text(
        "import pandas as pd\n"
        "_tables['Created'] = DataTable(pd.DataFrame({'a': [1, 2]}), 'Created')\n"
        "print('created', len(_tables['Created']))\n",
        encoding="utf-8",
    )
    project_path = tmp_path / "out.sst"
    assert main(["run", str(script), "--headless", "--save-project", str(project_path)]) == 0
    assert "created 2" in capsys.readouterr().out
    loaded = Project.load(project_path)
    assert loaded.find_table("Created") is not None


def test_cli_returns_nonzero_for_script_error(tmp_path, capsys):
    script = tmp_path / "broken.py"
    script.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    assert main(["run", str(script), "--headless"]) == 1
    assert "boom" in capsys.readouterr().out


def test_module_entrypoint_runs_headless(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("print('module ok')\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run(
        [sys.executable, "-m", "statstudio", "run", str(script), "--headless"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0
    assert "module ok" in result.stdout


def test_cli_replay_requires_trust(tmp_path, capsys):
    import pandas as pd

    from statstudio.core.table import DataTable

    project = Project(name="Replay")
    project.add_table(DataTable(pd.DataFrame({"x": [1.0, 2.0]}), "T"))
    path = project.save(tmp_path / "untrusted.sst")
    assert main(["replay", str(path), "--headless"]) == 2
    assert "--trust" in capsys.readouterr().err


def test_cli_replays_project_journal(tmp_path):
    import pandas as pd

    from statstudio.core.table import DataTable

    project = Project(name="Replay")
    project.add_table(DataTable(pd.DataFrame({"x": [1.0, 2.0]}), "T"))
    path = project.save(tmp_path / "replay.sst")
    out = tmp_path / "replayed.sst"
    assert main(["replay", str(path), "--headless", "--trust", "--save-project", str(out)]) == 0
    assert Project.load(out).find_table("T") is not None
