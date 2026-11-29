from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from nw_microgen.cli import app

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[1]


def test_validate_command() -> None:
    result = runner.invoke(app, ["validate", str(ROOT / "examples" / "v01_plain_weave.yaml")])
    assert result.exit_code == 0, result.output
    assert "valid:" in result.output


def test_generate_and_inspect_commands(tmp_path) -> None:
    output = tmp_path / "generated"
    result = runner.invoke(
        app,
        [
            "generate",
            str(ROOT / "examples" / "v01_plain_weave.yaml"),
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((output / "manifest.json").read_text())
    assert "volume" in manifest["summaries"]

    artifact = output / "plain-sic-sic-voxels.npz"
    inspected = runner.invoke(app, ["inspect", str(artifact)])
    assert inspected.exit_code == 0, inspected.output
    assert '"cell_count"' in inspected.output


def test_generate_writes_the_stochastic_manifest_blocks(tmp_path) -> None:
    output = tmp_path / "silicon"
    result = runner.invoke(
        app,
        [
            "generate",
            str(ROOT / "examples" / "v04_silicon_pores.yaml"),
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest) >= {"seeds", "silicon", "pores"}
    assert manifest["silicon"]["pocket_count"] > 0
    assert len(manifest["pores"]["records"]) == manifest["pores"]["count"]

    silicon = manifest["silicon"]
    target = silicon["target_volume_fraction"]
    achieved = silicon["achieved_volume_fraction"]
    assert abs(achieved - target) / target <= silicon["vf_tolerance"]

    names = {item["name"] for item in manifest["checks"]["volume"]}
    assert {"silicon_volume_fraction", "silicon_exclusion_shell", "pore_count"} <= names
    assert all(item["passed"] for family in manifest["checks"].values() for item in family)


def test_generate_exits_3_when_a_silicon_check_fails(tmp_path) -> None:
    """A missed volume-fraction target fails the run rather than shipping quietly."""

    import yaml

    payload = yaml.safe_load((ROOT / "examples" / "v04_silicon_pores.yaml").read_text())
    payload["silicon"]["target_volume_fraction"] = 0.45
    payload["silicon"]["vf_tolerance"] = 0.05
    # Cap the search: the point is that an unreachable target fails the run, not
    # that the saturation hunt is exhaustive about proving it.
    payload["silicon"]["max_pockets"] = 120
    payload["pores"]["enabled"] = False
    config = tmp_path / "unreachable.yaml"
    config.write_text(yaml.safe_dump(payload))

    result = runner.invoke(app, ["generate", str(config), "--output-dir", str(tmp_path / "out")])
    assert result.exit_code == 3, result.output
    assert "silicon_volume_fraction" in result.output


def test_schema_command(tmp_path) -> None:
    destination = tmp_path / "schema.json"
    result = runner.invoke(app, ["schema", str(destination)])
    assert result.exit_code == 0, result.output
    assert destination.exists()


def test_removed_puma_integration_is_not_advertised() -> None:
    import nw_microgen

    for name in ("to_puma_workspace", "from_puma_workspace", "puma_status"):
        assert not hasattr(nw_microgen, name)
    assert runner.invoke(app, ["puma-status"]).exit_code == 2
    result = runner.invoke(app, ["capabilities", "--json"])
    assert result.exit_code == 0, result.output
    assert "adapter.puma" not in {item["id"] for item in json.loads(result.stdout)["inventory"]}
