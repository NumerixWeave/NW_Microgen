"""Generate or replay both qualification matrices. A failed case fails the run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from nw_microgen.specimens import mapped
from nw_microgen.capabilities import PresetRequest, PROTOCOL

OVERRIDES = {
    "forma03": dict(length=34),
    "ssnv112": dict(length=110),
    "forma08": dict(starter=5.6),
    "forma02": dict(sweep=75),
    "curved-laminate": dict(
        thickness=5.25,
        sections="0,0.5,1",
        layers=2,
        edge_size=1.25,
        arm_a=28.0,
        arm_b=36.0,
        width=24.0,
    ),
    "sslp322": dict(starter=1.35),
    "slit-core": dict(hx=4.2, growth=1.22, elastic_metadata=True),
}


def run(root, replay):
    for key in mapped.bc.RECIPES:
        family = key.split(".")[1]
        for mode, params in [("default", {}), ("override", OVERRIDES[family])]:
            for op in mapped.operations(key):
                dest = root / mode / family / op.split(".")[-1]
                job = PresetRequest(protocol=PROTOCOL, preset=key, operation=op, parameters=params)
                if replay:
                    saved = PresetRequest.model_validate_json((dest / "request.json").read_bytes())
                    assert (
                        saved.parameters
                        == mapped.bc.RECIPES[key][1].model_validate(params).model_dump()
                        and saved.operation == op
                    )
                    with TemporaryDirectory() as tmp:
                        other = Path(tmp) / "copy"
                        mapped.export(saved, other)
                        assert sorted(p.name for p in other.iterdir()) == sorted(
                            p.name for p in dest.iterdir()
                        )
                        for p in other.iterdir():
                            assert p.read_bytes() == (dest / p.name).read_bytes(), p
                else:
                    mapped.export(job, dest)
                print(mode, family, op, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    run(a.root, a.replay)
