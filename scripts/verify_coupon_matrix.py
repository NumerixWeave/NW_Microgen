"""Generate both specimen qualification matrices in a fresh directory for VTK readback."""

import argparse
from pathlib import Path

from nw_microgen.capabilities import PROTOCOL, PresetRequest
from nw_microgen.specimens import OPS, RECIPES, export

OVERRIDES = {
    "coupon.dogbone.v2": {"gauge_length": 17.28},
    "coupon.cylinder.v2": {"diameter": 10.8},
    "coupon.sent.v2": {"width": 15.12},
    "coupon.ct.v2": {"notch_depth": 10.8},
    "coupon.dct.v2": {"notch_depth": 10.8},
    "coupon.scs.v2": {"width": 12.96},
}


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    for mode in ("default", "override"):
        for preset in RECIPES:
            for op in OPS:
                changed = mode == "override"
                job = PresetRequest(
                    protocol=PROTOCOL,
                    preset=preset,
                    operation=op,
                    parameters=OVERRIDES[preset] if changed else {},
                    options=dict(layers=4, feature_size=0.7, bulk_size=2.5, arc_intervals=5)
                    if changed
                    else {},
                )
                export(job, root / mode / preset.split(".")[1] / op.split(".")[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
