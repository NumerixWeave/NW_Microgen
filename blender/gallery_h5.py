# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Copy the atlas visualization fields from native HDF5 using the worker's h5py."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np


def extract(source, destination):
    with h5py.File(source) as f:
        keys = sorted(k for k in f if k.startswith("sve"))
        group = f[keys[0]]
        ids = group["phase_id"][:]
        fields = {"role_id": ids, "inside": ids != 0}
        # HDF5 phase_id is native role_id; this file carries no material_id.
        shared = dict(
            grid_shape=np.asarray(ids.shape),
            grid_spacing=np.asarray(group.attrs["voxel_spacing_zyx"])[::-1],
            grid_origin=np.zeros(3),
            metadata_json=json.dumps({"units": "mm", "sve_groups": keys}),
        )
        if "combo" in group:
            frac = group["combo/vol_frac"][:]
            fields["minority_total"] = 1 - frac.max(axis=0)
        np.savez_compressed(destination, **shared, **{"field__" + k: v for k, v in fields.items()})
        return keys


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1]), Path(sys.argv[2]))))
