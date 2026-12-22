"""How many winding pairs does the spiral fit really use with this outer shell?

The fit bins the outer shell per voxel of height, trusts a bin only close to a shell
row, and ignores every winding-model pair elsewhere without saying so.  Run this in
villa/spiral-fitting:

    .venv/bin/python /path/to/wsm-v3-bridge/tools/check_shell_gate.py SHELL_TIFXYZ WINDING_INFERENCE UMBILICUS.json Z0 Z1
"""
import os
import sys

import numpy as np
import torch
from vc_reader import tifxyz

sys.path.insert(0, os.getcwd())
import fit_spiral as fit  # noqa: E402
from config import Config  # noqa: E402
from winding_supervision import load_winding_inference_store  # noqa: E402

shell, store, umbilicus, z0, z1 = *sys.argv[1:4], int(sys.argv[4]), int(sys.argv[5])
centre = fit.json_umbilicus_z_to_yx(umbilicus, coordinate_scale=1.0)
xyz = np.asarray(tifxyz.read(shell).xyz)
points = xyz[(xyz > 0).all(-1)][:, ::-1].copy()


class Shell:
    valid_zyxs = torch.from_numpy(points)


pairs = load_winding_inference_store(store, "cpu", z_range=(z0, z1), z_to_umbilicus_yx=centre)
default = Config().as_dict()
for confidence in (default["shell_min_confidence"], 0.0):
    config = {**default, "shell_min_confidence": confidence}
    margin = config["model_flow_bounds_z_margin"]
    table = fit.ShellPolarMap(Shell, centre, z0 - margin, z1 + margin,
                              config["shell_num_theta_bins"], torch.device("cpu"), config=config)
    for name, sample in (("relative", pairs.sample_relative(200_000, *config["winding_model_relative_pair_delta"])),
                         ("adjacent", pairs.sample_adjacent(200_000))):
        limit, radius, _, valid = table.lookup(sample["points"])
        used = (valid & (radius <= limit)).all(-1).float().mean().item()
        print(f"shell_min_confidence {confidence}: {used:.1%} of {name} pairs used")
