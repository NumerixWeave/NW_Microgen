from pathlib import Path

from nw_microgen import generate_structured_mesh, generate_voxels, load_project
from nw_microgen.io import save_mesh_npz, save_volume_npz, write_vti, write_vtu

spec = load_project(Path(__file__).with_name("v03_elbow.yaml"))
output = Path("outputs/python-api")
output.mkdir(parents=True, exist_ok=True)

volume = generate_voxels(spec)
save_volume_npz(volume, output / "elbow-voxels.npz")
write_vti(volume, output / "elbow-voxels.vti")

mesh = generate_structured_mesh(spec)
save_mesh_npz(mesh, output / "elbow-mesh.npz")
write_vtu(mesh, output / "elbow-mesh.vtu")

print(volume.summary())
print(mesh.summary())
