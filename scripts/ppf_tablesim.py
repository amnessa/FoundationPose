#!/usr/bin/env python3
"""Table-top simulation of the PPF classifier, on rendered depth images.

    python scripts/ppf_tablesim.py
    python scripts/ppf_tablesim.py --cad-dir Data/Input --cad-dir /path/to/new_parts
    python scripts/ppf_tablesim.py --only C1 --only RR1 --only S3 --views 4

Where `ppf_selftest.py` hands the classifier points sampled straight off the CAD,
this renders what the camera would actually deliver: each part is stood and laid on
a table, ray-cast into a 1280x720 depth image from above at an angle, given
sensor-like noise and 1mm quantisation, masked, and pushed through the same
mask -> cloud -> classify path the server uses. The truth is known, so the output is
a confusion table.

Its main use is *before* adding parts. Point `--cad-dir` at the new .ply files as
well as the existing ones and the library is built in memory from all of them --
nothing on disk is touched -- so you find out which newcomers the classifier cannot
tell from what is already there while it is still cheap to do something about it.

What it does not model: SAM2's mask errors, reflections off bare steel, clutter
touching the part. The noise amplitudes were measured on one real frame of a steel
plate at 0.75m. Treat a confusion here as real, and a clean result as necessary
rather than sufficient.
"""

import argparse
import logging
import os
import sys

import cv2
import numpy as np
import open3d as o3d
import trimesh

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, 'scripts'))

from ppf_classifier import (  # noqa: E402
    PPFLibrary,
    PPFParams,
    QueryParams,
    find_ply_files,
    load_mesh,
    scene_cloud_from_mask,
    scene_points_from_mask,
)

DEFAULT_CAD_DIR = os.path.join(CODE_DIR, "Data", "Input")
WIDTH, HEIGHT = 1280, 720
K = np.array([[919.5, 0, 650.9], [0, 918.9, 350.6], [0, 0, 1]])   # the lab's RealSense

# Depth error as three bands of spatial frequency, in millimetres (sigma in pixels,
# amplitude). Measured on the residual of a plane fit to a steel plate at 0.75m.
NOISE_BANDS_MM = ((0, 0.5), (3, 1.5), (10, 2.0))


def resting_orientations(mesh: trimesh.Trimesh):
    """Each CAD axis pointed down in turn, minus the ones that would topple.

    A tube gets "standing on its end" and "lying on its side"; a plate gets only
    "flat", because a plate balanced on its 5mm edge is not a view worth testing.
    """
    out = []
    for axis in range(3):
        down = np.zeros(3)
        down[axis] = 1.0
        R = trimesh.geometry.align_vectors(down, [0, 0, -1])
        ext = np.abs(R[:3, :3] @ np.diag(mesh.extents)).sum(axis=1)
        if ext[2] / max(min(ext[0], ext[1]), 1e-9) <= 4.0:
            out.append((axis, R))
    return out


def place_on_table(mesh: trimesh.Trimesh, R: np.ndarray, yaw: float) -> np.ndarray:
    """CAD frame -> world, resting on z=0 and centred over the origin."""
    T = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]) @ R
    V = mesh.vertices @ T[:3, :3].T
    T[:3, 3] = [-(V[:, 0].min() + V[:, 0].max()) / 2, -(V[:, 1].min() + V[:, 1].max()) / 2,
                -V[:, 2].min()]
    return T


def camera_pose(tilt_deg: float, azimuth_deg: float, offset_xy, height: float) -> np.ndarray:
    """World -> camera, for a camera looking down at the table from `height` metres,
    tilted `tilt_deg` off vertical, with the part `offset_xy` off the optical axis."""
    t, a = np.radians(tilt_deg), np.radians(azimuth_deg)
    forward = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])
    right = np.cross(forward, [0, 0, 1.0])
    right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-6 else np.array([1.0, 0, 0])
    Rwc = np.stack([right, np.cross(forward, right), forward], axis=1)
    position = np.array([offset_xy[0], offset_xy[1], 0.04]) - forward * height
    T = np.eye(4)
    T[:3, :3] = Rwc.T
    T[:3, 3] = -Rwc.T @ position
    return T


def _band_noise(rng, shape, sigma_px, amplitude):
    n = rng.normal(0, 1, shape)
    if sigma_px > 0:
        n = cv2.GaussianBlur(n, (0, 0), sigma_px)
    return n / n.std() * amplitude


def render_depth(mesh: trimesh.Trimesh, T_cam_obj: np.ndarray, T_cam_world: np.ndarray,
                 rng, noise_scale: float = 1.0):
    """Noisy depth image (metres) of the part on its table, and the part's exact mask."""
    V = mesh.vertices @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
    table = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0.0]])
    table = table @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)),
                        o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    scene.add_triangles(o3d.core.Tensor(table.astype(np.float32)),
                        o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K), o3d.core.Tensor(np.eye(4)), WIDTH, HEIGHT)
    hit = scene.cast_rays(rays)
    # The pinhole rays have unit z, so the hit distance along them *is* the depth.
    depth = hit['t_hit'].numpy().astype(np.float64)
    mask = hit['geometry_ids'].numpy() == 0

    noise = sum(_band_noise(rng, depth.shape, s, a) for s, a in NOISE_BANDS_MM)
    noisy = np.round(depth * 1000.0 + noise_scale * noise) / 1000.0     # 1mm quantisation
    noisy[~np.isfinite(depth)] = 0
    return noisy.astype(np.float32), mask


def table_views(mesh: trimesh.Trimesh, views: int, seed: int, height: float,
                noise_scale: float = 1.0):
    """Yield (label, depth, mask) for `views` random views of each resting orientation."""
    rng = np.random.default_rng(seed)
    for axis, R in resting_orientations(mesh):
        for v in range(views):
            T_world_obj = place_on_table(mesh, R, rng.uniform(0, 2 * np.pi))
            T_cam_world = camera_pose(rng.uniform(5, 35), rng.uniform(0, 360),
                                      rng.uniform(-0.08, 0.08, 2), height)
            depth, mask = render_depth(mesh, T_cam_world @ T_world_obj, T_cam_world,
                                       rng, noise_scale)
            yield f"{'xyz'[axis]}-down v{v}", depth, mask


def classify_view(lib: PPFLibrary, depth: np.ndarray, mask: np.ndarray,
                  q: QueryParams = None) -> dict:
    """Exactly what fp_server.classify_object does with a mask."""
    pts, nrm = scene_cloud_from_mask(depth, K, mask)
    dense = scene_points_from_mask(depth, K, mask, lib.params.verify_spacing)
    return lib.classify(pts, nrm, K=K, q=q, verify_pts=dense)


def truth_margin(report: dict, truth: str) -> float:
    """The true model's score minus the best other model's. Negative means a miss."""
    scores = report.get('scores', {})
    return scores.get(truth, 0.0) - max((s for n, s in scores.items() if n != truth), default=0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cad-dir', action='append', default=[],
                    help='directory of .ply files; repeatable (default: Data/Input)')
    ap.add_argument('--only', action='append', default=[],
                    help='test only these models as the truth (the library stays whole)')
    ap.add_argument('--views', type=int, default=2, help='views per resting orientation')
    ap.add_argument('--height', type=float, default=0.72, help='camera distance [m]')
    ap.add_argument('--noise', type=float, default=1.0, help='scale on the depth noise')
    ap.add_argument('--mesh-scale', type=float, default=PPFParams.mesh_scale)
    ap.add_argument('--margin', type=float, default=0.05,
                    help='report views won by less than this as shaky (default: %(default)s)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(message)s')

    paths = [p for d in (args.cad_dir or [DEFAULT_CAD_DIR]) for p in find_ply_files(d)]
    if not paths:
        print("no .ply files found")
        return 1
    lib = PPFLibrary.build(paths, PPFParams(mesh_scale=args.mesh_scale))
    lib.train()
    by_name = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}

    print(f"\n{len(lib.models)} models in the library; camera at {args.height}m, "
          f"noise x{args.noise}\n")
    print(f"{'truth':<20}{'correct':>9}{'mean margin':>13}{'worst':>8}   misses and shaky wins")
    n_ok = n_total = 0
    confusions, shaky = {}, {}
    for m in lib.models:
        if args.only and m.name not in args.only:
            continue
        mesh = load_mesh(by_name[m.name], args.mesh_scale)
        margins, notes = [], []
        for label, depth, mask in table_views(mesh, args.views, args.seed, args.height,
                                              args.noise):
            report = classify_view(lib, depth, mask)
            margin = truth_margin(report, m.name)
            margins.append(margin)
            win = report.get('object_name')
            if win != m.name:
                confusions[(m.name, win)] = confusions.get((m.name, win), 0) + 1
                notes.append(f"{label}: -> {win} ({margin:+.2f})")
            elif margin < args.margin:
                key = (m.name, report.get('runner_up'))
                shaky[key] = shaky.get(key, 0) + 1
                notes.append(f"{label}: only {margin:+.2f} over {report.get('runner_up')}")
        ok = sum(g > 0 for g in margins)
        n_ok += ok
        n_total += len(margins)
        print(f"{m.name:<20}{f'{ok}/{len(margins)}':>9}{np.mean(margins):>+13.3f}"
              f"{min(margins):>+8.2f}   {'; '.join(notes)}", flush=True)

    print(f"\n{n_ok}/{n_total} correct ({100.0 * n_ok / max(n_total, 1):.0f}%)")
    if confusions:
        print("\nMisclassified (truth -> winner, views):")
        for (truth, win), n in sorted(confusions.items(), key=lambda kv: -kv[1]):
            print(f"  {truth:20s} -> {str(win):20s} {n}")
    if shaky:
        print(f"\nCorrect, but by less than {args.margin} (truth vs runner-up, views):")
        for (truth, other), n in sorted(shaky.items(), key=lambda kv: -kv[1]):
            print(f"  {truth:20s} vs {str(other):20s} {n}")
    return 0 if n_ok == n_total else 2


if __name__ == '__main__':
    raise SystemExit(main())
