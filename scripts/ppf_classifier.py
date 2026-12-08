"""Point-pair-feature CAD *classifier*, built on OpenCV's `cv2.ppf_match_3d`.

The job is narrow: given the segmented point cloud SAM2 just handed us, say *which*
CAD model in the library it is. A name -- `test_objv2_ear` -- and nothing else.
FoundationPose then estimates the pose from that CAD, which is its job and it is
much better at it than PPF voting is.

That "and nothing else" is load-bearing, so to be unambiguous about what happens
to the transform PPF produces: a pose hypothesis is computed here, used *only* as
the argument to the verification score below, and then discarded. It is never
returned, never published, never handed to FoundationPose. It has to exist because
there is no way to ask "does this CAD explain this cloud?" without first placing
the CAD somewhere -- but it is scaffolding for the score, not an output.

Why a verification score at all, rather than just taking the model with the most
votes: **vote counts are not comparable across models.** Peak accumulator height
scales with model point count and with how self-similar the surface is. A large
`test_objv2_base` will out-vote a small `test_objv2_ear` almost regardless of which
one is actually in the mask. Votes are therefore used only to rank hypotheses
*within* one model, where the scale is shared and the comparison is meaningful.
Identity is decided by a two-sided normalized score:

    coverage  = |scene points within tau of the posed model| / |scene points|
    explained = |visible model points within tau of a scene point| / |visible model points|
    score     = coverage * explained

Coverage alone lets a big model win by blanketing the segment; explained alone lets
a small model win by hiding inside it. The product punishes both. Both terms are
measured against a second, dense sampling of the CAD (`ModelRecord.verify_cloud`),
not the sparse cloud PPF votes with -- see `PPFParams.verify_spacing` for why that
is a correctness matter and not a refinement. "Within tau" is not a ball either: the
tolerance is tight across the line of sight and loose along it, because that is the
shape of a depth camera's error (`QueryParams.tau_lateral_m`). This is
structurally Birdal & Ilic's Eq. 11 (3DV 2015) with the occlusion discount replaced
by an explicit visibility test, and it is the only number in this module that may
be compared between two different CAD models.

Relationship to the Birdal paper generally: the heavy machinery there -- the
coarse-to-fine depth segmentation of §2.2.2, the pose clustering and quaternion
averaging of §2.2.3 -- exists to turn PPF into a detector. SAM2 already gives us
exactly one object, and we discard the pose, so both are redundant here. What we
keep is the model representation (§2.1), the voting (§2.2.1, inside OpenCV) and the
hypothesis verification (§2.2.4), which is the part that makes the ranking sound.

A note on OpenCV, because it shapes the whole file: `PPF3DDetector` exposes
`trainModel` and `match`, and nothing else. In particular **the trained hashtable
cannot be serialized** -- there is no read/write in the bindings. So the .npz this
module writes is not the hashtable; it is everything expensive and fiddly that
happens *before* training (mesh loading, unit scaling, surface sampling, normals,
extents), and detectors are rebuilt from it at startup in a second or two per
model. Section "Persistence" below says so again where it matters.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

LIBRARY_FORMAT = 3      # 2: adds the dense per-model verification clouds
                        # 3: those clouds at 2mm, which the lateral tolerance needs


class LibraryFormatError(ValueError):
    """The .npz was written by a different LIBRARY_FORMAT. Rebuilding it is the fix."""


# ── Parameters ────────────────────────────────────────────────────────────

@dataclass
class PPFParams:
    """Build-time settings. Persisted into the .npz and restored on load, so that
    changing a default here can never silently invalidate a library on disk."""

    mesh_scale: float = 0.001       # PLY units -> metres. FreeCAD and BOP export mm,
                                    # and fp_server keeps everything in metres.
    n_model_points: int = 600       # target points per model after downsampling.
                                    # This is the cloud PPF *votes* with (and ICP
                                    # polishes with); it is not what gets scored.

    # Spacing, in METRES, of the dense cloud the verification score is measured
    # against. It has to be absolute and well under tau, for the same reason tau is
    # absolute: 600 points on a 220mm plate sit 13mm apart, so with tau=8mm a scene
    # point can lie exactly on the CAD and still have no model point in reach. At
    # the *ground-truth* pose that plate scored 0.76 while a 250x99mm part scored
    # 0.96 -- a handicap that grows with model size, in the one number that is
    # supposed to compare across models. One representative per `verify_spacing`
    # voxel puts a model point within sqrt(3) * spacing of every surface point, so
    # 2mm resolves any tolerance down to about 3.5mm -- which is what the 4mm
    # lateral tolerance (`QueryParams.tau_lateral_m`) needs. `classify` widens the
    # tolerance, and says so, if it is asked for less than the clouds can resolve.
    # The scene is sampled at this same spacing for scoring (`scene_points_from_mask`).
    verify_spacing: float = 0.002

    # OpenCV detector geometry. Both steps are *relative to each model's own
    # diameter* -- that is baked into cv2.ppf_match_3d and cannot be made absolute.
    # It is also the deeper reason vote counts do not compare across models: each
    # model is quantized on its own scale.
    relative_sampling_step: float = 0.04
    relative_distance_step: float = 0.04
    num_angles: int = 30

    def __post_init__(self):
        if not 0 < self.relative_sampling_step < 1:
            raise ValueError("relative_sampling_step must be in (0, 1)")
        if self.verify_spacing <= 0:
            raise ValueError("verify_spacing must be positive")


@dataclass
class QueryParams:
    """Per-request settings. Not persisted -- tune these against live scenes."""

    max_scene_points: int = 2000
    scene_sample_step: float = 1.0 / 5.0    # OpenCV: use every 5th scene point as S_r
    scene_relative_distance: float = 0.04

    n_hypotheses: int = 12          # top-voted poses verified per model. Votes rank
                                    # only within a model; see the module docstring.

    # Inlier radius for the verification score, in METRES, and deliberately not a
    # fraction of the model diameter. tau answers "is this scene point explained by
    # the posed CAD, within sensor noise" -- that is a property of the depth camera,
    # not of the model. Scaling it per-model would hand large models a wider
    # tolerance than small ones and quietly destroy the one property the score is
    # supposed to have, which is comparability across the library. 8mm suits a
    # RealSense at about 0.8m; tighten it for a better sensor or a closer standoff.
    #
    # With `tau_lateral_m` below it, this is the tolerance *along the line of sight*
    # only -- the direction depth noise acts in.
    tau_m: float = 0.008

    # Tolerance *across* the line of sight. A depth camera is far better here than in
    # depth: a pixel at 0.7m is under a millimetre wide, while the depth value on it
    # is off by several. One round tolerance has to be as loose as the worse of the
    # two, and at 8mm a 50mm tube laid in a 62mm tube's segment "fits" (their walls
    # are 6mm apart) -- C1, S3 and RR1 scored within a few hundredths of each other.
    # Shrinking the round tolerance does not help: at 3mm even the right CAD covered
    # only 56% of its own real scene, because the depth error is that large.
    # Shrinking it sideways only makes the *outline* count: on that real frame C1's
    # lead over S3 went from +0.03..+0.06 to a steady +0.08..+0.11.
    #
    # Set it equal to tau_m to get the old round tolerance back.
    tau_lateral_m: float = 0.004

    # After ranking a model's hypotheses, the best few get a point-to-plane polish
    # against the dense cloud before the final score. A lateral tolerance this tight
    # punishes a pose that is merely close; without the polish the right CAD pays
    # for PPF's quantisation while a smaller wrong one hides inside the slack.
    n_refine: int = 4
    refine_iterations: int = 8
    icp_polish: bool = True         # also score an ICP-polished copy of each
                                    # hypothesis and keep whichever scores higher. It
                                    # stops PPF's coarse quantization from showing up
                                    # as a coverage penalty that differs by model. The
                                    # unpolished pose is always scored too, because ICP
                                    # can diverge: on curved parts (cylinders, elbows)
                                    # it slid correct hypotheses to a score of 0, and
                                    # the self-test fell from 37/39 to 22/39.
    icp_iterations: int = 50

    # Extent pre-filter. Nearly free, and on a library of differently-sized parts it
    # usually collapses the candidate set to one or two -- which is what stops added
    # latency from scaling as n_models * (match + verify).
    extent_filter: bool = True
    # The two bounds are deliberately asymmetric, because they are not the same kind
    # of claim. "Scene bigger than CAD" is physically impossible for a partial view
    # -- only depth noise, mask bleed onto the background, and the percentile
    # estimator itself can inflate it, and none of those reach 15%. "Scene smaller
    # than CAD" is routine: occlusion and grazing views shrink the visible extent
    # legitimately, so that side has to stay loose.
    #
    # This is worth getting right rather than setting generously. On the first real
    # frame tested, extent_over=0.30 let a 206mm CAD compete against a 255mm segment
    # -- 24% too small to be possible -- and it won on score, giving the wrong
    # answer. At 0.15 it is rejected outright and the correct model wins by 0.438.
    extent_over: float = 0.15
    extent_under: float = 0.55

    min_margin: float = 0.0         # below this top-to-runner-up gap the result is
                                    # flagged ambiguous (still returned; the caller
                                    # decides). Two thin plates of similar size are
                                    # genuinely indistinguishable from one view, and
                                    # the honest signal for that is a small margin.


# ── Model preparation ─────────────────────────────────────────────────────

# A part a robot picks up is somewhere between a centimetre and a metre across.
# Outside that range, after scaling, the export units were almost certainly not what
# `mesh_scale` assumed.
PLAUSIBLE_DIAMETER_M = (0.01, 1.5)


def load_mesh(path: str, mesh_scale: float) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force='mesh')
    if mesh_scale != 1.0:
        mesh.apply_scale(mesh_scale)
    return mesh


def check_scale(name: str, mesh: trimesh.Trimesh, mesh_scale: float) -> Optional[str]:
    """Warn when a mesh's size makes no physical sense after scaling.

    `mesh_scale` is applied uniformly to every model in the library, but FreeCAD's
    export unit is a per-document setting -- one part exported in metres, or in
    centimetres, drops into an otherwise-millimetre library at 1000x or 10x the
    right size. That used to be merely wrong; now that the extent pre-filter rejects
    candidates on size, a mis-scaled model is silently unclassifiable: it is either
    thrown out of every scene it appears in, or it swallows scenes it has no
    business matching.

    The symptom is hard to read backwards from a bad classification, so we check it
    at index time, where the fix is obvious.
    """
    diameter = float(np.linalg.norm(mesh.extents))
    lo, hi = PLAUSIBLE_DIAMETER_M
    if lo <= diameter <= hi:
        return None
    # What scale *would* have been sensible, rounded to a familiar unit factor.
    raw = diameter / mesh_scale if mesh_scale else diameter
    suggestion = min([1.0, 0.01, 0.001], key=lambda s: abs(np.log(max(raw * s, 1e-9) / 0.15)))
    unit = {1.0: 'metres', 0.01: 'centimetres', 0.001: 'millimetres'}[suggestion]
    msg = (f"'{name}' is {diameter*1000:.1f}mm across after MESH_SCALE={mesh_scale} "
           f"-- outside the plausible {lo*1000:.0f}-{hi*1000:.0f}mm range. The file is "
           f"probably in {unit} (MESH_SCALE={suggestion}), not what was assumed. "
           f"The extent pre-filter compares physical size, so this model will not "
           f"classify correctly until the scale is right.")
    logging.warning(msg)
    return msg


def sample_model_cloud(mesh: trimesh.Trimesh, n_target: int,
                       seed: int = 0) -> np.ndarray:
    """Mesh -> the Nx6 (x,y,z,nx,ny,nz) float32 array OpenCV wants.

    We cannot use `cv2.ppf_match_3d.loadPLYSimple` here. These CAD files are
    FreeCAD boxes with eight vertices and no normals; loading them verbatim gives
    OpenCV eight unoriented points and there is nothing to match. The surface has to
    be sampled first.

    Sampling is uniform-by-area, then thinned by keeping one representative per
    voxel, with the voxel size bisected until the count lands near n_target. Keeping
    a *representative* rather than a per-voxel average is deliberate: averaging
    positions across a box edge rounds the corner off, and averaging normals across
    it produces a 45-degree normal belonging to no face at all. Every point returned
    sits exactly on the surface and carries its own face's normal -- which is why
    none of the MLS normal smoothing in the paper's §2.1.2 is needed. That exists to
    clean up scans; a CAD mesh already knows its normals exactly.
    """
    rng = np.random.default_rng(seed)
    pts, face_idx = trimesh.sample.sample_surface(mesh, max(60_000, n_target * 60),
                                                  seed=int(seed))
    pts = np.asarray(pts, dtype=np.float64)
    nrm = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    span = float(np.linalg.norm(mesh.extents))
    lo, hi, keep = span * 1e-3, span, None
    for _ in range(40):
        vox = np.sqrt(lo * hi)
        idx = np.floor((pts - pts.min(0)) / vox).astype(np.int64)
        _, first = np.unique(idx, axis=0, return_index=True)
        keep = first
        if len(first) > n_target * 1.1:
            lo = vox
        elif len(first) < n_target * 0.9:
            hi = vox
        else:
            break
        if hi / lo < 1.001:
            break
    keep = np.sort(keep)
    if len(keep) > n_target:
        keep = np.sort(rng.choice(keep, n_target, replace=False))
    return np.hstack([pts[keep], nrm[keep]]).astype(np.float32)


def sample_verify_cloud(mesh: trimesh.Trimesh, spacing: float, seed: int = 0) -> np.ndarray:
    """Mesh -> a dense Nx6 cloud with one point per `spacing`-sized voxel of surface.

    Same recipe as `sample_model_cloud` -- area-uniform samples, one representative
    kept per voxel, each carrying its own face's normal -- but the voxel is given
    rather than searched for, because here it is the spacing that has to be right and
    the point count that is allowed to float. A 220mm plate comes out at roughly
    fifteen thousand points; that costs a few milliseconds per hypothesis to score.
    """
    # ~30 samples per occupied voxel, so that no voxel the surface really passes
    # through is left empty by chance.
    n_raw = int(np.clip(30.0 * mesh.area / spacing ** 2, 60_000, 3_000_000))
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_raw, seed=int(seed))
    pts = np.asarray(pts, dtype=np.float64)
    idx = np.floor((pts - pts.min(0)) / spacing).astype(np.int64)
    _, first = np.unique(np.ravel_multi_index(idx.T, idx.max(0) + 1), return_index=True)
    keep = np.sort(first)
    nrm = np.asarray(mesh.face_normals[face_idx[keep]], dtype=np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.hstack([pts[keep], nrm]).astype(np.float32)


def cloud_diameter(pts: np.ndarray, n_sub: int = 1200, percentile: float = 99.5,
                   rng=None) -> float:
    """Robust diameter. The 99.5th percentile rather than the max, because one depth
    flyer would otherwise set the extent and swing the pre-filter."""
    if len(pts) < 2:
        return 0.0
    rng = rng or np.random.default_rng(0)
    if len(pts) > n_sub:
        pts = pts[rng.choice(len(pts), n_sub, replace=False)]
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return float(np.percentile(d[np.triu_indices(len(pts), 1)], percentile))


# ── The library ───────────────────────────────────────────────────────────

@dataclass
class ModelRecord:
    name: str                       # "test_objv2_ear" -- the stem, and what we report
    filename: str                   # "test_objv2_ear.ply"
    cloud: np.ndarray               # (P,6) float32, metres, in the CAD's own frame.
                                    # Sparse: what PPF votes with and ICP polishes.
    verify_cloud: np.ndarray        # (Q,6) float32, same frame, one point every
                                    # PPFParams.verify_spacing. What is scored.
    diameter: float                 # metres, max pairwise vertex distance
    extents: np.ndarray             # (3,) AABB extents, metres
    n_faces: int = 0
    # Per-model detector override. Thin curved parts (a 270-degree ring, say) need a
    # finer sampling step than a machined block; ppf_selftest.py is how you find out
    # which ones, and this is where you record the answer.
    sampling_step: Optional[float] = None
    # Set when the mesh's size looked implausible for the configured MESH_SCALE.
    # Not persisted -- it is re-derived on every index, and its whole job is to be
    # loud at the moment the model enters the library.
    scale_warning: Optional[str] = None
    detector: object = field(default=None, repr=False)
    train_sec: Optional[float] = None   # how long trainModel() took, for reporting

    def step(self, params: PPFParams) -> float:
        return self.sampling_step or params.relative_sampling_step

    def rank_cloud(self, max_points: int = 3000) -> np.ndarray:
        """A thinned view of `verify_cloud`, for ranking this model's own hypotheses.

        Ranking only has to order poses of one CAD against each other, so it can be
        coarse; the comparison *between* CADs is always made on the full cloud.
        """
        return self.verify_cloud[::max(1, len(self.verify_cloud) // max_points)]


class PPFLibrary:
    def __init__(self, params: Optional[PPFParams] = None):
        self.params = params or PPFParams()
        self.models: List[ModelRecord] = []

    @property
    def names(self) -> List[str]:
        return [m.name for m in self.models]

    def get(self, name: str) -> Optional[ModelRecord]:
        return next((m for m in self.models if m.name == name), None)

    def scale_outliers(self, factor: float = 5.0) -> List[Tuple[str, str]]:
        """Models whose size is wildly out of line with the rest of the library.

        `check_scale` catches the 1000x case -- a part exported in metres into a
        millimetre library -- because the result is implausible on its own. It cannot
        catch a 10x case: a 25mm part is a perfectly reasonable object in isolation,
        so nothing about it alone looks wrong.

        What does look wrong is a 25mm part sitting in a library where everything
        else is 100-360mm. That is the realistic failure -- FreeCAD's export unit is
        a per-document setting, so a single file drifts, not the whole set. Comparing
        against the library median catches it; the cost is that a library which is
        *genuinely* that diverse will produce a false positive, which is why this
        warns rather than refuses.

        The check nobody can automate is the one worth doing anyway:
        build_ppf_library.py prints every model's extents in millimetres, and you
        know what your parts actually measure.
        """
        sized = [m for m in self.models if m.diameter > 0]
        if len(sized) < 3:
            return []
        median = float(np.median([m.diameter for m in sized]))
        out = []
        for m in sized:
            ratio = m.diameter / median
            if ratio > factor or ratio < 1.0 / factor:
                out.append((m.name, (
                    f"'{m.name}' is {m.diameter*1000:.1f}mm across, {ratio:.2g}x the "
                    f"library median of {median*1000:.0f}mm. If that is not its real "
                    f"size, it was exported in different units from the rest.")))
        return out

    # --- construction ----------------------------------------------------

    def index_ply(self, path: str, sampling_step: Optional[float] = None) -> ModelRecord:
        p = self.params
        name = os.path.splitext(os.path.basename(path))[0]
        mesh = load_mesh(path, p.mesh_scale)
        scale_warning = check_scale(name, mesh, p.mesh_scale)
        cloud = sample_model_cloud(mesh, p.n_model_points)
        verify_cloud = sample_verify_cloud(mesh, p.verify_spacing)
        rec = ModelRecord(
            name=name, filename=os.path.basename(path), cloud=cloud,
            verify_cloud=verify_cloud,
            diameter=cloud_diameter(np.asarray(mesh.vertices)),
            extents=np.asarray(mesh.extents, dtype=np.float64),
            n_faces=len(mesh.faces), sampling_step=sampling_step,
            scale_warning=scale_warning)
        logging.info(f"  {name}: {len(cloud)} pts (+{len(verify_cloud)} to verify), "
                     f"diam={rec.diameter*1000:.0f}mm, "
                     f"extents={np.round(rec.extents*1000, 1).tolist()}mm")
        return rec

    @classmethod
    def build(cls, ply_paths: Sequence[str],
              params: Optional[PPFParams] = None) -> "PPFLibrary":
        lib = cls(params)
        logging.info(f"indexing {len(ply_paths)} CAD file(s)")
        for path in ply_paths:
            try:
                lib.models.append(lib.index_ply(path))
            except Exception as exc:      # one unreadable PLY must not sink the library
                logging.error(f"  {os.path.basename(path)}: FAILED to index ({exc})")
        return lib

    def add_model(self, path: str, sampling_step: Optional[float] = None,
                  train: bool = True, replace: bool = True) -> ModelRecord:
        """Index one new CAD file into the library.

        This is the hook for CAD that shows up at runtime -- a part composed from two
        existing models and exported as a new .ply, for instance. Nothing about the
        rest of the library is touched: each model owns its own detector, so adding
        one is genuinely incremental. The caller is responsible for `save()`ing
        afterwards if the addition should outlive the process.
        """
        name = os.path.splitext(os.path.basename(path))[0]
        existing = next((i for i, m in enumerate(self.models) if m.name == name), None)
        if existing is not None and not replace:
            raise ValueError(f"model '{name}' is already in the library")
        rec = self.index_ply(path, sampling_step=sampling_step)
        if train:
            self._train_one(rec)
        if existing is not None:
            self.models[existing] = rec
        else:
            self.models.append(rec)
        return rec

    # --- training --------------------------------------------------------

    def _train_one(self, rec: ModelRecord) -> None:
        t0 = time.perf_counter()
        det = cv2.ppf_match_3d_PPF3DDetector(
            rec.step(self.params), self.params.relative_distance_step,
            self.params.num_angles)
        det.trainModel(rec.cloud)
        rec.detector = det
        rec.train_sec = time.perf_counter() - t0
        logging.info(f"  trained {rec.name} ({rec.train_sec:.2f}s)")

    def train(self, names: Optional[Sequence[str]] = None) -> None:
        """Build the OpenCV hashtables. ~1-2s per model, hence `lazy` at the call site.

        This exists as a separate step from `load()` only because it cannot be
        avoided: OpenCV has no way to serialize a trained PPF3DDetector, so the
        hashtable has to be rebuilt in-process every time the server starts.
        """
        todo = [m for m in self.models
                if (names is None or m.name in names) and m.detector is None]
        if not todo:
            return
        logging.info(f"training {len(todo)} PPF detector(s)")
        for rec in todo:
            self._train_one(rec)

    # --- persistence -----------------------------------------------------

    def save(self, path: str) -> None:
        """Write the library to a .npz.

        To be explicit about what is and is not in this file: it holds the *sampled
        oriented point clouds* (the sparse one PPF votes with and the dense one the
        score is measured against) and their metadata, not the PPF hashtable. OpenCV
        cannot serialize a trained detector. What the file saves you is the slow and
        version-sensitive half of the offline stage -- mesh loading, unit scaling,
        surface sampling, normal assignment, extent measurement -- and it guarantees
        every process that loads it sees byte-identical model clouds. Training still
        runs at startup.
        """
        if not self.models:
            raise ValueError("refusing to save an empty library")
        counts = [len(m.cloud) for m in self.models]
        verify_counts = [len(m.verify_cloud) for m in self.models]
        np.savez_compressed(
            path,
            format=np.int64(LIBRARY_FORMAT),
            params=json.dumps(asdict(self.params)),
            names=np.array([m.name for m in self.models]),
            filenames=np.array([m.filename for m in self.models]),
            clouds=np.concatenate([m.cloud for m in self.models]),
            offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            verify_clouds=np.concatenate([m.verify_cloud for m in self.models]),
            verify_offsets=np.concatenate([[0], np.cumsum(verify_counts)]).astype(np.int64),
            diameters=np.array([m.diameter for m in self.models]),
            extents=np.array([m.extents for m in self.models]).reshape(-1, 3),
            n_faces=np.array([m.n_faces for m in self.models]),
            sampling_steps=np.array([m.sampling_step if m.sampling_step else np.nan
                                     for m in self.models]),
        )
        logging.info(f"saved PPF library -> {path} "
                     f"({len(self.models)} models, {os.path.getsize(path)/1e6:.1f} MB)")

    @classmethod
    def load(cls, path: str, train: bool = True) -> "PPFLibrary":
        z = np.load(path, allow_pickle=False)
        fmt = int(z['format']) if 'format' in z else 0
        if fmt != LIBRARY_FORMAT:
            raise LibraryFormatError(
                f"{path} is a format-{fmt} PPF library; this code writes "
                f"format {LIBRARY_FORMAT}. Rebuild it with build_ppf_library.py.")
        # Stored params win over the dataclass defaults: the detector must be built
        # exactly the way the clouds were sampled, whatever the defaults are today.
        lib = cls(PPFParams(**json.loads(str(z['params']))))
        off, voff = z['offsets'], z['verify_offsets']
        for i, name in enumerate(z['names']):
            step = float(z['sampling_steps'][i])
            lib.models.append(ModelRecord(
                name=str(name), filename=str(z['filenames'][i]),
                cloud=z['clouds'][int(off[i]):int(off[i + 1])],
                verify_cloud=z['verify_clouds'][int(voff[i]):int(voff[i + 1])],
                diameter=float(z['diameters'][i]), extents=z['extents'][i],
                n_faces=int(z['n_faces'][i]),
                sampling_step=None if np.isnan(step) else step))
        logging.info(f"loaded PPF library {path}: {lib.names}")
        if train:
            lib.train()
        return lib

    # --- classification --------------------------------------------------

    def classify(self, scene_pts: np.ndarray, scene_nrm: np.ndarray,
                 K: Optional[np.ndarray] = None,
                 q: Optional[QueryParams] = None, seed: int = 0,
                 verify_pts: Optional[np.ndarray] = None) -> Dict:
        """Rank every model against one segmented cloud.

        `scene_pts` / `scene_nrm` is the oriented cloud PPF votes with; it is thinned
        to `q.max_scene_points` here. `verify_pts` is the cloud the score is measured
        against, and wants to be as dense as the model's (`scene_points_from_mask`).
        Left out, every point of `scene_pts` as passed in is used.

        Returns a report dict. The whole score table is always in it, not just the
        winner: the runner-up margin is the number worth watching during bring-up,
        and carrying it costs nothing.
        """
        q = q or QueryParams()
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        if verify_pts is None:
            verify_pts = scene_pts

        if not self.models:
            return {'ok': False, 'message': 'the PPF library is empty', 'scores': {}}
        if len(scene_pts) < 20:
            return {'ok': False, 'scores': {},
                    'message': f'only {len(scene_pts)} scene points survived masking'}

        if len(scene_pts) > q.max_scene_points:
            sel = np.sort(rng.choice(len(scene_pts), q.max_scene_points, replace=False))
            scene_pts, scene_nrm = scene_pts[sel], scene_nrm[sel]
        scene = np.hstack([scene_pts, scene_nrm]).astype(np.float32)
        scene_tree = cKDTree(scene_pts)
        scene_diam = cloud_diameter(scene_pts, rng=rng)
        tol = _Tolerance(np.asarray(verify_pts, dtype=np.float64), q.tau_m,
                         q.tau_lateral_m, self.params.verify_spacing)
        t_prep = time.perf_counter()

        # --- extent pre-filter -------------------------------------------
        rejected: Dict[str, str] = {}
        candidates = list(self.models)
        if q.extent_filter:
            kept = []
            for m in candidates:
                if m.diameter <= 0:
                    kept.append(m)
                    continue
                ratio = scene_diam / m.diameter
                if ratio > 1.0 + q.extent_over:
                    rejected[m.name] = (f"scene {scene_diam*1000:.0f}mm exceeds CAD "
                                        f"{m.diameter*1000:.0f}mm by {(ratio-1)*100:.0f}%")
                elif ratio < 1.0 - q.extent_under:
                    rejected[m.name] = (f"scene {scene_diam*1000:.0f}mm is only "
                                        f"{ratio*100:.0f}% of CAD {m.diameter*1000:.0f}mm")
                else:
                    kept.append(m)
            # Never return nothing on the strength of a heuristic. If the filter
            # rejected everything the depth is probably bad, and a full scored
            # ranking is far more diagnostic than an empty result.
            if kept:
                candidates = kept
            else:
                logging.warning("extent pre-filter rejected every model; ignoring it")
                rejected = {}
        t_filter = time.perf_counter()

        # Normally a no-op: the server trains every model at startup.
        self.train([m.name for m in candidates])
        t_train = time.perf_counter()

        # --- match + verify ----------------------------------------------
        icp = cv2.ppf_match_3d_ICP(q.icp_iterations, 0.01, 2.5, 8) if q.icp_polish else None
        results = []
        for m in candidates:
            results.append(self._score_model(m, scene, scene_pts, scene_tree, tol, K, icp, q))
        for m in self.models:
            if m.name in rejected:
                results.append({'name': m.name, 'score': 0.0, 'coverage': 0.0,
                                'explained': 0.0, 'votes': 0.0, 'visible_points': 0,
                                'diameter_mm': round(m.diameter * 1000, 1),
                                'match_sec': 0.0, 'verify_sec': 0.0, 'elapsed_sec': 0.0,
                                'rejected': rejected[m.name]})
        results.sort(key=lambda r: r['score'], reverse=True)
        t_end = time.perf_counter()

        top = results[0]
        runner_up = results[1]['score'] if len(results) > 1 else 0.0
        margin = top['score'] - runner_up
        model = self.get(top['name'])
        return {
            'ok': top['score'] > 0.0,
            'object_name': top['name'] if top['score'] > 0 else None,
            'object_file': model.filename if (model and top['score'] > 0) else None,
            'score': round(top['score'], 4),
            'margin': round(margin, 4),
            'ambiguous': bool(margin < q.min_margin),
            'runner_up': results[1]['name'] if len(results) > 1 else None,
            'scores': {r['name']: round(r['score'], 4) for r in results},
            'detail': {r['name']: r for r in results},
            'rejected': rejected,
            'scene_points': int(len(scene_pts)),
            'verify_points': int(len(tol.scene)),
            'scene_diameter_mm': round(scene_diam * 1000, 1),
            # The tolerance actually applied; wider than asked when the clouds could
            # not resolve it (see _Tolerance).
            'tau_depth_mm': round(tol.tau_depth * 1000, 2),
            'tau_lateral_mm': round(tol.tau_lateral * 1000, 2),
            'elapsed_sec': round(t_end - t0, 2),
            # Where the time went. `per_model` is match (OpenCV voting) + verify
            # (ICP, ranking, polish and the coverage*explained score) for each CAD that
            # survived the extent pre-filter; rejected CADs cost nothing and read 0.
            'timing': {
                'scene_prep_sec': round(t_prep - t0, 4),
                'extent_filter_sec': round(t_filter - t_prep, 4),
                'lazy_train_sec': round(t_train - t_filter, 4),
                'match_verify_sec': round(t_end - t_train, 4),
                'per_model': {r['name']: {'match_sec': r['match_sec'],
                                          'verify_sec': r['verify_sec'],
                                          'elapsed_sec': r['elapsed_sec']}
                              for r in results},
            },
        }

    def _score_model(self, m: ModelRecord, scene: np.ndarray, scene_pts: np.ndarray,
                     scene_tree: cKDTree, tol: "_Tolerance", K, icp,
                     q: QueryParams) -> Dict:
        out = {'name': m.name, 'score': 0.0, 'coverage': 0.0, 'explained': 0.0,
               'votes': 0.0, 'visible_points': 0,
               'diameter_mm': round(m.diameter * 1000, 1),
               'match_sec': 0.0, 'verify_sec': 0.0, 'elapsed_sec': 0.0}
        t0 = time.perf_counter()
        try:
            poses = m.detector.match(scene, q.scene_sample_step, q.scene_relative_distance)
        except cv2.error as exc:
            out['error'] = str(exc).splitlines()[-1][:200]
            return out
        finally:
            out['match_sec'] = out['elapsed_sec'] = round(time.perf_counter() - t0, 4)
        if not poses:
            return out

        t1 = time.perf_counter()
        # Two passes. Every hypothesis is ranked cheaply -- round tolerance, thinned
        # model, the sparse scene -- which is enough to order poses of one CAD. Only
        # the best few are then polished and given the real score, on the full clouds
        # with the anisotropic tolerance; that is the number compared across CADs.
        rank_cloud = m.rank_cloud()
        ranked = []
        for p in poses[:q.n_hypotheses]:
            T = np.asarray(p.pose, dtype=np.float64)
            for T in ([T, _icp_refine(icp, m.cloud, T, scene)] if icp is not None else [T]):
                rough = _verification_score(rank_cloud, T, scene_pts, scene_tree, K, q.tau_m)[0]
                ranked.append((rough, T, float(p.numVotes)))
        ranked.sort(key=lambda r: r[0], reverse=True)

        for _, T, votes in ranked[:max(1, q.n_refine)]:
            # The unpolished pose is scored too, for the reason `icp_polish` gives.
            polished = _polish(m.verify_cloud, T, scene_pts, K, q.tau_m, q.refine_iterations)
            for T in (T, polished):
                score, cov, exp, n_vis = _tolerance_score(m.verify_cloud, T, tol, K)
                if score > out['score']:
                    out.update(score=float(score), coverage=float(cov),
                               explained=float(exp), visible_points=int(n_vis),
                               votes=votes)
        out['verify_sec'] = round(time.perf_counter() - t1, 4)
        out['elapsed_sec'] = round(time.perf_counter() - t0, 4)
        return out


# ── Verification (Birdal & Ilic §2.2.4, two-sided form) ───────────────────

def _icp_refine(icp, cloud: np.ndarray, T: np.ndarray, scene: np.ndarray) -> np.ndarray:
    """Polish one hypothesis before scoring it.

    OpenCV's `registerModelToScene` is plain ICP -- it assumes the model is already
    roughly on the scene -- so the model must be transformed by the PPF pose first
    and the returned correction composed on the left. Refining the *unposed* cloud
    (an easy mistake) silently gives you a meaningless residual.

    Every candidate gets exactly the same treatment, so this cannot bias the
    ranking. What it removes is PPF's coarse angular quantization, which would
    otherwise land in the score as a coverage penalty that differs by model. The
    caller scores the unpolished pose as well, because this can also make a pose
    worse (see `QueryParams.icp_polish`).
    """
    posed = np.hstack([cloud[:, :3] @ T[:3, :3].T + T[:3, 3],
                       cloud[:, 3:] @ T[:3, :3].T]).astype(np.float32)
    try:
        _, _, correction = icp.registerModelToScene(posed, scene)
        return np.asarray(correction, dtype=np.float64) @ T
    except cv2.error:
        return T


def _visible_model_points(pts_cam: np.ndarray, nrm_cam: np.ndarray,
                          K: Optional[np.ndarray], tau: float) -> np.ndarray:
    """Which points of the posed model a camera at the origin could actually see.

    Two tests, cheapest first:

      backface culling   n . (c - p) > 0 with the camera at the origin. Exact for the
                         convex plates and blocks that dominate this library.
      coarse z-buffer    bin the projection into cells about tau wide at the object's
                         depth, keep only points within tau of the nearest surface in
                         their cell. This is what catches self-occlusion on a
                         non-convex part. The cells are deliberately much larger than
                         a pixel: a per-pixel buffer over a cloud sampled every few
                         millimetres would almost never see two points collide, and
                         so would test nothing at all.

    Known limit: a face tilted more than about 70 degrees from the camera spans more
    than tau of depth inside a single cell and so hides its own far edge, strip by
    strip. Below that the kept strips are within tau of everything, and nothing is
    lost. Widening the tolerance by the face's own slope cures the plate and breaks
    the pipes -- the far inner wall of an elbow is steep too, and gets let through --
    which on rendered depth cost more (true-pose scores 0.81-1.00 instead of
    0.97-1.00 across the library) than a grazing face is worth.
    """
    front = np.einsum('ij,ij->i', nrm_cam, -pts_cam) > 0
    z = pts_cam[:, 2]
    front &= z > 1e-6
    if K is None or front.sum() < 8:
        return front

    cell_px = max(1.0, float(K[0, 0]) * tau / max(float(np.median(z[front])), 1e-6))
    u = np.floor((K[0, 0] * pts_cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]) / cell_px)
    v = np.floor((K[1, 1] * pts_cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]) / cell_px)
    idx = np.where(front)[0]
    # Number only the occupied cells. Indexing a dense grid over the bounding range
    # breaks on a bad hypothesis: a point at z ~ 1e-6 projects to u ~ 1e9, and the
    # grid it implies is hundreds of GiB. Each (u, v) is packed into one integer
    # first, because sorting those is several times faster than sorting rows.
    lim = float(2 ** 30)
    key = (np.clip(u[idx], -lim, lim - 1).astype(np.int64) + 2 ** 30) * 2 ** 31 \
        + (np.clip(v[idx], -lim, lim - 1).astype(np.int64) + 2 ** 30)
    _, cell = np.unique(key, return_inverse=True)
    cell = cell.ravel()

    nearest = np.full(int(cell.max()) + 1, np.inf)
    np.minimum.at(nearest, cell, z[idx])
    visible = np.zeros(len(pts_cam), dtype=bool)
    visible[idx] = z[idx] <= nearest[cell] + tau
    return visible


class _Tolerance:
    """The verification scene, warped so that "within tolerance" is "within 1".

    The tolerance is an ellipsoid: `tau_lateral` across the line of sight, `tau_depth`
    along it. Dividing each point's two components by their own tolerance turns that
    ellipsoid into a unit ball, and the score becomes two ordinary nearest-neighbour
    queries in the warped space. One line of sight is used for the whole segment --
    the direction to its centroid; across a hand-sized part at 0.7m the true rays
    differ from it by a few degrees, which moves the ellipsoid's axes by less than
    the tolerances are known to.

    A tolerance tighter than the clouds are sampled cannot be honoured: points lying
    exactly on the right surface would miss each other just for falling between
    samples, and they would miss more often on a large part. So the lateral tolerance
    is widened here to what the model spacing and the scene's own spacing can resolve,
    and the widening is logged -- a sparse scene degrades gracefully toward the old
    round tolerance instead of quietly handicapping large models.
    """

    def __init__(self, scene: np.ndarray, tau_depth: float, tau_lateral: float,
                 model_spacing: float):
        self.scene = scene
        lateral = min(tau_lateral, tau_depth)
        # 90th-percentile distance to the nearest neighbour: how far apart the scene
        # samples really are, whatever produced them.
        probe = scene[:: max(1, len(scene) // 2000)]
        gap = float(np.percentile(cKDTree(scene).query(probe, k=2)[0][:, 1], 90))
        floor = max(np.sqrt(3.0) * model_spacing, 1.5 * gap)
        if floor > lateral * 1.01:
            logging.warning(
                f"lateral tolerance widened from {lateral*1000:.1f}mm to "
                f"{floor*1000:.1f}mm: the clouds cannot resolve less (model spacing "
                f"{model_spacing*1000:.1f}mm, scene spacing ~{gap*1000:.1f}mm)")
            lateral = floor
        self.tau_lateral = lateral
        self.tau_depth = max(tau_depth, lateral)

        v = scene.mean(axis=0)
        v /= max(np.linalg.norm(v), 1e-12)
        along = np.outer(v, v)
        self._warp = (np.eye(3) - along) / self.tau_lateral + along / self.tau_depth
        self.scene_warped = scene @ self._warp
        self.tree = cKDTree(self.scene_warped)

    def warp(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self._warp


def _tolerance_score(cloud: np.ndarray, T: np.ndarray, tol: _Tolerance,
                     K: Optional[np.ndarray]) -> Tuple[float, float, float, int]:
    """score = coverage * explained. The one number comparable between CAD models."""
    P = cloud[:, :3] @ T[:3, :3].T + T[:3, 3]
    N = cloud[:, 3:] @ T[:3, :3].T
    vis = _visible_model_points(P, N, K, tol.tau_depth)
    if vis.sum() < 4:
        return 0.0, 0.0, 0.0, int(vis.sum())
    Pw = tol.warp(P[vis])

    explained = float(np.isfinite(
        tol.tree.query(Pw, distance_upper_bound=1.0, workers=-1)[0]).mean())
    coverage = float(np.isfinite(
        cKDTree(Pw).query(tol.scene_warped, distance_upper_bound=1.0, workers=-1)[0]).mean())
    return coverage * explained, coverage, explained, int(vis.sum())


def _polish(cloud: np.ndarray, T: np.ndarray, scene_pts: np.ndarray,
            K: Optional[np.ndarray], tau: float, iterations: int) -> np.ndarray:
    """Point-to-plane ICP of the scene onto the posed dense cloud. Returns the new pose.

    The scene is the thing moved and the CAD the thing held still, so that the CAD's
    exact normals define the planes and its KD-tree is built once. Moving the scene
    by X is the same as moving the model by X^-1, which is what is returned.

    Point-to-plane says nothing about motion *within* a surface -- a plate sliding in
    its own plane, a tube turning about its own axis -- and noise will happily fill
    that silence: undamped, a round tube spun 5 degrees a step about its axis and was
    gone by the third. So each step is damped (ridge), which holds the directions the
    data does not constrain at zero and barely slows the ones it does.
    """
    if iterations <= 0:
        return T
    P = cloud[:, :3] @ T[:3, :3].T + T[:3, 3]
    N = cloud[:, 3:] @ T[:3, :3].T
    vis = _visible_model_points(P, N, K, tau)
    if vis.sum() < 6:
        return T
    P, N = P[vis], N[vis]
    tree = cKDTree(P)

    X = np.eye(4)
    S = scene_pts.astype(np.float64)
    for _ in range(iterations):
        dist, j = tree.query(S, distance_upper_bound=tau, workers=-1)
        ok = np.isfinite(dist)
        if ok.sum() < 6:
            break
        s, n = S[ok], N[j[ok]]
        residual = np.einsum('ij,ij->i', P[j[ok]] - s, n)
        # Linearised rigid motion about the scene's own centre c, with lever arms in
        # units of the scene's radius rho so that rotation and translation are both
        # lengths of the same order:
        #   ((rho omega) x (s - c) / rho + t) . n = residual
        # Rotating about the camera origin instead looks equivalent and is not: with
        # every point ~0.7m from that origin a small rotation is nearly a pure
        # translation, and the solver returns a huge one cancelled by a huge other.
        c = s.mean(axis=0)
        rho = max(float(np.sqrt(((s - c) ** 2).sum(axis=1).mean())), 1e-6)
        A = np.hstack([np.cross((s - c) / rho, n), n])
        step = np.linalg.solve(A.T @ A + 0.01 * len(s) * np.eye(6), A.T @ residual)
        omega, t = step[:3] / rho, step[3:]
        if not np.isfinite(step).all() or np.linalg.norm(omega) > 0.2 or np.linalg.norm(t) > 3 * tau:
            return T                    # diverging: keep the pose we were given
        R = cv2.Rodrigues(omega)[0]
        dX = np.eye(4)
        dX[:3, :3] = R
        dX[:3, 3] = c - R @ c + t
        S = S @ dX[:3, :3].T + dX[:3, 3]
        X = dX @ X
        if np.abs(step).max() < 2e-5:   # 20 micrometres: converged
            break
    return np.linalg.inv(X) @ T


def _verification_score(cloud: np.ndarray, T: np.ndarray, scene_pts: np.ndarray,
                        scene_tree: cKDTree, K: Optional[np.ndarray], tau: float
                        ) -> Tuple[float, float, float, int]:
    """The same two-sided score with one round tolerance `tau`.

    Used to rank one model's hypotheses against each other before the best few get
    `_tolerance_score`. It is not compared across models.
    """
    P = cloud[:, :3] @ T[:3, :3].T + T[:3, 3]
    N = cloud[:, 3:] @ T[:3, :3].T
    vis = _visible_model_points(P, N, K, tau)
    if vis.sum() < 4:
        return 0.0, 0.0, 0.0, int(vis.sum())
    Pv = P[vis]

    explained = float((scene_tree.query(Pv, workers=-1)[0] < tau).mean())
    coverage = float((cKDTree(Pv).query(scene_pts, workers=-1)[0] < tau).mean())
    return coverage * explained, coverage, explained, int(vis.sum())


# ── Scene preparation ─────────────────────────────────────────────────────

def estimate_normals(query: np.ndarray, source: np.ndarray, radius: float,
                     max_neighbours: int = 64, min_neighbours: int = 6
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Plane-fit normals at `query`, from every `source` point within `radius` metres.

    Returns (normals, ok). Normals point toward a camera at the origin; `ok` is False
    where fewer than `min_neighbours` were in reach, and those normals are meaningless.

    The neighbourhood is a metric radius and not "the k nearest points" on purpose.
    At 0.8m a pixel is under a millimetre wide and the depth image is quantised to
    1mm, so the dozen nearest pixels see either a flat terrace or one quantisation
    step -- a fit over them measures the staircase, not the surface. The radius has to
    be several times the depth noise before the surface wins.

    `source` is first thinned to one centroid per (radius/4) voxel. That bounds the
    neighbour count whatever the standoff -- at 0.3m the same radius holds ten times
    as many raw pixels -- and lets the fit be one batched eigen-decomposition over a
    fixed (N, k) neighbour table instead of a Python loop over ragged lists.
    """
    nrm = np.zeros((len(query), 3))
    ok = np.zeros(len(query), dtype=bool)
    if len(query) == 0 or len(source) < min_neighbours:
        return nrm, ok

    idx = np.floor((source - source.min(0)) / (radius / 4.0)).astype(np.int64)
    _, inv, count = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    cent = np.stack([np.bincount(inv, source[:, i]) for i in range(3)], axis=1) / count[:, None]
    k = min(max_neighbours, len(cent))
    if k < min_neighbours:
        return nrm, ok

    dist, nb_idx = cKDTree(cent).query(query, k=k, distance_upper_bound=radius, workers=-1)
    # Slots past the radius come back as index len(cent); point them at a dummy row
    # and give them zero weight.
    w = np.isfinite(dist).astype(np.float64)
    nb = np.vstack([cent, np.zeros(3)])[nb_idx]
    n_nb = w.sum(axis=1)
    mean = (nb * w[..., None]).sum(axis=1) / np.maximum(n_nb, 1.0)[:, None]
    diff = (nb - mean[:, None, :]) * w[..., None]
    cov = np.einsum('nki,nkj->nij', diff, diff)
    nrm = np.linalg.eigh(cov)[1][:, :, 0]       # eigenvalues ascend: column 0 is the normal
    nrm[np.einsum('ij,ij->i', nrm, query) > 0] *= -1
    return nrm, n_nb >= min_neighbours


def _erode_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    mask = mask.astype(bool)
    if erode_px > 0:
        k = np.ones((2 * erode_px + 1,) * 2, np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), k) > 0
        if eroded.sum() >= 50:          # never erode a small mask out of existence
            mask = eroded
    return mask


def scene_points_from_mask(depth: np.ndarray, K: np.ndarray, mask: np.ndarray,
                           spacing: float, erode_px: int = 2,
                           max_points: int = 40000, seed: int = 0) -> np.ndarray:
    """SAM2 mask + depth -> the dense cloud the verification score is measured against.

    The same eroded mask as `scene_cloud_from_mask`, but thinned only to `spacing`
    (pass the library's `verify_spacing`) rather than to 2000 points, and without
    normals -- scoring does not use the scene's. The 2000-point cloud is the right
    size for PPF voting and too sparse to score against: on a 220mm plate its points
    sit 5mm apart, wider than the lateral tolerance.

    `max_points` only bites on a mask that has swallowed the table; the classifier
    then widens its tolerance to match (see `_Tolerance`).
    """
    mask = _erode_mask(mask, erode_px)
    vs, us = np.nonzero(mask & (depth > 1e-3) & np.isfinite(depth))
    if len(us) == 0:
        return np.zeros((0, 3))
    z = depth[vs, us].astype(np.float64)
    pts = np.stack([(us - K[0, 2]) * z / K[0, 0],
                    (vs - K[1, 2]) * z / K[1, 1], z], axis=1)
    idx = np.floor((pts - pts.min(0)) / spacing).astype(np.int64)
    _, first = np.unique(np.ravel_multi_index(idx.T, idx.max(0) + 1), return_index=True)
    pts = pts[np.sort(first)]
    if len(pts) > max_points:
        pts = pts[np.sort(np.random.default_rng(seed).choice(len(pts), max_points, replace=False))]
    return pts


def scene_cloud_from_mask(depth: np.ndarray, K: np.ndarray, mask: np.ndarray,
                          max_points: int = 2000, voxel: Optional[float] = None,
                          erode_px: int = 2, normal_dilate_px: int = 4,
                          normal_radius: float = 0.015,
                          seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """SAM2 mask + depth -> the small clean oriented cloud the classifier queries with.

    Three details here matter more than the projection itself:

    * **The mask is eroded first.** Depth pixels straddling the silhouette mix the
      object with whatever is behind it, and those mixed points form a skirt of
      invented geometry that drags every verification score down -- unevenly, since
      it hurts thin parts most.

    * **Normals are plane fits over `normal_radius` metres, drawing neighbours from a
      dilated crop.** PPF is built entirely out of normals, so this is not cosmetic.
      The radius is what makes them usable on real depth (see `estimate_normals`):
      on a real steel plate at 0.78m the previous 12-nearest-pixel fit was a median
      20 degrees off the plate's plane, with three normals in four outside their 12
      degree PPF angle bin; 15mm halves that. Larger is not simply better -- by 20mm
      the fit starts smoothing across the creases of the finer parts (SP3's margin
      fell from 0.47 to 0.14 on rendered depth). The dilation is so a point at the
      edge of the eroded mask still has neighbours on both sides.

    * **Normals are flipped toward the camera**, matching the outward-facing face
      normals of the CAD models. The angle features are sign-sensitive; a flipped
      scene normal lands the pair in a different bucket entirely.
    """
    mask = _erode_mask(mask, erode_px)
    wide = mask
    if normal_dilate_px > 0:
        k = np.ones((2 * normal_dilate_px + 1,) * 2, np.uint8)
        wide = cv2.dilate(mask.astype(np.uint8), k) > 0

    valid = wide & (depth > 1e-3) & np.isfinite(depth)
    vs, us = np.nonzero(valid)
    if len(us) < 20:
        return np.zeros((0, 3)), np.zeros((0, 3))
    z = depth[vs, us].astype(np.float64)
    wide_pts = np.stack([(us - K[0, 2]) * z / K[0, 0],
                         (vs - K[1, 2]) * z / K[1, 1], z], axis=1)
    inner = mask[vs, us]
    if inner.sum() < 20:
        return np.zeros((0, 3)), np.zeros((0, 3))
    pts = wide_pts[inner]

    if voxel is None:
        voxel = max(cloud_diameter(pts) / 60.0, 0.0015)
    idx = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    _, first = np.unique(idx, axis=0, return_index=True)
    pts = pts[first]
    if len(pts) > max_points:
        sel = np.sort(np.random.default_rng(seed).choice(len(pts), max_points, replace=False))
        pts = pts[sel]

    # Normals only for the points that survived thinning, but fitted to the full
    # dilated crop: every pixel in reach gets a say, not just the representatives.
    nrm, ok = estimate_normals(pts, wide_pts, normal_radius)
    return pts[ok], nrm[ok]


def find_ply_files(directory: str) -> List[str]:
    """Every .ply in a directory, sorted. The offline stage's input."""
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if f.lower().endswith('.ply'))
