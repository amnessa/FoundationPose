"""FoundationPose pose-initialization server.

Drop-in replacement for the SAM-6D `server.py` this project used to talk to.
The client (see `foundationpose_bridge_node.py`) POSTs the same three files it
always did -- rgb.png, depth.png, camera.json -- and gets back a single 6D pose.

Differences from the SAM-6D server, all of them consequences of what
FoundationPose actually is:

- **It has no detector.** SAM-6D segmented the scene itself (the ISM stage);
  FoundationPose needs to be *told* which pixels are the object. So on each
  request we open the received frame in a window, you click the object, SAM2
  turns the click into a mask, and that mask seeds `est.register()`. Send a
  `mask` file or a `click` field instead to skip the window entirely.

  The `click` field is how the gesture client drives this headlessly:

      click         {"u": 640, "v": 360}  or  [[640,360], [710,300], ...]
      click_labels  optional parallel list, 1 = object, 0 = not-object
                    (absent = all positive). At least one 1 is required --
                    negatives only carve, they cannot start a mask.

  Points are validated against the frame they arrived with, so a client that
  latched a pixel on a differently-sized image is rejected rather than quietly
  segmenting the wrong thing. With `click` set the server never needs DISPLAY,
  so the container can run without X11 forwarding.
- **It does not know which CAD it is looking at, so it works that out first.**
  A PPF classifier (`ppf_classifier.py`) holds a library built from every .ply in
  `CAD_DIR`. Once SAM2 has produced the mask, the masked depth becomes a small
  oriented point cloud, that cloud is matched against every model in the library,
  and the winner *names* the CAD that registration then runs against. The
  classifier returns a name and nothing else -- pose estimation is FoundationPose's
  job, and it starts from scratch on the CAD it is given. Set `PPF_ENABLE=0` to
  skip all of this and pin the server to `MESH_PATH`, which is what it used to do.
- **The model stays resident.** SAM-6D re-ran `demo.sh` (template rendering ->
  segmentation -> pose) as a subprocess on every request. Here the refiner/scorer
  networks and SAM2 are loaded once at startup, and the CAD is swapped in per
  request via `reset_object()` -- the expensive part is the networks, not the mesh,
  so classification does not cost a reload.
- **One object, one pose.** SAM-6D returned a ranked list of detections; this
  returns the single pose of the thing you clicked, as a 4x4 matrix.
- **Metres, not millimetres.** The CAD is scaled to metres on load (BOP-style
  .ply files are mm), so the translation comes back in metres. The client must
  not divide by 1000 anymore.

The SAM-6D artifacts the downstream ICP node reads off disk -- `detection_pem.json`
(init pose) and `detection_ism.npz` (the segmentation mask that crops the scene
cloud) -- are still produced, in SAM-6D's exact format, and still base64'd back to
the client. See `sam6d_style_artifacts()`. That node therefore needs no changes
beyond pointing its `results_dir` at where the new bridge saves them.

Endpoints:

    POST /predict_pose   the whole pipeline: mask -> classify -> register -> pose
    POST /classify       classification only, no registration. Same payload as
                         /predict_pose. This is the endpoint to use during bring-up:
                         it returns the full score table in about a second without
                         spending GPU time on a pose you are only going to look at.
    POST /add_model      upload a .ply, index it into the live library, persist it
    GET  /health         what is loaded, what is in the library
    ws://:5001           live tracking (track_one per streamed frame). Protocol in
                         fp_stream.py, server half in fp_tracking.py, design in
                         realtime_fp.md. Shares the estimator and the GPU with the
                         endpoints above: a /predict_pose pauses tracking, and its
                         pose becomes the tracker's new starting point.

Configuration (all optional, via env vars):

    MESH_PATH        fallback CAD, used when PPF is off or classification fails
                                                      (the first .ply in CAD_DIR)
    MESH_SCALE       multiplied into the mesh on load (0.001 -- i.e. mm -> m)
    PPF_ENABLE       1 to classify, 0 to always use MESH_PATH        (1)
    CAD_DIR          directory scanned for library .ply files (Data/Input)
    PPF_LIBRARY      the library .npz                    (Data/ppf_library.npz)
    PPF_MIN_MARGIN   top-to-runner-up score gap below which the result is flagged
                     ambiguous. 0 means "always accept the winner". Two thin plates
                     of similar size are genuinely indistinguishable from one view;
                     raise this once you have watched real margins, and set
                     PPF_STRICT=1 to refuse rather than guess.        (0.0)
    PPF_TAU          verification tolerance along the line of sight, in metres,
                     i.e. your depth noise                              (0.008)
    PPF_TAU_LATERAL  verification tolerance across the line of sight, in metres.
                     Tight, because the camera is accurate to about a pixel
                     sideways; it is what separates parts that differ only in
                     width (a 50mm tube from a 62mm one). Set it equal to PPF_TAU
                     for one round tolerance.                           (0.004)
    PPF_NORMAL_RADIUS  radius in metres of the plane fit behind each scene normal.
                     Several times the depth noise; too large smooths across the
                     creases of small parts.                          (0.015)
    SYMMETRY_INFO    BOP models_info-style .json with `symmetries_discrete` /
                     `symmetries_continuous` for the object. Strongly recommended
                     for symmetric parts (plates, blocks): without it, registration
                     picks an arbitrary member of the symmetry group and the pose
                     appears to flip between otherwise-identical runs.
    EST_REFINE_ITER  refinement iterations in register()  (5)
    REGISTER_CROP    1 to register on the square around the mask that the networks
                     actually look at (fp_stream.register_roi) instead of the whole
                     frame. A full 1280x720 register needs more than the 8 GB of
                     the laptop's RTX 4060, so docker/run_container.sh sets 1 there.
                     Off by default: equivalence to the full-frame register is not
                     yet verified on a frame with a real part in it.      (0)
    FP_MAX_FACES     CAD meshes with more triangles than this are simplified before
                     FoundationPose renders them (the files, and the PPF library
                     built from them, are untouched). GPU memory in register()
                     grows with triangle count: a 400k-triangle mesh needs about
                     13 GB and runs a 16 GB card out of memory. 0 disables. (20000)
    ZFAR             depth beyond this many metres is discarded (3.0)
    SAM2_CKPT/CFG    SAM2 checkpoint and its matching config
    TIMING_CSV       every request's per-stage timings are appended here, one row
                     per stage (and per CAD for PPF), for reporting. The same table
                     is printed to the terminal and returned as `timings` in the
                     reply.                  (Data/Output/timings.csv)
    PORT             (5000)
    TRACK_ENABLE     1 to serve the live-tracking WebSocket, 0 to skip it   (1)
    TRACK_PORT       its port                                            (5001)
"""

import io
import os
import sys
import csv
import json
import time
import datetime
import base64
import logging
import threading
from contextlib import contextmanager

import cv2
import numpy as np
import trimesh
from flask import Flask, request, jsonify

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

import torch  # noqa: E402
from estimater import (  # noqa: E402
    FoundationPose,
    ScorePredictor,
    PoseRefinePredictor,
    dr,
    set_logging_format,
    set_seed,
)
from Utils import draw_posed_3d_box, draw_xyz_axis, symmetry_tfs_from_info  # noqa: E402

sys.path.insert(0, os.path.join(CODE_DIR, "scripts"))
from ppf_classifier import (  # noqa: E402
    LibraryFormatError,
    PPFLibrary,
    PPFParams,
    QueryParams,
    find_ply_files,
    scene_cloud_from_mask,
    scene_points_from_mask,
)
from fp_tracking import Tracker, TrackingServer, register_cropped, simplify_for_render  # noqa: E402

app = Flask(__name__)

DATA_DIR = os.path.join(CODE_DIR, "Data", "Input")
OUTPUT_DIR = os.path.join(CODE_DIR, "Data", "Output", "foundationpose_results")

MESH_SCALE = float(os.environ.get("MESH_SCALE", "0.001"))
SYMMETRY_INFO = os.environ.get("SYMMETRY_INFO", "")
EST_REFINE_ITER = int(os.environ.get("EST_REFINE_ITER", "5"))
FP_MAX_FACES = int(os.environ.get("FP_MAX_FACES", "20000"))
ZFAR = float(os.environ.get("ZFAR", "3.0"))

PPF_ENABLE = os.environ.get("PPF_ENABLE", "1") not in ("0", "false", "False")
CAD_DIR = os.environ.get("CAD_DIR", DATA_DIR)
# The fallback CAD has no fixed default. Parts come and go from CAD_DIR, and a
# hard-coded filename stops the server starting the day that part is moved out.
MESH_PATH = os.environ.get("MESH_PATH") or next(iter(find_ply_files(CAD_DIR)), "")
PPF_LIBRARY = os.environ.get("PPF_LIBRARY", os.path.join(CODE_DIR, "Data", "ppf_library.npz"))
PPF_MIN_MARGIN = float(os.environ.get("PPF_MIN_MARGIN", "0.0"))
PPF_STRICT = os.environ.get("PPF_STRICT", "0") not in ("0", "false", "False")
PPF_TAU = float(os.environ.get("PPF_TAU", "0.008"))
PPF_TAU_LATERAL = float(os.environ.get("PPF_TAU_LATERAL", "0.004"))
PPF_NORMAL_RADIUS = float(os.environ.get("PPF_NORMAL_RADIUS", "0.015"))

SAM2_CKPT = os.environ.get(
    "SAM2_CKPT", os.path.join(CODE_DIR, "weights", "sam2", "sam2.1_hiera_small.pt"))
SAM2_CFG = os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_s.yaml")

TIMING_CSV = os.environ.get("TIMING_CSV", os.path.join(CODE_DIR, "Data", "Output", "timings.csv"))

PORT = int(os.environ.get("PORT", "5000"))
REGISTER_CROP = os.environ.get("REGISTER_CROP", "0") not in ("0", "false", "False")
TRACK_ENABLE = os.environ.get("TRACK_ENABLE", "1") not in ("0", "false", "False")
TRACK_PORT = int(os.environ.get("TRACK_PORT", "5001"))

# In Docker we run as root on a bind-mounted workspace, so anything we write is
# root-owned on the host and the host user can't overwrite it afterwards.
# run_container.sh passes the host identity in; hand ownership back. (Same trick
# the SAM-6D server used.)
HOST_UID = os.environ.get("HOST_UID")
HOST_GID = os.environ.get("HOST_GID")

# register() is GPU-bound and the click window is modal; two at once makes no
# sense. Reject rather than queue, so a repeatedly-triggering client fails fast.
_lock = threading.Lock()

# Every use of EST (CAD switch, register, track_one) holds this. Unlike `_lock` it
# blocks: the tracking thread waits out a registration instead of failing.
GPU_LOCK = threading.Lock()

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _give_back_ownership(path):
    if not HOST_UID or os.geteuid() != 0:
        return
    try:
        os.chown(path, int(HOST_UID), int(HOST_GID or HOST_UID))
    except OSError as err:
        logging.warning(f"could not chown {path} back to the host user: {err}")


# ── Timing ────────────────────────────────────────────────────────────────

class StageTimer:
    """Wall-clock time of each pipeline stage for one request (or for startup).

    Stages are recorded in order and do not overlap, so they add up to the total
    minus Flask/JSON overhead. `report()` prints them as a table and appends them to
    TIMING_CSV in long format -- one row per stage, plus one row per CAD for PPF --
    which pivots straight into a per-stage / per-CAD table in a spreadsheet.

    GPU work is asynchronous, so each stage synchronizes CUDA before reading the
    clock; otherwise a kernel queued by one stage would be billed to the next.
    """

    _next_id = 1
    FIELDS = ['timestamp', 'request_id', 'endpoint', 'status', 'object_name',
              'stage', 'cad', 'seconds', 'detail']

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.request_id = StageTimer._next_id
        StageTimer._next_id += 1
        self.timestamp = datetime.datetime.now().isoformat(timespec='seconds')
        self.rows = []          # (stage, cad, seconds, detail)
        self.status = 'error'   # flipped by the endpoint on success
        self.object_name = ''
        self._t0 = time.perf_counter()

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @contextmanager
    def stage(self, name, detail=''):
        started = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.add(name, time.perf_counter() - started, detail=detail)

    def add(self, name, seconds, cad='', detail=''):
        self.rows.append((name, cad, float(seconds), detail))

    def add_ppf(self, report):
        """Fold the classifier's own breakdown in: fixed costs, then each CAD."""
        timing = report.get('timing')
        if not timing:
            return
        self.add('ppf: scene prep + extent filter',
                 timing['scene_prep_sec'] + timing['extent_filter_sec'])
        if timing['lazy_train_sec'] > 0.001:
            self.add('ppf: train (lazy)', timing['lazy_train_sec'])
        detail = report.get('detail', {})
        for name, t in timing['per_model'].items():
            d = detail.get(name, {})
            if d.get('rejected'):
                note = f"rejected by extent filter: {d['rejected']}"
            else:
                note = (f"match={t['match_sec']:.3f}s verify={t['verify_sec']:.3f}s "
                        f"score={d.get('score', 0.0):.3f}")
            self.add('ppf: match + verify', t['elapsed_sec'], cad=name, detail=note)

    def total(self):
        return time.perf_counter() - self._t0

    def operator_time(self):
        """Seconds a human spent in the click window. Not compute; report it apart."""
        return sum(sec for st, _, sec, _ in self.rows if st.startswith('operator'))

    def as_dict(self):
        """The JSON form that goes back to the client."""
        total = self.total()
        return {
            'request_id': self.request_id,
            'stages': [{'stage': st, 'cad': cad or None, 'seconds': round(sec, 4),
                        **({'detail': det} if det else {})}
                       for st, cad, sec, det in self.rows],
            'total_sec': round(total, 4),
            'compute_sec': round(total - self.operator_time(), 4),
        }

    def report(self):
        total = self.total()
        title = f"timing {self.endpoint} #{self.request_id}"
        if self.object_name:
            title += f"  object={self.object_name}"
        lines = [f"── {title}  [{self.status}] " + "─" * max(0, 60 - len(title))]
        for stage, cad, sec, det in self.rows:
            label = f"    {cad}" if cad else stage
            note = f"   {det}" if det else ""
            lines.append(f"  {label:<38} {sec:8.3f} s{note}")
        lines.append(f"  {'TOTAL':<38} {total:8.3f} s")
        operator = self.operator_time()
        if operator:
            lines.append(f"  {'TOTAL excl. operator':<38} {total - operator:8.3f} s")
        logging.info("\n" + "\n".join(lines))
        self._append_csv(total, operator)

    def _append_csv(self, total, operator):
        try:
            os.makedirs(os.path.dirname(TIMING_CSV), exist_ok=True)
            new = not os.path.exists(TIMING_CSV)
            with open(TIMING_CSV, 'a', newline='') as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(self.FIELDS)
                base = [self.timestamp, self.request_id, self.endpoint, self.status,
                        self.object_name]
                for stage, cad, sec, det in self.rows:
                    w.writerow(base + [stage, cad, f"{sec:.4f}", det])
                w.writerow(base + ['TOTAL', '', f"{total:.4f}", ''])
                if operator:
                    w.writerow(base + ['TOTAL excl. operator', '',
                                       f"{total - operator:.4f}", ''])
            if new:
                _give_back_ownership(TIMING_CSV)
        except OSError as err:  # timing must never fail a request
            logging.warning(f"could not append to {TIMING_CSV}: {err}")


# ── Model loading (once, at startup) ──────────────────────────────────────

_mesh_cache = {}


def load_cad(path):
    """A CAD mesh in metres, plus the oriented-bounds box the overlay is drawn from.

    Cached because the classifier may pick the same part on request after request,
    and `trimesh.bounds.oriented_bounds` is not free on a 250k-vertex scan.
    """
    if path in _mesh_cache:
        return _mesh_cache[path]
    mesh = simplify_for_render(trimesh.load(path, force='mesh'), FP_MAX_FACES)
    if MESH_SCALE != 1.0:
        mesh.apply_scale(MESH_SCALE)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

    # FoundationPose renders the mesh to compare against the RGB crop. An
    # untextured CAD model is fine -- make_mesh_tensors() falls back to flat gray
    # vertex colours -- registration then leans on geometry/depth, which is the
    # dominant signal anyway. Nothing to do here but let it happen.
    if isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
        tex = "uv texture"
    elif getattr(mesh.visual, 'vertex_colors', None) is not None:
        tex = "vertex colours"
    else:
        tex = "none (flat gray)"
    logging.info(f"loaded CAD {os.path.basename(path)}: extents={mesh.extents.round(4)}m "
                 f"{len(mesh.faces)} faces texture={tex}")
    _mesh_cache[path] = (mesh, to_origin, bbox)
    return _mesh_cache[path]


def load_estimator():
    """One FoundationPose, holding whichever CAD was used last.

    The scorer and refiner networks are the expensive part of construction and they
    are object-agnostic, so swapping CAD between requests is `reset_object()` on
    this one instance rather than a second FoundationPose. That is what makes it
    affordable to let the classifier choose the mesh per request.
    """
    if not os.path.isfile(MESH_PATH):
        raise SystemExit(
            f"no fallback CAD: MESH_PATH={MESH_PATH!r} is not a file. Put a .ply in "
            f"CAD_DIR={CAD_DIR} or set MESH_PATH to one.")
    mesh, _, _ = load_cad(MESH_PATH)
    symmetry_tfs = None
    if SYMMETRY_INFO:
        with open(SYMMETRY_INFO) as fh:
            symmetry_tfs = symmetry_tfs_from_info(json.load(fh))

    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        symmetry_tfs=symmetry_tfs,
        mesh=mesh,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        glctx=dr.RasterizeCudaContext(),
        debug=0,
        debug_dir=os.path.join(CODE_DIR, "debug"),
    )
    est._loaded_cad = MESH_PATH
    logging.info(f"fallback mesh={MESH_PATH} scale={MESH_SCALE} "
                 f"symmetry_tfs={0 if symmetry_tfs is None else len(symmetry_tfs)}")
    return est


def use_cad(path):
    """Point the estimator at a CAD file. Returns (mesh, to_origin, bbox)."""
    mesh, to_origin, bbox = load_cad(path)
    if getattr(EST, '_loaded_cad', None) != path:
        started = time.monotonic()
        EST.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                         mesh=mesh)
        EST._loaded_cad = path
        logging.info(f"switched CAD -> {os.path.basename(path)} "
                     f"({time.monotonic()-started:.2f}s)")
    return mesh, to_origin, bbox


def load_ppf_library():
    """The CAD library, rebuilt from CAD_DIR if the .npz is missing or in an old format.

    A .ply edited after the .npz was written is NOT detected; rebuild by hand.

    Auto-building on a missing .npz is deliberate: the alternative is a server that
    starts fine and then fails on the first live trigger because nobody ran the
    offline step. Note that a rebuild only re-derives the sampled clouds -- OpenCV
    cannot serialize a trained PPF3DDetector, so the hashtables are built in-process
    either way, at roughly a second or two per model.
    """
    if not PPF_ENABLE:
        logging.info("PPF_ENABLE=0: classification off, every request uses MESH_PATH")
        return None
    try:
        why = f"no library at {PPF_LIBRARY}"
        if os.path.exists(PPF_LIBRARY):
            try:
                return PPFLibrary.load(PPF_LIBRARY, train=True)
            except LibraryFormatError as exc:
                # Written by an older version of the classifier. Everything in it is
                # derived from the .ply files, so rebuilding loses nothing.
                why = str(exc)
        paths = find_ply_files(CAD_DIR)
        if not paths:
            logging.warning(f"no .ply files in CAD_DIR={CAD_DIR}; classification off")
            return None
        logging.info(f"{why}; building it from {len(paths)} "
                     f"CAD file(s) in {CAD_DIR}")
        lib = PPFLibrary.build(paths, PPFParams(mesh_scale=MESH_SCALE))
        if not lib.models:
            return None
        lib.save(PPF_LIBRARY)
        _give_back_ownership(PPF_LIBRARY)
        lib.train()
        return lib
    except Exception as exc:  # noqa: BLE001 - a broken library must not stop the server
        logging.exception(f"could not load the PPF library ({exc}); classification off")
        return None


def cad_path_for(name):
    """Library model name -> the .ply on disk that FoundationPose should register."""
    rec = LIBRARY.get(name) if LIBRARY else None
    if rec is None:
        return None
    path = os.path.join(CAD_DIR, rec.filename)
    return path if os.path.exists(path) else None


def classify_object(depth, K, mask, timer=None):
    """Mask + depth -> the name of the CAD to register against.

    Returns (cad_path, report). `report` is the full score table and always goes
    back to the client, winner or not -- the runner-up margin is the number worth
    watching during bring-up, and it costs nothing to carry.

    A pose *is* computed inside the classifier, for each candidate, as the only way
    to ask "does this CAD explain this cloud". It is used to compute the score and
    then dropped on the floor. Nothing downstream of here sees it; FoundationPose
    below re-estimates the pose from scratch.
    """
    if LIBRARY is None:
        return None, {'ok': False, 'message': 'classification is off'}

    started = time.monotonic()
    t_cloud = time.perf_counter()
    pts, nrm = scene_cloud_from_mask(depth, K, mask, normal_radius=PPF_NORMAL_RADIUS)
    # PPF votes with the 2000-point cloud above; the score is measured against this
    # one, thinned only to the spacing of the library's own verification clouds.
    dense = scene_points_from_mask(depth, K, mask, LIBRARY.params.verify_spacing)
    if timer:
        timer.add('mask -> scene point cloud', time.perf_counter() - t_cloud,
                  detail=f"{len(pts)} pts to vote, {len(dense)} to score")
    if len(pts) < 20:
        return None, {'ok': False, 'scores': {},
                      'message': f'only {len(pts)} points survived masking the depth'}

    report = LIBRARY.classify(pts, nrm, K=K, verify_pts=dense, q=QueryParams(
        tau_m=PPF_TAU, tau_lateral_m=PPF_TAU_LATERAL, min_margin=PPF_MIN_MARGIN))
    report['elapsed_sec'] = round(time.monotonic() - started, 2)
    if timer:
        timer.add_ppf(report)

    if not report.get('ok'):
        return None, report
    path = cad_path_for(report['object_name'])
    if path is None:
        report['ok'] = False
        report['message'] = (f"classified as '{report['object_name']}' but "
                             f"{report.get('object_file')} is not in CAD_DIR={CAD_DIR}")
        return None, report

    top = report['scores']
    logging.info(f"PPF: {report['object_name']} score={report['score']:.3f} "
                 f"margin={report['margin']:.3f} over {report.get('runner_up')} "
                 f"({report['scene_points']} pts, {report['elapsed_sec']:.1f}s) "
                 f"table={dict(list(top.items())[:4])}")
    if report.get('ambiguous'):
        logging.warning(
            f"PPF margin {report['margin']:.3f} is below PPF_MIN_MARGIN="
            f"{PPF_MIN_MARGIN}: '{report['object_name']}' and "
            f"'{report.get('runner_up')}' are not separable from this view")
    return path, report


def load_sam2():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(build_sam2(SAM2_CFG, SAM2_CKPT, device='cuda'))
    logging.info(f"SAM2 ready: {SAM2_CKPT}")
    return predictor


# ── Request payload → numpy ───────────────────────────────────────────────

def read_camera(camera_path):
    """camera.json is the SAM-6D/BOP payload the client already sends:
    {"cam_K": [9 floats], "depth_scale": <raw units -> mm>}."""
    with open(camera_path) as fh:
        payload = json.load(fh)
    K = np.array(payload['cam_K'], dtype=np.float64).reshape(3, 3)
    depth_scale = float(payload.get('depth_scale', 1.0))
    return K, depth_scale


def read_rgb(rgb_path):
    # FoundationPose and SAM2 both want RGB; cv2 hands us BGR.
    bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not decode rgb image at {rgb_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_depth(depth_path, depth_scale):
    """16-bit PNG in raw sensor units -> float32 metres, which is what
    FoundationPose expects everywhere (and why the mesh had to be metres too)."""
    raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"could not decode depth image at {depth_path}")
    depth = raw.astype(np.float32) * depth_scale / 1000.0
    depth[(depth < 0.001) | (depth >= ZFAR) | ~np.isfinite(depth)] = 0
    return depth


# ── Mask: SAM2, driven by clicks on the received frame ────────────────────

def sam2_mask(predictor, rgb, points, labels):
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(
        point_coords=np.array(points, dtype=np.float32),
        point_labels=np.array(labels, dtype=np.int32),
        multimask_output=len(points) == 1,  # one click is ambiguous; let it propose
    )
    best = int(np.argmax(scores))
    return masks[best].astype(bool), float(scores[best])


def click_for_mask(predictor, rgb):
    """Show the frame, let the operator click the object, return a boolean mask.

    Left click adds a positive point, right click a negative one (to carve away
    a neighbouring part SAM2 grabbed by mistake). The mask is recomputed after
    every click so you see what you are about to register against.
    """
    predictor.set_image(rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    win = "click the object  [L=object  R=not-object  u=undo  r=reset  ENTER=accept  ESC=abort]"

    state = {'points': [], 'labels': [], 'mask': None, 'score': 0.0, 'dirty': False,
             'sam2_sec': 0.0}

    def on_mouse(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state['points'].append([x, y])
            state['labels'].append(1)
            state['dirty'] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            state['points'].append([x, y])
            state['labels'].append(0)
            state['dirty'] = True

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            if state['dirty']:
                state['dirty'] = False
                if state['points']:
                    started = time.perf_counter()
                    state['mask'], state['score'] = sam2_mask(
                        predictor, rgb, state['points'], state['labels'])
                    state['sam2_sec'] = time.perf_counter() - started
                else:
                    state['mask'] = None

            vis = bgr.copy()
            if state['mask'] is not None:
                overlay = vis.copy()
                overlay[state['mask']] = (0, 255, 0)
                vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)
                contours, _ = cv2.findContours(
                    state['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
            for (x, y), label in zip(state['points'], state['labels']):
                cv2.circle(vis, (int(x), int(y)), 5, (0, 200, 0) if label else (0, 0, 255), -1)
                cv2.circle(vis, (int(x), int(y)), 6, (255, 255, 255), 1)

            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):  # ENTER
                if state['mask'] is not None and state['mask'].any():
                    return state['mask'], state['score'], state['sam2_sec']
                logging.warning("nothing selected yet -- click the object first")
            elif key == 27:  # ESC
                return None, 0.0, 0.0
            elif key == ord('r'):
                state['points'].clear()
                state['labels'].clear()
                state['mask'] = None
            elif key == ord('u') and state['points']:
                state['points'].pop()
                state['labels'].pop()
                state['dirty'] = True
    finally:
        cv2.destroyWindow(win)
        cv2.waitKey(1)


def parse_click(spec_json, labels_json, shape):
    """The client's click fields -> (points, labels), validated against the frame.

    `click` is either `{"u":.., "v":..}` or `[[u,v], ...]`. `click_labels` is an
    optional parallel list of 1 (object) / 0 (not-object); absent means all
    positive, which is what the field meant before negatives existed.

    Both checks below exist because a click is the one input to this server that
    arrives with no image attached to sanity-check it against. A coordinate that
    is off the frame -- a client that latched against a different resolution, or
    sent (v,u) -- would otherwise reach SAM2, get silently clamped, and come back
    as a plausible mask of the wrong thing. Fail loudly instead.
    """
    height, width = shape[:2]
    spec = json.loads(spec_json)
    if isinstance(spec, dict):
        points = [[spec['u'], spec['v']]]
    else:
        points = [list(p) for p in spec]
    if not points:
        raise ValueError("the 'click' field is empty")

    if labels_json:
        labels = [int(v) for v in json.loads(labels_json)]
        if len(labels) != len(points):
            raise ValueError(f"got {len(points)} click point(s) but "
                             f"{len(labels)} label(s); they must be parallel")
    else:
        labels = [1] * len(points)

    if 1 not in labels:
        # SAM2 has nothing to grow a mask from: negatives only carve.
        raise ValueError("every click is negative; at least one positive point "
                         "(label 1) is needed to produce a mask")

    for (u, v) in points:
        if not (0 <= u < width and 0 <= v < height):
            raise ValueError(f"click ({u}, {v}) is outside the {width}x{height} "
                             "frame -- the client latched the point against a "
                             "different image than it sent")
    return points, labels


def resolve_mask(predictor, rgb, timer):
    """Mask, in order of preference: one uploaded by the client, click points
    the client sent, or the interactive window.

    Timing: `segmentation (SAM2)` is the network alone (image encoder + mask
    decoder) for the mask that was used. In the interactive window the time the
    operator spends clicking is human time, not compute, so it is recorded as its
    own stage and should be left out of any latency figure."""
    if 'mask' in request.files:
        buf = np.frombuffer(request.files['mask'].read(), np.uint8)
        mask = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("could not decode the uploaded mask")
        return mask > 0, 1.0, "uploaded"

    click = request.form.get('click')
    if click:
        points, labels = parse_click(click, request.form.get('click_labels'), rgb.shape)
        with timer.stage('segmentation (SAM2)'):
            mask, score = sam2_mask(predictor, rgb, points, labels)
        n_neg = labels.count(0)
        source = f"sam2(client click: {len(labels) - n_neg}+/{n_neg}-)"
        return mask, score, source

    if not os.environ.get('DISPLAY'):
        raise RuntimeError(
            "no mask, no click, and no DISPLAY to open the click window in. "
            "Run the container with X11 forwarding (docker/run_container_blackwell.sh "
            "already does), or have the client send a `mask` file or `click` field.")

    started = time.perf_counter()
    mask, score, sam2_sec = click_for_mask(predictor, rgb)
    timer.add('operator clicking (interactive)', time.perf_counter() - started - sam2_sec,
              detail='human time, not compute')
    timer.add('segmentation (SAM2)', sam2_sec, detail='last click')
    if mask is None:
        raise RuntimeError("operator aborted the selection")
    return mask, score, "sam2(interactive click)"


# ── Result rendering ──────────────────────────────────────────────────────

def render_overlay(rgb, pose, K, to_origin, bbox):
    """The pose drawn on the frame: oriented box + axes. This is the artifact to
    look at first when a pose comes back wrong -- it usually shows the mask
    grabbed the wrong thing, the object is symmetric and flipped, or (new failure
    mode) the classifier named the wrong CAD, in which case the box is the right
    shape for a part that is not there."""
    center_pose = pose @ np.linalg.inv(to_origin)
    vis = draw_posed_3d_box(K, img=rgb, ob_in_cam=center_pose, bbox=bbox)
    vis = draw_xyz_axis(vis, ob_in_cam=center_pose, scale=0.1, K=K,
                        thickness=3, transparency=0, is_input_rgb=True)
    return cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)


def sam6d_style_artifacts(mask, pose, score, object_name=None):
    """Re-emit the result in SAM-6D's on-disk format.

    The downstream ICP node does not take the mask off the ROS message -- its
    `_load_detection()` reads `detection_pem.json` for the init pose and
    `detection_ism.npz['segmentation']` (K,H,W) for the mask that crops the
    scene cloud. Writing those two files keeps that node working untouched.

    Note the translation here is in MILLIMETRES, because that is the SAM-6D
    convention the ICP node already divides out. The HTTP `pose` field remains
    metres -- these files are a compatibility shim, not the primary contract.

    `obj_name` is an extra key SAM-6D never wrote. It carries the classifier's
    answer to any consumer that reads these files off disk instead of the ROS
    message, so a tracking node can load the right .ply without being rewritten to
    speak HTTP. Readers that do not know the key ignore it.
    """
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    pem = [{
        "scene_id": 0,
        "image_id": 0,
        "category_id": 1,
        "bbox": bbox,
        "score": score,
        "time": 0.0,
        "R": pose[:3, :3].tolist(),
        "t": (pose[:3, 3] * 1000.0).tolist(),
        "obj_name": object_name,
    }]
    # (K,H,W) with K=1: FoundationPose registers the one object you clicked, so
    # the ICP node's argmax-over-detections picks index 0.
    buf = io.BytesIO()
    np.savez_compressed(buf, segmentation=mask[None].astype(bool))
    return json.dumps(pem).encode('utf-8'), buf.getvalue()


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "fallback_mesh_path": MESH_PATH,
        "mesh_scale": MESH_SCALE,
        "est_refine_iter": EST_REFINE_ITER,
        "fp_max_faces": FP_MAX_FACES,
        "interactive": bool(os.environ.get('DISPLAY')),
        "busy": _lock.locked(),
        "ppf": {
            "enabled": LIBRARY is not None,
            "library": PPF_LIBRARY if LIBRARY is not None else None,
            "cad_dir": CAD_DIR,
            "models": LIBRARY.names if LIBRARY is not None else [],
            "min_margin": PPF_MIN_MARGIN,
            "strict": PPF_STRICT,
            "tau_m": PPF_TAU,
            "tau_lateral_m": PPF_TAU_LATERAL,
            "normal_radius_m": PPF_NORMAL_RADIUS,
        },
        "tracking": TRACK_SERVER.health() if TRACK_SERVER is not None else None,
    })


def _receive_frame():
    """Save the three uploaded files and decode them. Shared by both endpoints.

    Returns (K, rgb, depth) or raises ValueError with a client-facing message.
    """
    for field in ('rgb', 'depth', 'camera'):
        if field not in request.files:
            raise ValueError(f"missing required file field: '{field}'")

    rgb_path = os.path.join(DATA_DIR, "rgb.png")
    depth_path = os.path.join(DATA_DIR, "depth.png")
    camera_path = os.path.join(DATA_DIR, "camera.json")
    request.files['rgb'].save(rgb_path)
    request.files['depth'].save(depth_path)
    request.files['camera'].save(camera_path)
    for path in (DATA_DIR, rgb_path, depth_path, camera_path):
        _give_back_ownership(path)

    K, depth_scale = read_camera(camera_path)
    rgb = read_rgb(rgb_path)
    depth = read_depth(depth_path, depth_scale)
    if rgb.shape[:2] != depth.shape[:2]:
        raise ValueError(f"rgb {rgb.shape[:2]} and depth {depth.shape[:2]} differ in "
                         "size; the depth must be registered to the colour frame")
    return K, rgb, depth


@app.route('/classify', methods=['POST'])
def classify():
    """Classification only -- mask, then PPF, then stop. No registration.

    Same payload as /predict_pose. This is the endpoint for bring-up: it answers in
    about a second and hands back the entire score table, so you can watch how the
    margin behaves across viewpoints and lighting without spending GPU time on a
    pose you were only ever going to glance at.
    """
    if not _lock.acquire(blocking=False):
        return jsonify({"status": "error", "message": "busy with another request"}), 503
    timer = StageTimer('/classify')
    try:
        with timer.stage('receive + decode frame'):
            K, rgb, depth = _receive_frame()
        mask, mask_score, mask_source = resolve_mask(SAM2, rgb, timer)
        if not mask.any():
            return jsonify({"status": "error", "message": "the mask is empty"}), 400

        cad_path, report = classify_object(depth, K, mask, timer)
        if report.get('ok'):
            timer.status = 'success'
            timer.object_name = report.get('object_name') or ''
        return jsonify({
            "status": "success" if report.get('ok') else "error",
            "object_name": report.get('object_name'),
            "object_file": report.get('object_file'),
            "cad_path": cad_path,
            "mask_score": mask_score,
            "mask_source": mask_source,
            "classification": report,
            "timings": timer.as_dict(),
        }), (200 if report.get('ok') else 422)
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        logging.exception("classification failed")
        return jsonify({"status": "error", "message": str(exc)}), 500
    finally:
        timer.report()
        _lock.release()


@app.route('/add_model', methods=['POST'])
def add_model():
    """Take a new .ply into the live library, and persist it.

        curl -F model=@new_part.ply http://host:5000/add_model

    The motivating case is a part assembled from two existing models and exported as
    a new mesh: it has to become classifiable without restarting a server that took a
    minute to load its networks. Adding is genuinely incremental -- each model owns
    its own OpenCV detector, so nothing else in the library is retrained.

    Optional form fields:
        name            override the model name (default: the .ply's stem)
        sampling_step   per-model PPF sampling step. Thin curved parts need a finer
                        step (~0.025) than machined blocks; ppf_selftest.py tells you
                        which ones, by scoring each model against itself.
    """
    if LIBRARY is None:
        return jsonify({"status": "error",
                        "message": "classification is off, so there is no library to add to"}), 409
    if not _lock.acquire(blocking=False):
        return jsonify({"status": "error", "message": "busy with another request"}), 503
    try:
        if 'model' not in request.files:
            return jsonify({"status": "error",
                            "message": "missing required file field: 'model'"}), 400
        upload = request.files['model']
        name = request.form.get('name') or os.path.splitext(
            os.path.basename(upload.filename or 'model.ply'))[0]
        if not name or os.path.sep in name or name.startswith('.'):
            return jsonify({"status": "error", "message": f"unusable model name {name!r}"}), 400
        step = request.form.get('sampling_step')

        os.makedirs(CAD_DIR, exist_ok=True)
        path = os.path.join(CAD_DIR, f"{name}.ply")
        upload.save(path)
        _give_back_ownership(path)

        rec = LIBRARY.add_model(path, sampling_step=float(step) if step else None)
        LIBRARY.save(PPF_LIBRARY)
        _give_back_ownership(PPF_LIBRARY)
        # A new CAD invalidates nothing about the meshes already loaded, but if this
        # replaced a model of the same name the cached trimesh is now stale.
        _mesh_cache.pop(path, None)

        logging.info(f"added CAD '{rec.name}' to the library ({len(LIBRARY.models)} total)")
        return jsonify({
            "status": "success",
            "object_name": rec.name,
            "object_file": rec.filename,
            "cad_path": path,
            "diameter_m": round(rec.diameter, 5),
            "extents_m": np.asarray(rec.extents).round(5).tolist(),
            "model_points": int(len(rec.cloud)),
            "verify_points": int(len(rec.verify_cloud)),
            "models": LIBRARY.names,
            # A newly exported part is exactly where a wrong FreeCAD export unit
            # shows up, and the extent pre-filter compares physical size, so a
            # mis-scaled model would be quietly unclassifiable. Say it here.
            "scale_warning": rec.scale_warning,
            # Two parts of near-identical size cannot be told apart by the extent
            # pre-filter, so the new model's arrival may have made an existing one
            # ambiguous. Say so now rather than at the first confused trigger.
            "similar_diameter": [m.name for m in LIBRARY.models
                                 if m.name != rec.name and rec.diameter > 0
                                 and abs(m.diameter - rec.diameter) / rec.diameter < 0.10],
        })
    except ValueError as exc:
        # A rejectable input (e.g. a point-cloud PLY with no faces): the client sent
        # something unusable, so this is a 400, not a server fault.
        logging.warning(f"rejected add_model upload: {exc}")
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        logging.exception("could not add the model")
        return jsonify({"status": "error", "message": str(exc)}), 500
    finally:
        _lock.release()


@app.route('/predict_pose', methods=['POST'])
def predict_pose():
    if not _lock.acquire(blocking=False):
        return jsonify({"status": "error",
                        "message": "busy with another request"}), 503
    timer = StageTimer('/predict_pose')
    try:
        with timer.stage('receive + decode frame'):
            K, rgb, depth = _receive_frame()
        mask, mask_score, mask_source = resolve_mask(SAM2, rgb, timer)
        if not mask.any():
            return jsonify({"status": "error", "message": "the mask is empty"}), 400
        if not (depth[mask] > 0.001).any():
            return jsonify({
                "status": "error",
                "message": "no valid depth inside the mask -- the object is out of the "
                           f"depth range, or beyond ZFAR={ZFAR}m",
            }), 400

        # --- which CAD? ---------------------------------------------------
        # PPF names the part; that name selects the mesh; FoundationPose then
        # estimates the pose from that mesh, from scratch. The classifier's own
        # internal pose hypotheses do not survive this line.
        cad_path, report = classify_object(depth, K, mask, timer)
        if cad_path is None:
            if PPF_STRICT and LIBRARY is not None:
                return jsonify({
                    "status": "error",
                    "message": f"PPF could not name the object: "
                               f"{report.get('message', 'no model scored above zero')}",
                    "classification": report,
                }), 422
            if LIBRARY is not None:
                logging.warning(f"PPF gave no usable answer "
                                f"({report.get('message', 'no model scored')}); "
                                f"falling back to MESH_PATH={os.path.basename(MESH_PATH)}")
            cad_path = MESH_PATH
        elif report.get('ambiguous') and PPF_STRICT:
            return jsonify({
                "status": "error",
                "message": f"PPF margin {report['margin']:.3f} < PPF_MIN_MARGIN "
                           f"{PPF_MIN_MARGIN}: cannot separate "
                           f"'{report['object_name']}' from '{report.get('runner_up')}'",
                "classification": report,
            }), 422

        object_name = os.path.splitext(os.path.basename(cad_path))[0]
        timer.object_name = object_name
        with timer.stage('wait for GPU (tracking)'):
            GPU_LOCK.acquire()
        try:
            with timer.stage('CAD load / switch'):
                mesh, to_origin, bbox = use_cad(cad_path)

            logging.info(f"registering {object_name}: mask from {mask_source}, "
                         f"{int(mask.sum())} px")
            started = time.monotonic()
            with timer.stage('FoundationPose register', f"{EST_REFINE_ITER} refine iters"):
                if REGISTER_CROP:
                    pose = register_cropped(EST, K, rgb, depth, mask,
                                            iteration=EST_REFINE_ITER)
                else:
                    pose = EST.register(K=K, rgb=rgb, depth=depth, ob_mask=mask,
                                        iteration=EST_REFINE_ITER)
            elapsed = time.monotonic() - started
            if TRACKER is not None:
                TRACKER.on_registered()
        finally:
            GPU_LOCK.release()

        # The winning hypothesis' score from the scoring network. Note this is an
        # unnormalized ranking score (tens, not 0-1) used to sort hypotheses
        # against each other -- it is NOT a probability like SAM-6D's score, so
        # don't carry a SAM-6D `min_score` threshold over unchanged.
        score = float(EST.scores[0]) if getattr(EST, 'scores', None) is not None else 0.0
        artifacts_started = time.perf_counter()
        vis = render_overlay(rgb, pose, K, to_origin, bbox)
        mask_png = (mask.astype(np.uint8) * 255)
        pem_bytes, ism_bytes = sam6d_style_artifacts(mask, pose, score, object_name)

        # Everything the client needs to reconstruct the result byte-for-byte on
        # its side. detection_pem.json / detection_ism.npz are what the ICP node
        # actually consumes; mask.png / vis_pose.png are for looking at.
        artifacts = {
            "detection_pem.json": pem_bytes,
            "detection_ism.npz": ism_bytes,
            "mask.png": cv2.imencode('.png', mask_png)[1].tobytes(),
            "vis_pose.png": cv2.imencode('.png', vis)[1].tobytes(),
            # The classifier's answer as a plain file, for anything downstream that
            # watches the results directory rather than parsing the reply.
            "object_name.txt": object_name.encode('utf-8'),
        }
        for name, payload in artifacts.items():
            path = os.path.join(OUTPUT_DIR, name)
            with open(path, 'wb') as fh:
                fh.write(payload)
            _give_back_ownership(path)
        timer.add('overlay + artifacts', time.perf_counter() - artifacts_started)
        timer.status = 'success'

        logging.info(f"registered {object_name} in {elapsed:.2f}s  score={score:.3f}  "
                     f"t={pose[:3, 3].round(4)}m")
        return jsonify({
            "status": "success",
            "elapsed_sec": round(elapsed, 2),
            "timings": timer.as_dict(),
            "units": "m",
            "pose": pose.reshape(4, 4).tolist(),
            "score": score,
            # What PPF decided, and how confidently. The bridge republishes
            # object_name so the tracking client knows which .ply to load.
            "object_name": object_name,
            "object_file": os.path.basename(cad_path),
            "classification": report,
            "mask_score": mask_score,
            "mask_source": mask_source,
            "artifacts": {name: base64.b64encode(payload).decode('ascii')
                          for name, payload in artifacts.items()},
        })
    except ValueError as exc:
        # A malformed payload or an unusable click: the client's fault, not ours.
        # Kept distinct from the 500 below so a gesture client can tell "you sent
        # me nonsense" from "the GPU pipeline fell over" and react accordingly.
        logging.warning(f"rejected /predict_pose payload: {exc}")
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 - report anything back to the client
        logging.exception("registration failed")
        return jsonify({"status": "error", "message": str(exc)}), 500
    finally:
        timer.report()
        _lock.release()


set_logging_format()
set_seed(0)

_startup = StageTimer('startup')
with _startup.stage('load FoundationPose (scorer + refiner)'):
    EST = load_estimator()
with _startup.stage('load PPF library'):
    LIBRARY = load_ppf_library()
if LIBRARY is not None:
    for _rec in LIBRARY.models:
        if _rec.train_sec is not None:
            _startup.add('ppf: train detector', _rec.train_sec, cad=_rec.name,
                         detail=f"{len(_rec.cloud)} model pts (included above)")
with _startup.stage('load SAM2'):
    SAM2 = load_sam2()
_startup.status = 'success'
_startup.report()


def _use_cad_by_name(name):
    """Tracking seeds name a CAD by its stem; resolve it like /predict_pose would."""
    path = cad_path_for(name) or os.path.join(CAD_DIR, f"{name}.ply")
    if not os.path.exists(path):
        raise ValueError(f"no CAD named {name!r} in CAD_DIR={CAD_DIR}")
    use_cad(path)


TRACKER = TRACK_SERVER = None
if TRACK_ENABLE:
    TRACKER = Tracker(EST, GPU_LOCK, use_cad=_use_cad_by_name,
                      register_iter=EST_REFINE_ITER, register_crop=REGISTER_CROP, zfar=ZFAR)
    TRACK_SERVER = TrackingServer(TRACKER, port=TRACK_PORT)
    if not TRACK_SERVER.start():
        TRACKER = TRACK_SERVER = None


if __name__ == '__main__':
    logging.info(f"FoundationPose server listening on :{PORT}")
    # threaded=False keeps requests on the main thread, which the OpenCV click
    # window requires (Qt only draws from the main thread). It also serializes
    # the single-GPU pipeline for free; the lock above is belt-and-braces.
    app.run(host='0.0.0.0', port=PORT, threaded=False)
