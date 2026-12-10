# PPF CAD classification

The server used to be told which CAD model was on the table, via `MESH_PATH`. It
now works that out per request: SAM2 gives a mask, the masked depth becomes a
small oriented point cloud, and a point-pair-feature classifier matches that cloud
against a library built from every `.ply` in `CAD_DIR`. The winner *names* the CAD
that FoundationPose registers against.

```
 RGB-D  ──▶ SAM2 ──▶ mask ──▶ masked depth ──▶ point cloud
                                                    │
                                        PPF classifier (OpenCV surface_matching)
                                                    │
                                          "test_objv1_base"          ◀── a name, only
                                                    │
                                    FoundationPose.register(that .ply)
                                                    │
                                        pose (4x4, metres) ──▶ bridge ──▶ ICP client
```

## PPF names the object; it does not pose it

Pose estimation is FoundationPose's job and it is much better at it than PPF
voting. The classifier does compute a transform internally — there is no way to
ask "does this CAD explain this cloud?" without first placing the CAD somewhere —
but that transform is used *only* to compute the score below and is then dropped.
It is never returned, never published, and never handed to FoundationPose, which
re-estimates the pose from scratch on the CAD it is given.

## Why votes cannot decide the winner

Peak accumulator height scales with model point count and with how self-similar
the surface is, so it is not comparable between two different CAD models. Votes
are therefore used only to rank hypotheses *within* one model, where the scale is
shared. Identity is decided by a two-sided normalized score:

```
coverage  = |scene points within tau of the posed model| / |scene points|
explained = |visible model points within tau of a scene point| / |visible model points|
score     = coverage * explained
```

Coverage alone lets a large model win by blanketing the segment; explained alone
lets a small model win by hiding inside it. The product punishes both. This is
structurally Birdal & Ilic's Eq. 11 (3DV 2015) with the occlusion discount
replaced by an explicit visibility test (backface culling plus a coarse z-buffer).

Both terms are measured against a **dense** sampling of the CAD — one point per
2 mm voxel (`verify_spacing`, `--verify-spacing`) — not against the ~600 points PPF
votes with. The scene is sampled at the same 2 mm for scoring
(`scene_points_from_mask`); the 2000-point scene cloud is only what PPF votes with. On a large model those 600 points sit further apart than `tau` (13 mm
on a 220 mm plate), so a scene point lying exactly on the CAD can have no model
point in reach. On rendered depth, the score at the *ground-truth* pose ranged from
0.34 to 1.00 across the library when measured against the sparse cloud, falling
with model size; against the dense cloud it is 0.97–1.00 for every model. The
spacing must stay under the lateral tolerance / 1.75 (below); if it does not, or
the scene is too sparse, the classifier widens the tolerance and logs it.

### "Within tau" is an ellipsoid, not a ball

A depth camera's error is not round. Sideways it is accurate to about a pixel —
under 1 mm at 0.7 m — while the depth value on that pixel is off by several
millimetres. So the tolerance is two numbers:

| | default | env var |
|---|---|---|
| along the line of sight | 8 mm | `PPF_TAU` |
| across the line of sight | 4 mm | `PPF_TAU_LATERAL` |

With one round 8 mm tolerance, a Ø50 tube laid in a Ø62 tube's segment "fits":
their walls are 6 mm apart. `C1` (Ø62 round tube), `S3` (Ø50 round tube) and `RR1`
(64 mm square tube), all about 100 mm long, scored within a few hundredths of each
other and swapped. Making the round tolerance smaller does not help — at 3 mm even
the right CAD covered only 56 % of its own real scene, because the depth error is
that large, and the winner changed with the subsample seed. Making it smaller
*sideways only* makes the outline count, which is where those parts differ.

### Two passes, and a polish

Scoring every hypothesis on the full clouds would be slow, and a tight lateral
tolerance punishes a pose that is merely close. So, per candidate CAD:

1. All 24 hypotheses (12 PPF poses, each raw and ICP-refined) are **ranked** with
   a cheap round-tolerance score on thinned clouds. This only orders poses of one
   CAD against each other.
2. The best 4 are **polished** with a damped point-to-plane ICP against the dense
   cloud (`_polish`), and both the polished and unpolished pose get the real,
   anisotropic score on the full clouds. The best of those is the CAD's score.

Without the polish the right CAD pays for PPF's quantisation while a smaller wrong
one hides inside the slack. The polish is damped because point-to-plane says
nothing about a tube turning on its own axis or a plate sliding in its plane, and
undamped it filled that silence with noise.

Measured (old = round 8 mm tolerance, 3 mm clouds, no polish):

| test | old | new |
|---|---|---|
| real frame, `C1` tube: lead over `S3` (3 subsample seeds) | +0.03 to +0.06 | +0.09 to +0.11 |
| table simulation, 13-model library, 62 views: correct | 53 | 58 |
| … of which `C1` / `S3` / `RR1` views misclassified | 4 of 18 | 0 of 18 |
| self-test (`ppf_selftest.py`) | 37/39 | 39/39 |
| classification time, real tube frame | 3.5 s | 3.9 s |

Both tolerances are **absolute metres**, not a fraction of the model
diameter. It represents depth-sensor noise, which is a property of the camera, not
of the CAD. Making it model-relative hands large models a wider tolerance than
small ones and destroys the one property the score is supposed to have —
comparability across the library. This was measured: switching `tau` from
model-relative to absolute moved the self-test from 65 % to 85 %.

## Scene normals: a metric radius, not the nearest pixels

PPF keys are built from surface normals, so the scene normals decide whether the
voting finds anything. Each one is a plane fit to every depth point within
**15 mm** (`PPF_NORMAL_RADIUS`) of the point, computed in `estimate_normals`.

It used to be a fit to the 12 nearest pixels. At 0.8 m a pixel is under 1 mm wide
and depth is quantised to 1 mm, so a dozen neighbouring pixels see either a flat
terrace or one quantisation step, and the fit measures that staircase. On a real
steel plate those normals were a median 20° off the plate's plane, and 76 % of
them fell outside their 12° PPF angle bin. With the 15 mm radius the median is
10° and 41 % fall outside.

Larger is not simply better. At 20 mm the fit starts smoothing across the creases
of the finer parts: on rendered depth `SP3`'s margin fell from 0.47 to 0.14.
Cleaner normals also produce more PPF matches to process, so classification got
slower (0.7 s → 1.3 s on the plate frame).

## The extent pre-filter, and why its upper bound is tight

Before any matching, models whose diameter is incompatible with the segment's are
rejected outright. It is nearly free, and on the real test frame it eliminated 8 of
13 candidates — which is what keeps latency from scaling with library size.

The bounds are asymmetric because they are not the same kind of claim:

- **`extent_over` (15 %)** — "the scene is bigger than the CAD" is *physically
  impossible* for a partial view. Only depth noise, mask bleed onto the background,
  and the percentile estimator can inflate it, and none of those reach 15 %.
- **`extent_under` (55 %)** — "the scene is smaller than the CAD" is routine.
  Occlusion and grazing views shrink the visible extent legitimately, so this side
  must stay loose.

This is worth getting right rather than setting generously, and it was originally
set wrong. At `extent_over = 0.30`, a 206 mm CAD (`test_objv1_base`) was allowed to
compete against a 255 mm segment — 24 % too small to be possible — and it won on
score, giving the wrong answer on the one real frame available. At 0.15 it is
rejected outright and the correct model (`test_objv2_ear`) wins by 0.438 instead of
losing by 0.049.

The general lesson: the verification score is good at telling similar shapes apart,
but it is not a substitute for a hard physical constraint. Enforce the constraint
first.

If the filter rejects everything, it is ignored and every model is scored — a full
ranking is far more diagnostic than an empty result.

## Offline: building the library

```bash
python scripts/build_ppf_library.py                      # scan CAD_DIR -> Data/ppf_library.npz
python scripts/build_ppf_library.py --add new_part.ply   # add one model
```

`fp_server` builds the library automatically if the `.npz` is missing or was
written by an older version of the classifier (the file carries a format number;
the dense verification clouds made it format 2, their 2 mm spacing format 3). So this is only needed to add or
re-tune a model without a restart, **and after editing a `.ply`**: the server does
not notice that a CAD file changed, and keeps classifying against the old shape
until the library is rebuilt. That happened here — `test_objv2_base.ply` was
re-exported at 220×220×5.5 mm while the library still held 249×256×8 mm, and base
and ear were confused until the rebuild.

**What the `.npz` contains** — the name "hash table" is the obvious guess and it is
wrong. OpenCV's `PPF3DDetector` exposes only `trainModel` and `match`; the trained
hashtable **cannot be serialized**. The file holds the *sampled oriented point
clouds* (the sparse one PPF votes with and the dense one the score is measured
against) and their metadata: the slow, version-sensitive half of the offline stage
(mesh loading, mm→m scaling, surface sampling, normal assignment, extent
measurement). Detectors are rebuilt in-process at startup, ~1–2 s per model.

### Units: FreeCAD's export scale is per-document

`MESH_SCALE` (default `0.001`, mm→m) is applied uniformly to **every** model in the
library. FreeCAD's export unit is a per-document setting, so a single part exported
in metres or centimetres lands in an otherwise-millimetre library at 1000× or 10×
the wrong size.

This used to be merely inaccurate. Now that the extent pre-filter rejects candidates
on physical size, a mis-scaled model is *silently unclassifiable* — thrown out of
every scene it belongs in, or swallowing scenes it has no business matching. The
symptom is very hard to read backwards from a bad classification, so it is checked
at index time:

- **absolute plausibility** — a part outside 10 mm–1.5 m after scaling is flagged,
  with the scale that would have been sensible. This catches the 1000 × case.
- **library-relative outliers** — a model more than 5× off the library median is
  flagged. This catches the realistic case: one drifted file among correct ones.
- **neither catches a 10× slip on an isolated part**, because a 25 mm object is
  perfectly reasonable on its own. `build_ppf_library.py` prints every model's
  extents in millimetres for exactly this reason — you know what your parts
  measure, and a glance at that table is the only reliable check.

`--mesh-scale` applies to the whole library, so one odd file has to be re-exported
rather than worked around at build time.

The CAD files here are FreeCAD boxes with eight vertices and no normals, so
`cv2.ppf_match_3d.loadPLYSimple` is not usable — the surface is sampled with
trimesh first, keeping one representative point per voxel so every point sits
exactly on the surface and carries its own face's exact normal.

## Checking the library before you trust it

```bash
python scripts/ppf_selftest.py --views 3
```

Renders synthetic partial views of every model and classifies each against the
whole library. Each view is drawn from the model's **dense** cloud, with the points
a camera could not see removed (back-facing, or hidden behind another part of the
same model — the same visibility test the classifier scores with). It used to be
drawn from the 600-point cloud PPF is trained on, which made the scene the very
points in the hashtable and hid the score's bias against large models.

The current library scores **39/39**. It was 37/39 before the lateral tolerance
and the pose polish (one `SP3` view, and one `test_objv2_base` view seen 88°
edge-on).

Two things to read off it:

- **A low diagonal** (a model failing against *itself*) means that part needs a
  finer per-model sampling step — the script prints the exact `--add` command.
  `270circle`, a thin 270° ring, is the example in this library.
- **A small margin** between two parts is information about your CAD set, not a
  defect. `plate` (150×4×100) and `test_objv1_base` (180×4×100) are two thin
  rectangles differing by 30 mm on one edge; from a single partial view they are
  near-indistinguishable, and the classifier says so.

Treat the number as an **upper bound** — synthetic views carry exact CAD normals,
real depth does not, and PPF is built entirely out of normals. A closer stand-in
for real depth is a rendered depth image with sensor-like noise run through the
whole scene pipeline; on 13 models × 3 such views the classifier got 39/39, and
the score at the true pose was 0.97–1.00 for every model.

Real data is still thin: **two frames.** The first (`test_objv2_ear`, margin
0.438) classified correctly. On the second — the base plate with the `E2` elbow
standing on it — base against ear was a coin flip (margin 0.001, and the wrong
answer with the stale library above); with the radius normals and the dense
verification cloud the base wins by 0.19–0.30 depending on the mask. `E2` on that
same frame is still fragile: it wins by 0.04 with the original mask and loses with
others. Two frames are not an evaluation. Collect real masks and run `/classify`
against them before trusting any threshold.

## Before adding parts: the table simulation

```bash
python scripts/ppf_tablesim.py                                   # the current library
python scripts/ppf_tablesim.py --cad-dir Data/Input --cad-dir /path/to/new_parts
python scripts/ppf_tablesim.py --only C1 --only RR1 --only S3 --views 4
```

Stands and lays every part on a table, ray-casts it into a 1280×720 depth image
from 0.72 m at 5–35° off vertical, adds sensor-like noise and 1 mm quantisation,
and pushes the exact mask through the same mask → cloud → classify path the
server uses. The library is built in memory from every `--cad-dir` given, so new
`.ply` files can be tried against the existing ones without touching the `.npz`.
It prints a confusion table and the wins that were by less than 0.05.

On the current 13 models it gets 58/62. The four misses are `assembly_mesh` seen
as `test_objv2_base` (three views — an assembly contains its parts) and one `SP3`
view where PPF does not find the pose.

**Near-twins cannot be separated, by this or any depth-based score.** A trial with
ten stand-in CADs for planned stock (round pipes Ø42, Ø60 ×2, Ø76, Ø101.6; box
profiles 60×60 ×2, 80×80, 50×100 ×2; 3 mm wall, 100 mm long, the second of each
pair 150 mm — assumed dimensions, not the real parts) scored 105/122 (86 %),
against 88/122 with the old round tolerance. The misses that remain are pairs
whose surfaces are closer together than the depth noise:

| pair | why |
|---|---|
| `C1` (Ø62×100) ↔ Ø60×100 pipe | 1 mm difference in radius |
| `RR1` (64×64×100) ↔ 60×60×100 box | 2 mm per side |
| 50×100×100 ↔ 50×100×150 box, stood on end | the length is along the line of sight |
| `plate` (150×100×4) ↔ 50×100×150 box lying flat | the camera sees the same 150×100 face |

Give such parts different lengths, or do not have both in the library at once.

## Handling ambiguity

`PPF_MIN_MARGIN` flags a result whose top-to-runner-up gap is too small;
`PPF_STRICT=1` makes the server refuse (HTTP 422) rather than guess. Both default
to permissive, so watch real margins first. The full score table is in every reply
regardless — the runner-up gap costs nothing to carry and is the number worth
watching during bring-up.

## Adding a CAD model at runtime

For a part composed from existing models and exported as a new mesh:

```bash
curl -F model=@new_part.ply http://host:5000/add_model
```

or from the bridge, without a restart or a custom service type:

```bash
ros2 param set /foundationpose_bridge model_ply_path /path/to/new_part.ply
ros2 service call /foundationpose_bridge/add_model std_srvs/srv/Trigger
```

Each model owns its own detector, so adding one retrains nothing else. The reply
lists any existing models within 10 % of the new one's diameter — the extent
pre-filter cannot separate those, so they will now compete on score alone.

## Passing the name downstream

The `/predict_pose` reply gains `object_name`, `object_file` and the full
`classification` block. The bridge republishes the name three ways so a tracking
node can load the right `.ply`:

- `Detection3D.id` and `ObjectHypothesisWithPose.hypothesis.class_id`
  (set `use_ppf_name_as_class_id:=false` to keep the old constant `object_id`)
- a latched `std_msgs/String` on `/perception/object_name`
- `object_name.txt` in the results directory, plus an `obj_name` key inside
  `detection_pem.json`, for consumers that read files rather than topics

A reply without `object_name` still parses, so an older server keeps working.

## Endpoints

| endpoint | purpose |
|---|---|
| `POST /classify` | classification only, no GPU pose. **Use this during bring-up** — about 2 s and returns the whole score table. |
| `POST /predict_pose` | the full pipeline: mask → classify → register → pose |
| `POST /add_model` | index a new `.ply` into the live library and persist it |
| `GET /health` | what is loaded, and what is in the library |

## Configuration

| env var | default | meaning |
|---|---|---|
| `PPF_ENABLE` | `1` | `0` pins the server to `MESH_PATH`, as before |
| `CAD_DIR` | `Data/Input` | directory scanned for library `.ply` files |
| `PPF_LIBRARY` | `Data/ppf_library.npz` | the library file |
| `PPF_TAU` | `0.008` | verification tolerance along the line of sight, in metres — your depth noise |
| `PPF_TAU_LATERAL` | `0.004` | verification tolerance across the line of sight, in metres. Equal to `PPF_TAU` gives one round tolerance |
| `PPF_NORMAL_RADIUS` | `0.015` | radius in metres of the plane fit behind each scene normal |
| `MESH_SCALE` | `0.001` | CAD units → metres, applied to every model (see Units above) |
| `PPF_MIN_MARGIN` | `0.0` | margin below which a result is flagged ambiguous |
| `PPF_STRICT` | `0` | `1` refuses ambiguous/failed classification instead of falling back |
| `MESH_PATH` | the first `.ply` in `CAD_DIR` | fallback CAD when PPF is off or finds nothing |

## Known limits

- Two thin plates of similar size are not separable from one view. This is a
  property of the parts; the margin is the signal.
- Thin curved parts (`270circle`) need a finer per-model sampling step than the
  0.04 default. `ppf_selftest.py` finds them.
- `test_objv2` and `test_objv3` have identical bounding boxes, so the extent
  pre-filter cannot help; they separate on score alone (~0.8 vs ~0.05, cleanly).
- Classification adds roughly 1.5–4.5 s to a trigger on a 13-model library, and
  the frame matters more than anything else: 1.6 s and 2.2 s on the two November
  frames, 3.9 s (tube) and 4.4 s (plate) on the December one. PPF voting is most
  of it. The lateral tolerance and polish added 0.1–0.4 s; the radius normals
  +0.6 s; the dense verification cloud +0.35 to +0.5 s.
- Parts whose surfaces differ by less than the depth noise are not separable (see
  the table simulation above). A tube standing on its end and seen from almost
  straight above also scores low against itself (about 0.5), because its walls
  are edge-on to the camera.
- A face tilted more than about 70° away from the camera loses coverage: the
  visibility test's coarse z-buffer makes such a face hide its own far edge. A
  slope-aware tolerance fixes plates but lets hidden pipe walls through, and was
  worse overall on rendered depth, so the limit stays.
- A changed `.ply` is not detected. Rebuild the library after re-exporting a part.
