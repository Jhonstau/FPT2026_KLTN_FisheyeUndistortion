"""
Builds "Fisheye dataset v2 process log.docx" in the repo root.

The log is regenerated from the content below, so add new entries here (newest decisions and runs
at the top of their tables) and re-run:
    python process_log_v2.py
"""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[3]
FISH = ROOT / "FisheyeDistortion"
OUT = ROOT / "Fisheye dataset v2 process log.docx"
SAMPLES = FISH / "out" / "v2_samples"


# ── content ──────────────────────────────────────────────────────────────────

GOAL = [
    "Rebuild the synthetic fisheye training data so it looks and behaves like the target street "
    "video, before any model change.",
    "Task: predict the Kannala–Brandt parameters (k1–k4, fx, fy, cx, cy) from one 640 × 640 "
    "fisheye frame, then undistort.",
    "Workflow: small sample strip first, review, fix, then generate the full set on Kaggle.",
]

FINDINGS = [
    ("1", "Random split leaks WoodScape calibrations",
     "organize.py shuffles images; the 538 WoodScape test images use about 11 calibrations, 4 of them "
     "cover 394 images, and all of them are also in training",
     "The 1.8% WoodScape failure rate measures recall of known cameras, not generalization"),
    ("2", "v1 synthetic images are mostly black",
     "distort.py assumes the flat source focal length is min(H, W) / 2, so content stops at 90° from "
     "the centre; share of the image circle with content: 21–24% at fx 150, 50–57% at fx 230, 94% "
     "at fx 350",
     "The outer lens region is never supervised and the look differs from a real fisheye"),
    ("3", "Frame shape differs between sources",
     "v1 synthetic: circle inside a black square; WoodScape: 1280 × 966 rectangle squashed to "
     "640 × 640 with car body and dark corners",
     "The model can tell sources apart by appearance"),
    ("4", "fx and fy sampled independently",
     "pairs such as fx 149 with fy 304; WoodScape fx / fy is fixed at 0.755 by the resize",
     "Unrealistic pixel stretching; focal length is the second-largest failure cause"),
    ("5", "k1–k4 sampled independently",
     "25.8% of curves drawn with the v1 ranges stop increasing before 90°; 9.1% even inside the "
     "WoodScape min–max box",
     "Folded images that carry valid-looking labels"),
    ("6", "k1–k4 strongly correlated",
     "three WoodScape calibrations with different coefficients give radius curves within 3 pixels "
     "at 80°",
     "A loss on raw coefficients penalizes differences that do not change the image"),
]

TARGET = [
    ("File", "Street Video 1_rot20ccw.mp4 (repo root)"),
    ("Size", "1384 × 1384 pixels, 30 frames per second, 33,731 frames (about 18.7 minutes)"),
    ("Image circle", "centre (691, 691.5), radius 535 pixels; on the 640 frame: centre (319.5, 319.7), "
                     "radius 247 pixels"),
    ("Look", "full circle with black outside, overcast and bright sky, camera roll (file name says "
             "rotated 20° counter-clockwise), Vietnamese street with motorbikes"),
    ("Calibration", "unknown; see the estimates below"),
    ("Use", "evaluation only, never in training"),
]

TARGET_EST = [
    ("Plumb-line (edge chains straight after undistortion)", "140", "-0.02", "105–114°"),
    ("Hough (line support at fixed 120° view)", "120", "+0.22", "about 80°"),
]

DECISIONS = [
    ("2026-10-31", "Panorama A/B training: DINOv2 ViT-S/14 + grid loss on v3 A and on v3 B, up to 100 epochs, "
                   "early stop after 12 epochs without a better validation pixel error, training ends at 11 hours",
     "User: start DINOv2, 100 epochs with early stopping. Same recipe as the v1 run (backbone learning rate 3e-5, "
     "head 6e-4, batch 64, 224 input, T4). One v1 epoch took about 350 seconds, so 100 epochs is about 10 hours; "
     "Kaggle stops a run at 12 hours and loses its outputs, hence the 11-hour budget. Both on dangnguyenminhduy "
     "because the data is a private kernel output of that account",
     "build_notebook.py variants dino_s14_v3A / dino_s14_v3B; kaggle_upload/kernel_dinov2s14_v3A, _v3B"),
    ("2026-10-31", "v3 datasets generated on Kaggle (kernel output dangnguyenminhduy/fisheye-v3-dataset): A = 41,417 / "
                   "4,330 / 4,253 (train / validation / test; 15,000 flat + 35,000 panorama), B = 44,930 / 2,550 / 2,520 "
                   "(50,000 flat); no test source in train or validation",
     "Generation took about 3.5 hours (panorama) and 4.5 hours (flat) with 4 processes each. Panorama rims 80–89°, "
     "flat 60–85° (median 74°). The flat pool read on Kaggle was 88,776 photos: IDD detection copy 37,766, "
     "Mapillary 23,000, BDD100K 20,000, IDD-20k 8,010, so the flat images are about 52% IDD, 26% Mapillary, 22% "
     "BDD100K rather than a third each (the scan cap stops only between folders and draws are uniform over the pool)",
     "kaggle_upload/kernel_v3_check; build_gen_kernels.py"),
    ("2026-10-31", "Two v3 datasets of 50,000 for an A/B test of panoramas: A = 15,000 flat + 35,000 panorama "
                   "squares, B = 50,000 flat (BDD100K, IDD, Mapillary); both from the same generator run",
     "User is not convinced panoramas help, so the only difference between A and B is the panoramas. Same "
     "size so B does not lose just by seeing less data. The flat images in A are a 30% draw from every split "
     "of B's flat images; splits stay by source-file hash. Kaggle: fisheye-v3-gen-flat (50,000) and "
     "fisheye-v3-gen-pano (35,000) pushed 2026-10-31; the assemble kernel writes A/ and B/ after both finish",
     "build_gen_kernels.py (ASSEMBLE, write_assemble); kaggle_upload/kernel_v3_assemble"),
    ("2026-10-31", "Panoramas: 147 (108 Poly Haven + 20 Poly Haven found in OpenPano + 19 HDRMaps from OpenPano); "
                   "ambientCG dropped",
     "OpenPano (GeoCalib, ECCV 2024; 749 panoramas, 7.5 GB) is 619 Poly Haven + 130 HDRMaps; road and street "
     "scenes kept by eye, bottoms checked at the widest view (preller_drive dropped: no road). ambientCG files "
     "are 2048 x 1024, half the others, so upscaled and softer (user: drop). Raw-source EDA and a browsable "
     "gallery of every source picture: out/raw_eda (raw_eda.py)",
     "media/pano_ph_extra, media/pano_hdrmaps; _tools/raw_eda.py"),
    ("2026-10-31", "Panorama squares need a rim of at least 80° (PANO_MIN_RIM_DEG)",
     "User: preview #44 (rim 77°) barely bends. Panorama bend now 38–46%, median 42% (street camera 42.7%); "
     "k1–k4 still 8–12% per tenth",
     "lens_v2.PANO_MIN_RIM_DEG; gen_v3 panorama bank"),
    ("2026-10-31", "Flat photos bend as far as their resolution allows: square assumed up to 172° wide while the "
                   "fisheye centre is stretched at most 2x; lens banks per photo-size class and width band, "
                   "balanced in k1–k4 after the limit (lens_v2.FlatLensChooser)",
     "User asked to double the flat bend. Test on the same photos: 172° gives bend 43% but the centre is zoomed "
     "4–7x and turns blocky (sharpness 180–340); 160° gives 35% with 2–3x. Choosing the widest lens per photo "
     "skewed k2 (lowest tenth 5–7%), so balancing is done per size class after the zoom limit. Result: short side "
     "720 bend 26%, 1200 30%, 1400+ 34% (was 24% for all); k1–k4 9–11% per tenth",
     "lens_v2.FlatLensChooser, flat_zoom, FLAT_MAX_ZOOM; gen_v3 lens choice"),
    ("2026-10-31", "Flat photos from BDD100K, IDD and Mapillary Vistas, a third each (IDD from the detection copy "
                   "plus the full-resolution IDD-20k copy sehaj1104/idd20kii); minimum short side back to 720",
     "User: road datasets with vehicles and complex geometry. Flat-only preview (30 images), sharpness median: "
     "BDD100K 241, IDD 386, Mapillary 1096 (street frames 810). BDD100K stays the softest and brings many night "
     "and windshield frames",
     "gen_v3.MIN_FLAT_SIDE; build_gen_kernels.py FLAT_DATASETS; out/v3_preview_flat30"),
    ("2026-10-31", "All Jour 360 street panoramas dropped: 127 panoramas left (108 Poly Haven + 19 ambientCG; "
                   "train 98, validation 14, test 15)",
     "User saw blurred, stretched image bottoms (#5, #12, #15, #16, all Jour). Not the lens (edge stretch "
     "0.82-1.15): with rims of 86-89 deg a level camera sees down to about -75 deg, so the nadir patch "
     "(smeared ground below 46-55 deg) filled 10-20% of the image. Poly Haven and ambientCG rendered at the "
     "widest view looking 5 deg down show clean ground to the rim",
     "media/pano_jour/_excluded; build_gen_kernels.py default panorama folders"),
    ("2026-10-31", "Stronger bending: panorama squares cut 172–179° across (rims 70–89°) and 70% of the dataset "
                   "from panoramas (35,000 panorama + 15,000 flat)",
     "User: bending too weak. New measure (lens_v2.line_bow): sag of the straight line whose nearest point sits "
     "at half the rim radius, in % of the radius; read off the image, so the zoom ambiguity does not affect it. "
     "Street camera 42.7%. It is set almost only by the rim angle (68° about 24%, 80° about 35%, 86° about 43%, "
     "95° about 50%); widening k1 up to +0.22 changed nothing. Flat photos stay at rim 61–75° (bow about 24%) "
     "to stay sharp; panorama squares at 172–179° give bow median about 41–43%, up to 47%. A square cannot pass "
     "about 89°. User chose 70% panorama / 30% flat",
     "lens_v2.PANO_SQUARE_HFOV_DEG, line_bow; synth_v3.SynthConfig.mix_flat; build_gen_kernels.py; eda_v3.py"),
    ("2026-10-31", "Jour panoramas down to 37: 16 more with a car roof or hood and 12 with the cyclist's helmet "
                   "above the nadir patch removed (164 panoramas in total)",
     "With rims up to 89° the bottom of the fisheye sees down to about -75°, so rigs above the patched band "
     "showed. Patching higher would blur a large part of the image bottom, so those images were dropped",
     "media/pano_jour/_excluded/README.txt"),
    ("2026-10-31", "Sharp synthetic images: render at 2x (1280 pixels) with bicubic sampling and shrink to 640, "
                   "panoramas at full 4096 width, no blur or motion blur, camera-style sharpening on half the "
                   "images, JPEG quality 60–95; flat photos need a short side of 900 pixels (BDD100K dropped), "
                   "Mapillary weighted 2:1 over IDD",
     "User: samples must not be soft. Same 80 samples rendered per setting: panoramas reach the street level "
     "once blur is off; flat photos are limited by the source (clean render: BDD100K 108, IDD 223, Mapillary 624, "
     "street frames 809, Laplacian variance). After all changes: flat 588, panorama 1366 (before: 130 and 120). "
     "Cost: 0.52 seconds per image (was 0.22), about 55 minutes per Kaggle kernel with 4 processes",
     "render_v2.REMAP_INTERP; synth_v3 supersample, PANO_W, LOOK; gen_v3.MIN_FLAT_SIDE; build_gen_kernels flat sources"),
    ("2026-10-31", "Loss study result (v1 test set, 15 epochs): TinyViT-21M with the grid loss 11.09 pixels "
                   "mean (median 9.14), DINOv2 ViT-S/14 with the grid loss 11.30 (median 9.05), baseline "
                   "TinyViT-21M 11.93 (median 9.84)",
     "Grid loss lowers the pixel error by 7% for the same model; per-parameter errors rise slightly (the loss "
     "scores the curve, not each k). Both runs picked their last epoch, so neither had finished improving. "
     "DINOv2 runs at 111 frames per second against 79 for TinyViT-21M",
     "models/kout/fisheye-tinyvit-21m-grid-loss, models/kout/fisheye-dinov2-s14-grid-loss"),
    ("2026-10-31", "Fixes from the pre-generation EDA: blur 70% -> 30% of samples (sigma up to 0.8), motion "
                   "blur 15% -> 5%, saturation 0.55–1.1 -> 0.3–0.9, panorama squares 160–176° across, "
                   "panorama split 80 / 10 / 10",
     "EDA of 50,000 simulated labels and 400 rendered images against the street frames. Before -> after: "
     "sharpness median flat 130 -> 266, panorama 120 -> 387 (street 810); saturation 44–47 -> 33–37 (street "
     "21); panorama rims at 84° or more 7.4% -> 12.0%; panorama validation / test scenes 10 / 11 -> 22 / 21. "
     "No rendering holes; k1–k4 even (9.6–10.4% per tenth). Labels stay ambiguous by nature: 74% of lenses "
     "have a lens within 1 pixel (0–70°) whose k differ by more than 1 z, and k4 moves the rim less than "
     "1 pixel in 63% of flat samples, so models are judged by pixel error",
     "_tools/eda_v3.py, out/v3_eda; synth_v3.LOOK; lens_v2.PANO_SQUARE_HFOV_DEG; gen_v3.SPLITS"),
    ("2026-10-31", "Kaggle generation on one account, 4 processes per kernel, plus an assemble kernel "
                   "(fisheye-v3-dataset) whose output is the training dataset",
     "About 4x faster than one process. All on dangnguyenminhduy so the assemble kernel can read both "
     "generator outputs directly (no download or re-upload). Tested end to end locally",
     "build_gen_kernels.py; kaggle_upload/kernel_gen_v3_flat, kernel_gen_v3_pano, kernel_v3_assemble"),
    ("2026-10-31", "Even spread of k1–k4: lenses come from a bank of 200,000 valid lenses per source, "
                   "weighted so each tenth of every k range gets the same share",
     "User idea. Plain sampling gave the lowest tenth of k2 4.2% and of k3 5.0% (target 10%), because "
     "the fold, fx and edge-stretch rules reject more there. After weighting (raking over the four "
     "ranges): 9.6–10.5% per tenth for all four k's, flat and panorama separately; extremes included. "
     "The rules couple the k's, so the k2–k3 correlation rises from -0.42 to -0.65 (a low k2 is only "
     "valid with a high k3). k3 and k4 still only show at wide angles, which is what the panorama squares "
     "add",
     "lens_v2.LensBank; gen_v3.py banks; synth_v3.make_sample(lens=...)"),
    ("2026-10-31", "Panorama squares cut 150–176° across (flat photos stay 135–150°), computed in one step "
                   "from the panorama; rims now 63–74° (flat) and 71–86° (panorama, median 78°)",
     "Tested: a flat photo assumed 172° wide is upsampled 4.5–7.5× at the centre and turns into a blurred "
     "bubble; a panorama square at 172° stays sharp (1.3×) with correct perspective. A flat (pinhole) square "
     "reaches 90° only at infinite size, so about 88° is the limit. Street lens covered again: best v3 "
     "match 0.59 pixels, 0.9% of panorama draws within 3 pixels (flat only: 4.47 pixels, 0%)",
     "lens_v2.PANO_SQUARE_HFOV_DEG; render_v2.fisheye_from_pano_square; k_eda_v1_v3.py"),
    ("2026-10-31", "More panoramas against overfitting: 108 Poly Haven + 19 ambientCG (CC0) + 65 Jour 360 "
                   "street (MIT, Hugging Face) = 192 scenes",
     "ambientCG: 71 HDRIs tagged road / street / city / urban, 19 kept by eye (forest, park, lake, plaza, "
     "tunnel, field path and night removed). Jour: 231 real 360 street photos, 65 kept: most are car-roof "
     "captures (red, white or silver roof fills the ground) or dirt / park paths. Its masks also cover the "
     "road, so they are not used; instead the flat band under the camera (watermark, black or white fill, "
     "starting 46–58° below the horizon, detected per image) and everything under it is replaced by the "
     "ground just above, blurred and faded (nadir patch). Google Street View copy (135k) not used: Google "
     "terms; Mapillary 360 would need a user token",
     "_tools/fetch_ambientcg.py, fetch_jour360.py; synth_v3.nadir_patch; media/pano_acg, media/pano_jour"),
    ("2026-10-31", "On-the-fly augmentation per sample: left-right flip (50%), hue shift ±10° (50%), plus the "
                   "existing camera look; every sample also gets its own heading, pitch, roll and lens",
     "Each of the 25,000 panorama samples is a new view, so augmentation adds variety without stored "
     "copies; it does not add scenes, which is why more panoramas were collected. Lens label unchanged",
     "synth_v3.SynthConfig.flip_p, LOOK hue"),
    ("2026-10-31", "Undistorted check: rims past 75° shown as five flat 90° views (front, left, right, up, "
                   "down, unfolded cube); 75° and below as one view",
     "One flat view of an 80–86° rim streaks at the edges and shrinks the centre. The five faces show "
     "everything with no rim mask and nothing cropped; rays past the lens curve's fold are left black "
     "(they would map back into the image as ghosts)",
     "lens_v2.undistort_cube, undistort_check"),
    ("2026-10-31", "No panorama-to-fisheye renders: every v3 sample is distorted from a square. A "
                   "panorama is first cut into a square pinhole view (random heading, pitch -5 to 20°, "
                   "135–150° across, 2048 pixels), then goes through the flat path",
     "User decision: a fisheye camera captures a square frame before undistortion. All rims are now "
     "63–74° (flat rule). Consequence: the street lens (rim 85.8°) is no longer reachable; best v3 match "
     "4.47 pixels, none within 3 pixels (the panorama renders reached 0.56)",
     "render_v2.square_from_equirect; synth_v3.make_sample; label kind flat or pano_square"),
    ("2026-10-31", "Undistorted check images: the whole distorted frame mapped with its own label, no rim "
                   "mask, black background, no fixed-view crop; the canvas puts the rim at 80% of the "
                   "half-width",
     "User rule. A first version cut at the rim and scaled the canvas to 88° for panorama rims: the scene "
     "shrank to a dot in the middle and the rest was streaks, unusable. With square sources (rim at most "
     "74°) one pinhole view shows the whole picture. Full 1024 pixel copies in out/v3_preview_50/undistorted",
     "lens_v2.undistort_full; gen_v3.py write_preview; sample_strip_v2.undistort_view"),
    ("2026-10-31", "Lens label check, v1 synthetic (v1 test labels, 1,999) against the v3 sampler (20,000 "
                   "flat, 20,000 panorama)",
     "Fixed in v3: fx differs from fy in 98.8% of v1 labels, 0% in v3; v1 rim past 90° (black outer "
     "ring) 17.5%, v3 0%; v1 content covers a median 52.7% of the circle, v3 100%; rim edge stretch "
     "above 1.5 in 69.1% of v1 labels, v3 0%; fx outside 110–320 in 12.3% of v1, v3 0%. Not a v1 "
     "problem in the data: no label folds before 90° (the generated v1 set was already filtered). "
     "Street lens (line-straightening equivalent, any undistorted zoom): best v3 panorama 0.56 pixels, "
     "2.5% of draws within 3 pixels; v3 flat best 4.47 pixels (its rim stops at 63–74°, street rim "
     "85.8°). Median WoodScape lens, horizontal: v3 panorama best 0.58 pixels. WoodScape vertical "
     "axis acts as a narrower lens (fy / fx 1.32 after the squash to 640 × 640) that v3 cannot "
     "produce, so WoodScape evaluation must keep the aspect ratio. Raw k1–k4 ranges of v3 do not "
     "overlap WoodScape or the street solution; only the curve matters (zoom ambiguity)",
     "scripts/_tools/k_eda_v1_v3.py; out/k_eda/k_eda.png, curves.png, summary.csv"),
    ("2026-10-31", "Loss study before the v3 retrain: TinyViT-21M with the grid reprojection loss, and "
                   "DINOv2 ViT-S/14 (registers, all 12 blocks, attention pooling head) with the same loss, "
                   "both on the v1 dataset with the baseline recipe (15 epochs, patience 6, batch 64, 224)",
     "Team proposal: a pixel loss (after LaRecNet Eq. 8) handles correlated k terms of very different "
     "size without hand-set weights. Loss = mean pixel distance between a 32 × 32 grid of ray directions "
     "projected through the predicted and the true lens, divided by 10, plus 0.3 × Huber on z-scored "
     "parameters; checkpoint chosen on validation pixel error. The same pixel error is now reported for "
     "every model: v1 test, TinyViT-21M 11.93 pixels mean (median 9.84), 11M 12.42, 5M 13.22, ResNet-18 "
     "14.65, TinyCNN-224 19.55. DINOv2: backbone learning rate 3e-5, head 6e-4. The better of the two "
     "is then trained with the two remaining seeds",
     "scripts/curv_loss.py, scripts/model_dino.py, build_notebook.py variants 21m_curv and dino_s14"),
    ("2026-10-31", "WoodScape is used for evaluation only, never for training", "User decision", "-"),
    ("2026-10-31", "v3 generator: source images assigned to train / validation / test (90 / 5 / 5) by a "
                   "hash of the file name; 25,000 images per Kaggle kernel (flat on elegantcatfish, "
                   "panorama on dangnguyenminhduy); outputs zipped per split and merged by assemble_v3.py",
     "A scene never appears in two splits (the v1 WoodScape leak). 0.2 seconds per image on CPU, so "
     "about 1.5 hours per kernel. Unreadable or tiny source images are redrawn instead of stopping the "
     "run. Kernels built and tested locally, not started yet (user wants to check 50 images first)",
     "scripts/_tools/gen_v3.py, build_gen_kernels.py, assemble_v3.py; kaggle_upload/kernel_gen_v3_*"),
    ("2026-10-31", "Camera-look augmentation on every v3 image: exposure 0.75–1.45 (clips bright sky), "
                   "gamma 0.8–1.25, haze towards bright grey (half the images, up to 25%), saturation "
                   "0.55–1.1, white balance ±6%, Gaussian blur 0.3–1.3 pixels (70%), motion blur 3–7 "
                   "pixels (15%), noise 1–6 levels (70%), JPEG quality 35–90 (80%)",
     "Matches the street video: overcast, sky often blown out, soft, washed-out colour, compression. "
     "Only per-pixel changes and small isotropic blur, so the lens label stays exact; black outside "
     "the circle is restored afterwards. Every value is stored in the label row",
     "LOOK and look_augment in synth_v3.py"),
    ("2026-10-31", "Road panoramas: 175 Poly Haven panoramas chosen by category (streets, roads, bridges, "
                   "underpasses, parking, rural roads) and tags; 70 removed after viewing; 108 kept",
     "Removed: no drivable road (dirt lots, fields, grass), indoor tunnels and garages, rooftops, "
     "pedestrian-only squares and alleys, waterfronts, night scenes. Also fixed: the rim angle was read "
     "past a fold of the lens curve (gave 110° instead of about 90° for 2 of 50 preview images)",
     "scripts/_tools/fetch_polyhaven.py; media/pano_dl/_excluded/README.txt"),
    ("2026-10-31", "Lenses whose rim is stretched more than 1.5 times the average are redrawn "
                   "(edge stretch = slope of the lens curve at the rim / average slope; equidistant = 1)",
     "User tags (kb_tuner_records.csv, 917 cells; untagged cells of the fx-from-content sweeps counted "
     "as acceptable): 127 of 135 bad cells are beyond 1.5, none of the 6 good ones. Real fisheyes "
     "squeeze the rim rather than stretch it: equisolid 0.79, stereographic 1.57 at 90°, street lens "
     "0.53–0.77. Before the rule 5% of panorama draws were above 2.48; after it the 95th percentile is 1.45",
     "EDGE_STRETCH_MAX in lens_v2.py; readout row and magenta corner mark in kb_tuner.html"),
    ("2026-10-31", "fx outside 110–320 is redrawn instead of clipped",
     "Clipping shrinks or overflows the image circle. In the fixed-fx sweep every cell whose circle "
     "was 10% or more smaller in diameter (about 20% in area) was tagged bad (25 of 25); in the "
     "fx-from-content sweeps 144 of 322 clipped cells were tagged bad",
     "FX_CLAMP in lens_v2.py; cyan corner mark in kb_tuner.html"),
    ("2026-10-31", "Street video, 30 marked lines on 6 frames (no parallel groups yet): rim at 84–86° "
                   "for 1, 2 and 3 k terms, 2.1 pixels RMS, 2.0–2.6 pixels on held-out frames",
     "The zoom is not fixed (1 term: fx 451.7, k1 -0.089; 2 terms: fx 309.6, k1 0.201, k2 -0.059, "
     "1384 frame), but the rim angle agrees. Coverage measured as line straightness of each v3 "
     "sample (rim scaled to the street rim): panorama best 2.22 pixels, 21.5% within 3 pixels; flat "
     "best 3.17 pixels, none within 3, because flat content ends at 64–74°",
     "config/calib_street_m1.json, _m2, _m3; add groups to fix fx"),
    ("2026-10-31", "Street calibration final: EZVIZ E4p, 46 marked lines on 10 frames, rim at 85.8°, "
                   "fx 310.3, k1 0.197, k2 -0.058 (1384 frame; 640 frame fx 143.5), 2.2 pixels RMS",
     "The camera maker publishes no field of view, only a single fisheye lens, wall or ceiling mount "
     "and a 360° view (which implies about 90° at the rim). Fitting with the rim fixed: 84–88° as "
     "good as free (2.20–2.28 pixels), 90° worse (2.47, worst line 6.4), 92° clearly worse (2.76, "
     "worst 8.5), so the lines themselves place the rim. One line (1.00 s) was not straight in the "
     "world and was removed (7.2 pixels). Panorama v3 samples cover it: best 2.29 pixels, 19.5% "
     "within 3 pixels",
     "config/calib_street.json; marks in lines_Street Video 1_rot20ccw_h264 (4).json; tuner preset "
     "Street calibrated"),
    ("2026-10-31", "Automatic line groups tried and not used: fx stays open until a person tags groups "
                   "or the rim angle is known",
     "Vertical and along-road directions were found from the 47 lines (most line planes crossing "
     "them); the camera looks about 25° above level, so image direction cannot be used (a lane line "
     "ahead also runs top to bottom). With 1–3 lines per group per frame one wrong label moves the fit: "
     "alternating grouping and calibration diverged (fx 414, then 1399), and one shared vertical "
     "direction for all frames gave impossible lenses, because the camera tilt changes between frames",
     "scripts/_tools/auto_group_lines.py (labels only, for review)"),
    ("2026-10-31", "Street video re-encoded to H.264 for the browser tools",
     "The original is MPEG-4 Part 2 (OpenCV mp4v), which browsers cannot decode; same 30 frames per "
     "second and 33,731 frames, so marked frame times match the original",
     "Street Video 1_rot20ccw_h264.mp4 (repo root)"),
    ("2026-10-30", "Mix 50/50 flat and panorama; KITTI dropped",
     "k3 and k4 are only visible past about 75°, which only panoramas reach; KITTI square crops are "
     "375 pixels and blurry. Flat sets now BDD100K, Indian Driving Dataset, Mapillary Vistas",
     "SynthConfig.mix_flat; KITTI samples moved to media/flat_dl/_excluded_kitti"),
    ("2026-10-30", "Line-based calibration for any camera: line_marker.html (mark lines, live solve, "
                   "undistorted check) and scripts/calib_lines.py (same solver, marked lines or "
                   "automatic edge chains); undistort_video.py --calib uses the result",
     "Gives a per-camera calibration without the model, the ground truth for the street video, and "
     "a refinement step for the model. Error = pixel distance from the clicks to each line's best "
     "great circle projected back into the image. An angle-ratio cost was tried first and is biased "
     "towards a small fx; interpolating between clicks biased the fit towards straighter lenses",
     "-"),
    ("2026-10-30", "Straight lines fix the lens only up to a zoom (tan of the angle scaled by one "
                   "factor); fx is fixed by parallel line groups or a known rim angle",
     "Synthetic test (45 lines, 0.7 pixel click noise, truth fx 525, k1 -0.205, k2 0.029): lines "
     "only gave fx 303-326 at the same error; with groups fx 522.5, k1 -0.201, k2 0.028; with the "
     "rim angle fx 521.4. Undistortion is right for every member of the family; only true fx and k "
     "need the extra constraint",
     "Groups are tagged per line in the tool (vertical, along road, across road), per frame"),
    ("2026-10-30", "Street video, automatic estimate (zoom not fixed): fx 128.4, k1 0.160, k2 -0.032 "
                   "on the 640 frame, rim at 92°, 0.87 pixel RMS on 612 edge chains of 40 frames",
     "Straight edges come out straight in the check views. The eyeballed k box contains a member of "
     "this lens family (best 0.07 pixels, 30% of draws within 3 pixels), so it covers the camera",
     "config/calib_street_auto.json; confirm with marked lines plus groups"),
    ("2026-10-30", "Sweep grid extended: X and Y up to 100 steps (limit 20,000 cells), two outer axes "
                   "(blocks across, blocks down) so all four k values fit in one view; readout shows "
                   "how many pixels each k term moves the rim",
     "k3 and k4 were the least learned parameters in the old model. At fx 200 their largest v3 "
     "values move the rim 0.7 and 0.0 pixels at 45°, 5.5 and 0.5 at 60°, 26 and 4 at 75°, and 138 "
     "and 34 at 95°. v1 content ended near 60°, so k3 and k4 were almost invisible and could not "
     "be learned; only views past about 75° (panoramas) make them visible",
     "Presets k1 × k2, k3 × k4, all four k in kb_tuner.html"),
    ("2026-10-30", "Tuner sweep grid: one image, one or two parameters stepped over a range",
     "Shows at which value and step a parameter starts to look wrong. With fx recomputed from the "
     "content in every cell, k1 and k2 inside the eyeballed box look almost the same, because fx "
     "absorbs most of the change; with fx fixed, the raw k effect shows",
     "Panel in kb_tuner.html; cells start neutral, a click cycles good / bad / neutral, Save tags adds every tagged cell to the records, shift-click loads a cell into the sliders"),
    ("2026-10-30", "Source chooser: flat, panorama or mix (default mix, 70% flat)",
     "Flat images give real traffic scenes but can only show about 64–73° from the centre; "
     "panoramas show 85–100° but have mostly empty scenes. The mix share is a setting "
     "(SynthConfig.source, mix_flat; also in the tuner)",
     "--source flat|pano|mix and --mix-flat in sample_strip_v3.py"),
    ("2026-10-30", "Flat images: centre square crop (side = shorter edge, long edge trimmed "
                   "equally on both ends)",
     "With the crop edge on the rim the whole circle is filled; a square uses 78% of the source "
     "pixels against 44% for 16:9, and the rectangle leaves black arcs top and bottom (strip 2)",
     "SynthConfig.flat_crop = \"none\""),
    ("2026-10-30", "fx derived from where the content should end, not drawn freely",
     "Stops fx from being too small (content shrinking into the centre). Flat: square crop edge "
     "at 1.00–1.08 × rim with an assumed 135–150° view. Panorama: 85–100° at the rim. Clamped to "
     "110–320",
     "Constants FLAT_HFOV_DEG, FLAT_RHO, PANO_THETA_RIM_DEG, FX_CLAMP in lens_v2.py"),
    ("2026-10-30", "k ranges set by eye (user estimate, to be confirmed): k1 -0.02 to 0.014, "
                   "k2 -0.08 to 0.0115, k3 0 to 0.02, k4 -0.0018 to 0.001",
     "k1 and k2 have the largest visible effect. The box does not overlap WoodScape (k2, k3); "
     "it is close to the equisolid projection and contains street estimate B. 29% of draws fold "
     "before 100°, so folded draws are redrawn",
     "KB_BOX_V3 in lens_v2.py"),
    ("2026-10-30", "Set the lens ranges by eye with an interactive tuner (kb_tuner.html) before "
                   "fixing the sampler",
     "The synthetic sides do not bend enough. The tuner shows why: with the v1 source view "
     "(121° for a 1280 × 720 image) flat content ends at 60.6° from the centre and fills 24% of "
     "the circle, so the strongly bending part of the lens (beyond about 70°) never has content",
     "Records are exported as CSV; nothing in the pipeline reads them automatically"),
    ("2026-10-30", "Do not use WoodScape re-projection for training",
     "Only 55–90% of the circle gets content and the old frame edges appear as polygon cuts",
     "render_v2.fisheye_from_fisheye is kept; switch it back on in the generator"),
    ("2026-10-30", "Panorama source: Poly Haven CC0 HDRIs (tonemapped JPG)",
     "Only a 360° source fills a 160–220° circle with real content; Kaggle has no full street "
     "panoramas (CVUSA is cropped top and bottom; VIGOR and CVACT sit behind request forms)",
     "Any equirectangular folder can be passed with --pano-dir"),
    ("2026-10-30", "Output format: full circle on black, rim radius 230–320 pixels",
     "Matches the target (rim 247 pixels); 320 means the circle touches the frame edge",
     "Change R_RIM_PX in lens_v2.py"),
    ("2026-10-30", "Lens drawn as a curve, then k1–k4 fitted (v2 sampler)",
     "Never folds, follows real projection families (equidistant, equisolid, stereographic, "
     "WoodScape), covers the street video estimate; the WoodScape min–max box does not cover it "
     "below 60°",
     "The v1 sampler (sampler.py) is untouched"),
    ("2026-10-30", "fx = fy; cx, cy fixed at the frame centre",
     "Real lenses have square pixels; the target centre is within 0.5 pixels of the frame centre",
     "Constants in lens_v2.sample_lens"),
    ("2026-10-30", "SynWoodScape not used for training",
     "It uses the exact WoodScape calibrations, so it adds scenes but no lens variety",
     "Possible later as an extra held-out test set"),
    ("2026-10-30", "Street video is the main evaluation",
     "It is the camera the project targets",
     "-"),
]

STRIP_NOTES = [
    "v2 panorama to fisheye looks like the target: full circle, sky, curved horizon, camera roll.",
    "Label check: each v2 sample undistorted with its own label gives straight building and window "
    "edges, so image and label agree.",
    "v2 WoodScape re-projection: 55–90% fill, visible frame cuts, car body dominates. Rejected.",
    "Curves: the v1 sampler spreads far above the target; WoodScape and its min–max box sit above "
    "the target estimate at small angles; the v2 sampler covers the target band.",
]

OPEN_FIXES = [
    "Scene content: Poly Haven scenes are mostly squares, parks and empty roads, with no traffic and "
    "a few non-street scenes (one cliff in this strip). Filter the 288 candidates by tags and a "
    "thumbnail pass; look for a second panorama source with traffic.",
    "Image look: the target is soft, hazy, with a blown-out sky and video compression. Add blur, "
    "JPEG and video compression, noise, exposure and saturation changes.",
    "Rim: the target rim has a slight dark falloff; the vignetting setting needs tuning against it.",
    "Camera pose: pitch currently -5° to 20°, roll ±25°; check against more target frames.",
    "Target calibration is not known (two estimates disagree). Needed for a numeric score.",
]

STRIP2_NOTES = [
    "Centre square crop fills the whole circle; the same draw on the full rectangle leaves black "
    "arcs top and bottom.",
    "Flat samples: fx 212–276, rim at 64–73°. A flat image cannot show past about 75° without "
    "heavy stretching, so flat samples are a narrower fisheye than the target.",
    "Panorama samples: fx 121–270, rim at 90–97°; closest to the target's strong horizon bend.",
    "Label check: flat and panorama samples undistorted with their own label give straight poles "
    "and building edges.",
    "KITTI images are only 375 pixels tall, so the square crop is small and comes out blurry.",
]

KAGGLE = [
    ("2026-10-31", "dangnguyenminhduy/fisheye-tinyvit-21m-grid-loss", "dangnguyenminhduy", "1",
     "TinyViT-21M, grid reprojection loss, v1 dataset, baseline recipe", "Running"),
    ("2026-10-31", "dangnguyenminhduy/fisheye-dinov2-s14-grid-loss", "dangnguyenminhduy", "1",
     "DINOv2 ViT-S/14 registers, 12 blocks, attention pooling, grid loss, v1 dataset", "Running"),
    ("2026-10-30", "elegantcatfish/fisheye-flat-sample-fetch", "elegantcatfish", "1",
     "About 100 random flat images each from BDD100K, KITTI, Indian Driving Dataset and Mapillary "
     "Vistas for the tuner",
     "Saved to FisheyeDistortion/media/flat_dl (git-ignored)"),
    ("2026-10-30", "dangnguyenminhduy/fisheye-v2-sample-fetch", "dangnguyenminhduy", "1",
     "Copy WoodScape and v1 samples; print folder layout",
     "Done. The WoodScape Kaggle copy (subarnadasgupta/woodscapes) has only rgb_images and "
     "instance_annotations, no calibration. 18 v1 test samples with labels fetched"),
]

ACCOUNTS = [("dangnguyenminhduy", "kaggle.json"), ("elegantcatfish", "kaggle1.json")]

NEXT = [
    "User checks the 50 preview images (out/v3_preview_50); then upload the panorama dataset and start "
    "both generator kernels, merge with assemble_v3.py, upload the v3 dataset.",
    "Compare the two grid-loss runs with the baseline on pixel error and per-parameter error; train "
    "the better one with the two remaining seeds.",
    "Retrain on v3; evaluate on the v3 test split, WoodScape (evaluation only) and the street video "
    "(marked-line pixel error with config/calib_street.json as reference).",
    "Mark about 30 lines on about 15 street frames in line_marker.html, with parallel groups in "
    "some frames, to get the street camera's true calibration (fixes the zoom). [done 2026-10-31: "
    "46 lines, rim from the lines]",
    "Check v3 random in the tuner (V key) on flat and panorama images; tighten the k box or the "
    "fx rule where samples look unnatural.",
    "Decide the mix share from strip 2 (default 70% flat).",
    "Tune lenses by eye in kb_tuner.html (flat folder: media/flat_dl, reference folder: "
    "media/street_ref), export the records CSV and send it back; the good records set the new "
    "sampler ranges.",
    "Review this strip and list what to change (team).",
    "Get the target calibration: either record a checkerboard with the same camera, or annotate "
    "about 30 straight lines (poles, building edges, lane lines) on about 15 frames. The score is "
    "then how straight those lines are after undistortion.",
    "Apply the open fixes, render a second strip.",
    "Split WoodScape by calibration so its test score means something.",
    "Generate the full v2 set on Kaggle (both accounts), then retrain the current model as a "
    "baseline before any model change.",
]

FILES = [
    ("FisheyeDistortion/kb_tuner.html", "interactive tuner: random flat image, live Kannala–Brandt "
                                         "sliders, records per parameter or all, CSV export"),
    ("FisheyeDistortion/media/flat_dl/", "flat sample images for the tuner (git-ignored)"),
    ("FisheyeDistortion/media/street_ref/", "12 street video frames at 640 × 640 (git-ignored)"),
    ("FisheyeDistortion/kaggle_upload/kernel_flat_sample_fetch/", "Kaggle flat-sample kernel"),
    ("FisheyeDistortion/line_marker.html", "mark straight lines on any fisheye video or images, "
                                           "calibrate live, check the undistorted view, save JSON"),
    ("FisheyeDistortion/scripts/calib_lines.py", "line calibration solver (marked lines or automatic)"),
    ("FisheyeDistortion/config/calib_street_auto.json", "street video automatic estimate + check image"),
    ("FisheyeDistortion/scripts/_tools/synth_v3.py", "v3 sample maker with the source chooser"),
    ("FisheyeDistortion/scripts/_tools/sample_strip_v3.py", "builds sample strip 2"),
    ("FisheyeDistortion/media/pano_dl/", "12 panoramas at 4096 × 2048 for the tuner (git-ignored)"),
    ("FisheyeDistortion/scripts/_tools/lens_v2.py", "v2 and v3 lens samplers"),
    ("FisheyeDistortion/scripts/_tools/render_v2.py", "panorama and fisheye re-projection renderers"),
    ("FisheyeDistortion/scripts/_tools/sample_strip_v2.py", "builds the sample strip and curves"),
    ("FisheyeDistortion/scripts/_tools/process_log_v2.py", "builds this document"),
    ("FisheyeDistortion/kaggle_upload/kernel_v2_sample_fetch/", "Kaggle sample-fetch kernel"),
    ("FisheyeDistortion/out/v2_samples/", "strip images, curves, samples.csv with every v2 label"),
    ("FisheyeDistortion/scripts/_tools/gen_v3.py", "v3 dataset generator (splits by source, preview sheets)"),
    ("FisheyeDistortion/scripts/_tools/build_gen_kernels.py", "builds the two Kaggle generator kernels"),
    ("FisheyeDistortion/scripts/_tools/assemble_v3.py", "merges generator shards, writes norm_stats.json"),
    ("FisheyeDistortion/scripts/_tools/fetch_polyhaven.py", "downloads the road panoramas"),
    ("FisheyeDistortion/out/v3_preview_50/", "50 preview images, labels, contact sheet, label check"),
    ("FisheyeDistortion/scripts/curv_loss.py", "grid reprojection loss and pixel metric"),
    ("FisheyeDistortion/scripts/model_dino.py", "DINOv2 ViT-S/14 regressor with attention pooling"),
    ("FisheyeDistortion/config/calib_street.json", "final street calibration (46 marked lines)"),
]


# ── docx helpers ─────────────────────────────────────────────────────────────

def shade(cell, hex_fill):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tc.append(sh)


def table(doc, header, rows, widths_cm):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()
    return t


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def figure(doc, path, caption, width_cm=16.5):
    if path.exists():
        doc.add_picture(str(path), width=Cm(width_cm))
        p = doc.add_paragraph(caption)
        p.runs[0].font.size = Pt(9)
        p.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)


# ── build ────────────────────────────────────────────────────────────────────

def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    doc.add_heading("Fisheye dataset v2: process log", 0)
    doc.add_paragraph("Started 2026-10-30. Newest entries at the top of each table.")

    doc.add_heading("1. Goal and scope", 1)
    bullets(doc, GOAL)

    doc.add_heading("2. Decisions log", 1)
    doc.add_paragraph("Every decision with its reason and how to undo it.")
    table(doc, ["Date", "Decision", "Reason", "How to undo"], DECISIONS, [2.2, 4.2, 6.3, 4.3])

    doc.add_heading("3. Evaluation target: street video", 1)
    table(doc, ["Item", "Value"], TARGET, [3.5, 13.5])
    doc.add_paragraph("Calibration estimates on 60 frames (640 frame, rim fixed at 247 pixels, curve "
                      "required to keep increasing up to the rim). The two methods disagree, so the "
                      "target lens is only known to lie in this band:")
    table(doc, ["Method", "fx (pixels)", "k1", "Half-angle at rim"], TARGET_EST, [8.0, 3.0, 2.5, 3.5])

    doc.add_heading("4. Baseline findings (v1 pipeline)", 1)
    doc.add_paragraph("The v1 WoodScape score is memorization, and v1 synthetic images do not look "
                      "like a real fisheye.")
    table(doc, ["#", "Problem", "Evidence", "Effect"], FINDINGS, [0.8, 3.7, 7.5, 5.0])
    doc.add_paragraph("WoodScape Kannala–Brandt range (640 frame): k1 -0.016 to 0.023, k2 0.025 to "
                      "0.077, k3 -0.036 to -0.006, k4 0.001 to 0.006, fx about 167.")
    doc.add_paragraph("SynWoodScape (Sekkat et al., IEEE Robotics and Automation Letters 2022, "
                      "arxiv.org/abs/2203.05056): 80k CARLA images, 1280 × 966, 190°, rendered as 5 "
                      "cube faces and reprojected through the WoodScape polynomial with the exact "
                      "WoodScape calibration. Its cube-face rendering idea is what v2 copies, using "
                      "panoramas instead of a simulator.")

    doc.add_heading("5. Sample strip 1 (2026-10-30)", 1)
    figure(doc, SAMPLES / "strip_compare.jpg",
           "Figure 1. Rows: target street video, v1 synthetic, WoodScape with v1 label, v2 panorama "
           "to fisheye, v2 WoodScape re-projected. Each tile shows its label.")
    figure(doc, SAMPLES / "strip_undistort.jpg",
           "Figure 2. Label check: v2 samples undistorted to a 110° perspective view with their own "
           "labels.")
    figure(doc, SAMPLES / "curves.png",
           "Figure 3. Radius against angle for each sampler. Grey band: street video estimate. "
           "Dashed line: street video rim.")
    doc.add_heading("Observations", 2)
    bullets(doc, STRIP_NOTES)
    doc.add_heading("Open fixes before full generation", 2)
    bullets(doc, OPEN_FIXES)

    doc.add_heading("6. Sample strip 2: v3 sampler (2026-10-30)", 1)
    figure(doc, FISH / "out" / "v3_samples" / "strip_v3.jpg",
           "Figure 4. Rows: target, v3 flat with centre square crop, the same draws on the full "
           "rectangle, v3 panorama, source chooser set to mix (70% flat).")
    figure(doc, FISH / "out" / "v3_samples" / "strip_v3_check.jpg",
           "Figure 5. Label check for v3: undistorted to a 110° perspective view with their own labels.")
    doc.add_heading("Observations", 2)
    bullets(doc, STRIP2_NOTES)

    doc.add_heading("7. Kaggle runs", 1)
    table(doc, ["Date", "Kernel", "Account", "Version", "Purpose", "Result"], KAGGLE,
          [2.0, 3.8, 2.6, 1.4, 3.2, 4.0])
    doc.add_paragraph("Accounts: " + "; ".join(f"{a} ({f})" for a, f in ACCOUNTS) +
                      ". Set KAGGLE_CONFIG_DIR and PYTHONUTF8=1 before using the CLI.")

    doc.add_heading("8. Next steps", 1)
    for it in NEXT:
        doc.add_paragraph(it, style="List Number")

    doc.add_heading("9. Files", 1)
    table(doc, ["Path", "What it is"], FILES, [8.0, 9.0])

    doc.save(OUT)
    print(f"[OK] {OUT}")


if __name__ == "__main__":
    main()
