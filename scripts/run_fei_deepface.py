"""
CA1 Face Biometrics - batch test runner for the FEI face database using DeepFace
(open-source; https://github.com/serengil/deepface).

For each configuration (recognition model + face detector):
1. ENROLMENT / EXTRACTION: detect the face in every FEI image (200 subjects x 14) and
   compute its embedding. No face found = failure to enrol / acquire. The detector's
   face confidence (x100) is recorded as the quality score.
2. GENUINE (FRR): cosine distance between every image of a subject and that subject's
   enrolment image (image 11, frontal neutral).
3. IMPOSTOR (FAR): cosine distance between each subject's image 12 (frontal smiling)
   and the image-11 enrolment of every OTHER subject (200 x 199 = 39,800).
4. IDENTIFICATION: rank of the correct subject when image 12 is searched against all
   enrolled image-11 templates (1:N, lowest distance = best match).

Scores are DISTANCES: lower = more similar. A comparison is accepted when
distance <= threshold. Distances are computed with DeepFace's own
find_cosine_distance on the embeddings DeepFace.represent returns, which is exactly
what DeepFace.verify does internally, but each image is processed only once.

Optional: --gender estimates each subject's gender from image 11 with DeepFace.analyze
(used only for the same-gender vs different-gender FAR breakdown).

Usage:
    python run_fei_deepface.py --fei "..\\FEI Brazil faces" --out results_deepface
    python run_fei_deepface.py --fei ... --configs ArcFace:yunet ArcFace:opencv Facenet512:yunet --gender
"""
import argparse
import csv
import json
import os
import pickle
import platform
import sys
import time
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ENROL_IMAGE = 11
IMPOSTOR_PROBE_IMAGE = 12
IMAGE_LABELS = {
    1: "Profile ~90 deg (turned left)", 2: "Turned ~70 deg left", 3: "Turned ~50 deg left",
    4: "Turned ~30 deg left", 5: "Turned ~10 deg left", 6: "Turned ~10 deg right",
    7: "Turned ~30 deg right", 8: "Turned ~50 deg right", 9: "Turned ~70 deg right",
    10: "Profile ~90 deg (turned right)", 11: "Frontal, neutral", 12: "Frontal, smiling",
    13: "Frontal, brighter light", 14: "Frontal, dark light",
}


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def find_subjects(fei_dir, limit):
    subjects = set()
    for name in os.listdir(fei_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() == ".jpg" and "-" in stem:
            s, n = stem.split("-", 1)
            if s.isdigit() and n.isdigit():
                subjects.add(int(s))
    subjects = sorted(subjects)
    return subjects[:limit] if limit else subjects


class OutOfTime(Exception):
    pass


def run_config(DeepFace, verification, fei, subjects, model, detector, outdir, deadline):
    """Process one configuration; writes <outdir>/<cfg>_*.csv and returns its info dict.

    Progress is cached in <cfg>_cache.pkl, so an interrupted run resumes where it stopped.
    Raises OutOfTime when the --time-budget is used up (cache saved first).
    """
    cfg = f"{model}+{detector}"
    done_flag = os.path.join(outdir, f"{cfg}.done")
    if os.path.exists(done_flag):
        log(f"{cfg}: already complete, skipping")
        return json.load(open(done_flag, encoding="utf-8"))
    log(f"===== Configuration {cfg} =====")
    threshold = float(verification.find_threshold(model, "cosine"))

    cache_path = os.path.join(outdir, f"{cfg}_cache.pkl")
    cache = pickle.load(open(cache_path, "rb")) if os.path.exists(cache_path) else {"rows": {}, "emb": {}, "secs": 0.0}
    rows, emb = cache["rows"], cache["emb"]
    total = len(subjects) * 14
    if rows:
        log(f"  resuming: {len(rows)}/{total} images already processed")
    t0 = time.time()
    todo = [(s, i) for s in subjects for i in range(1, 15) if (s, i) not in rows]
    for k, (s, i) in enumerate(todo, 1):
        if deadline and time.time() > deadline:
            cache["secs"] += time.time() - t0
            pickle.dump(cache, open(cache_path, "wb"))
            log(f"  {cfg}: paused at {len(rows)}/{total} images (time budget) - run again to continue")
            raise OutOfTime()
        fname = f"{s}-{i:02d}.jpg"
        t = time.time()
        det, q, err = "N", "", ""
        try:
            reps = DeepFace.represent(os.path.join(fei, fname), model_name=model,
                                      detector_backend=detector, enforce_detection=True, align=True)
            best = max(reps, key=lambda r: r["facial_area"]["w"] * r["facial_area"]["h"])
            emb[(s, i)] = best["embedding"]
            det = "Y"
            q = round(float(best.get("face_confidence") or 0) * 100)
        except ValueError as exc:
            err = "no face detected" if "detected" in str(exc).lower() else str(exc)[:150]
        except Exception as exc:
            err = str(exc).replace("\n", " ")[:150]
        rows[(s, i)] = [cfg, s, i, IMAGE_LABELS[i], fname, det, q, "", "", "", int((time.time() - t) * 1000), err]
        if k % 140 == 0:
            rate = k / (time.time() - t0)
            log(f"  {cfg}: {len(rows)}/{total} images ({rate:.2f} img/s)")
    cache["secs"] += time.time() - t0
    pickle.dump(cache, open(cache_path, "wb"))
    with open(os.path.join(outdir, f"{cfg}_extraction.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for key in sorted(rows):
            w.writerow(rows[key])
    t_ext = cache["secs"]
    log(f"  {cfg}: {len(emb)} embeddings from {total} images ({t_ext / 60:.1f} min processing)")

    dist = verification.find_cosine_distance
    with open(os.path.join(outdir, f"{cfg}_genuine.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for s in subjects:
            e = emb.get((s, ENROL_IMAGE))
            if e is None:
                continue
            for i in range(1, 15):
                if i == ENROL_IMAGE:
                    continue
                p = emb.get((s, i))
                w.writerow([cfg, s, ENROL_IMAGE, i, IMAGE_LABELS[i], "Y" if p is not None else "N",
                            "" if p is None else round(float(dist(p, e)), 4)])

    gallery = [s for s in subjects if (s, ENROL_IMAGE) in emb]
    with open(os.path.join(outdir, f"{cfg}_impostor.csv"), "w", newline="", encoding="utf-8") as fi, \
         open(os.path.join(outdir, f"{cfg}_identification.csv"), "w", newline="", encoding="utf-8") as fd:
        wi, wd = csv.writer(fi), csv.writer(fd)
        for p in subjects:
            probe = emb.get((p, IMPOSTOR_PROBE_IMAGE))
            if probe is None:
                wd.writerow([cfg, p, IMPOSTOR_PROBE_IMAGE, "", "", "", "", "probe not acquired"])
                continue
            scores = {g: round(float(dist(probe, emb[(g, ENROL_IMAGE)])), 4) for g in gallery}
            for g, d in scores.items():
                if g != p:
                    wi.writerow([cfg, p, IMPOSTOR_PROBE_IMAGE, g, d])
            top_s, top_d = min(scores.items(), key=lambda kv: kv[1])
            if p in scores:
                rank = 1 + sum(1 for g, d in scores.items() if g != p and d < scores[p])
                wd.writerow([cfg, p, IMPOSTOR_PROBE_IMAGE, scores[p], top_s, top_d, rank, "Y" if rank == 1 else "N"])
            else:
                wd.writerow([cfg, p, IMPOSTOR_PROBE_IMAGE, "", top_s, top_d, "", "not enrolled"])

    info = {"config": cfg, "model": model, "detector": detector, "distance_metric": "cosine",
            "default_threshold": threshold, "templates": len(emb), "images": total,
            "extraction_minutes": round(t_ext / 60, 1)}
    json.dump(info, open(done_flag, "w", encoding="utf-8"), indent=2)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fei", required=True)
    ap.add_argument("--out", default="results_deepface")
    ap.add_argument("--configs", nargs="+", default=["ArcFace:yunet", "ArcFace:opencv", "Facenet512:yunet"],
                    help="model:detector pairs; the first is the main configuration")
    ap.add_argument("--gender", action="store_true", help="estimate gender from image 11 (DeepFace.analyze)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time-budget", type=int, default=0,
                    help="stop after this many seconds (progress is saved; run again to resume). 0 = no limit")
    args = ap.parse_args()

    from deepface import DeepFace
    from deepface.modules import verification
    import deepface

    os.makedirs(args.out, exist_ok=True)
    subjects = find_subjects(args.fei, args.limit)
    if not subjects:
        sys.exit(f"No FEI images found in {args.fei}")
    log(f"{len(subjects)} subjects in {args.fei}")

    deadline = time.time() + args.time_budget if args.time_budget else 0
    cfg_infos = []
    try:
        for c in args.configs:
            model, detector = c.split(":")
            cfg_infos.append(run_config(DeepFace, verification, args.fei, subjects, model, detector, args.out, deadline))
    except OutOfTime:
        sys.exit(3)

    # optional gender estimate (main detector), cached
    gender = {}
    gpath = os.path.join(args.out, "gender.csv")
    if args.gender:
        if os.path.exists(gpath):
            gender = {int(r["subject"]): r for r in csv.DictReader(open(gpath, encoding="utf-8"))}
        if len(gender) < len(subjects):
            det = args.configs[0].split(":")[1]
            log(f"Estimating gender from image 11 ({len(gender)}/{len(subjects)} done) ...")
            new = not os.path.exists(gpath)
            with open(gpath, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["subject", "gender", "confidence"])
                for s in subjects:
                    if s in gender:
                        continue
                    if deadline and time.time() > deadline:
                        log("  gender paused (time budget) - run again to continue")
                        sys.exit(3)
                    try:
                        a = DeepFace.analyze(os.path.join(args.fei, f"{s}-11.jpg"), actions=["gender"],
                                             detector_backend=det, enforce_detection=True, silent=True)[0]
                        g = {"Man": "M", "Woman": "F"}.get(a["dominant_gender"], "")
                        conf = round(max(a["gender"].values()))
                    except Exception:
                        g, conf = "", ""
                    gender[s] = {"gender": g, "confidence": conf}
                    w.writerow([s, g, conf]); f.flush()
            log("  gender done")

    # merge per-config files into the combined CSVs fill_workbook.py reads
    heads = {
        "extraction": ["config", "subject", "image", "image_label", "file", "detected", "quality",
                       "gender_est", "gender_confidence", "yaw_measured", "ms", "error"],
        "genuine": ["config", "subject", "enrol_image", "probe_image", "probe_label", "probe_detected", "score"],
        "impostor": ["config", "probe_subject", "probe_image", "claimed_subject", "score"],
        "identification": ["config", "probe_subject", "probe_image", "genuine_score", "top1_subject",
                           "top1_score", "rank_of_genuine", "rank1_correct"],
    }
    for kind, head in heads.items():
        with open(os.path.join(args.out, f"{kind}.csv"), "w", newline="", encoding="utf-8") as fo:
            w = csv.writer(fo); w.writerow(head)
            for ci in cfg_infos:
                for row in csv.reader(open(os.path.join(args.out, f"{ci['config']}_{kind}.csv"), encoding="utf-8")):
                    if kind == "extraction" and gender:
                        g = gender.get(int(row[1]), {})
                        row[7], row[8] = g.get("gender", ""), g.get("confidence", "")
                    w.writerow(row)

    def ver(pkg):
        try:
            from importlib.metadata import version
            return version(pkg)
        except Exception:
            return None

    info = {
        "engine": "DeepFace",
        "finished": datetime.now().isoformat(timespec="seconds"),
        "deepface_version": getattr(deepface, "__version__", None) or ver("deepface"),
        "tensorflow_version": ver("tensorflow") or ver("tensorflow-cpu"),
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "machine": f"{platform.machine()}, {os.cpu_count()} CPU threads",
        "fei_folder": os.path.abspath(args.fei),
        "subjects": len(subjects),
        "configs": cfg_infos,
        "score_type": "Distance",
        "enrol_image": ENROL_IMAGE,
        "impostor_probe_image": IMPOSTOR_PROBE_IMAGE,
        "gender_estimated": bool(gender),
    }
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8"), indent=2)
    log(f"All done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
