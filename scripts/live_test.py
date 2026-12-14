"""
CA1 Face Biometrics - live webcam tests with DeepFace (enrolment, authentication, circumvention).

Uses the same main configuration as the FEI tests: ArcFace model, YuNet detector, cosine
distance, threshold 0.68 (accept when distance <= threshold).

Every attempt is scored twice:
  * without liveness  - accepted if a face is found and distance <= threshold
  * with liveness     - additionally requires DeepFace's anti-spoofing (MiniFASNet) to say "real"
so one session gives FRR/FAR with anti-spoofing OFF and ON.

A transaction allows up to --max-attempts tries (default 3). Several failed tries count as ONE
failure, as the CA1 brief requires. The transaction stops early once accepted with liveness on.

Privacy (GDPR): only face embeddings (numbers) are stored, in --data (default: a folder in your
user profile, NOT OneDrive). No photos are saved unless you press S in the camera window to take a
screenshot for the report. Menu option X deletes all enrolled templates when the tests are finished.

Usage:
    python live_test.py                      (webcam 0)
    python live_test.py --camera 1           (another webcam)
    python live_test.py --data D:\\CA1_live_data --threshold 0.68
Test without a camera (each capture takes the next image from a folder, no window):
    python live_test.py --source some_folder --headless
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ATTACK_TYPES = [
    "Zero-effort (other subject)", "Same gender/age impostor", "Lookalike / relative",
    "Printed photo", "Printed photo – eyes cut", "Phone screen photo", "Tablet video replay",
    "Morphed image", "Makeup / disguise", "Mask", "Other",
]
CONDITIONS = [
    "Normal indoor light", "Low light", "Strong side light / backlight", "Glasses on",
    "Glasses off", "Far from camera (~1.5 m)", "Head turned ~30 deg", "Different day",
    "Hat / hood", "Face mask (medical)",
]
LOG_HEAD = ["timestamp", "kind", "txn_id", "attempt", "claimed_id", "presenter", "attack_type",
            "condition", "face_found", "face_confidence", "distance", "is_real", "antispoof_score",
            "accepted_no_liveness", "accepted_with_liveness", "threshold", "model", "detector", "notes"]


# ---------------------------------------------------------------- capture sources
class Camera:
    def __init__(self, index):
        import cv2
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f"Could not open webcam {index}. Close other apps using it or try --camera 1.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class FolderSource:
    """Test source: each read() returns the next image from a folder (sorted by name)."""
    def __init__(self, folder):
        import cv2
        self.cv2 = cv2
        self.files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                            if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if not self.files:
            sys.exit(f"No images in {folder}")
        self.i = 0

    def read(self):
        f = self.files[self.i % len(self.files)]
        self.i += 1
        print(f"    [test source] {os.path.basename(f)}")
        return self.cv2.imread(f)

    def close(self):
        pass


# ---------------------------------------------------------------- helpers
def ask(prompt, choices=None, default=None, allow_blank=False):
    """Console prompt. choices = list of strings -> returns the chosen string."""
    if choices:
        for k, c in enumerate(choices, 1):
            print(f"   {k:>2}. {c}")
    while True:
        suffix = f" [{default}]" if default else ""
        try:
            v = input(f"{prompt}{suffix}: ").strip()
        except EOFError:
            sys.exit("\nInput closed - exiting.")
        if not v and default is not None:
            v = str(default)
        if not v and allow_blank:
            return ""
        if choices:
            if v.isdigit() and 1 <= int(v) <= len(choices):
                return choices[int(v) - 1]
            if v in choices:
                return v
            if v and not v.isdigit():
                return v  # free text ("Other")
            print("   Please type the number of an option.")
            continue
        if v:
            return v


class LiveTester:
    def __init__(self, args):
        from deepface import DeepFace
        from deepface.modules import verification
        import cv2
        self.DF, self.ver, self.cv2 = DeepFace, verification, cv2
        self.args = args
        self.model, self.detector, self.thr = args.model, args.detector, args.threshold
        os.makedirs(args.data, exist_ok=True)
        os.makedirs(os.path.join(args.data, "screenshots"), exist_ok=True)
        self.ppath = os.path.join(args.data, "participants.json")
        self.lpath = os.path.join(args.data, "live_log.csv")
        self.participants = json.load(open(self.ppath, encoding="utf-8")) if os.path.exists(self.ppath) else {}
        if not os.path.exists(self.lpath):
            with open(self.lpath, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(LOG_HEAD)
        self.src = FolderSource(args.source) if args.source else Camera(args.camera)
        self.condition = CONDITIONS[0]
        print("Loading models (first run downloads them) ...", flush=True)
        warm = self.src.read() if args.source else None
        if warm is not None:
            self.analyse(warm)
            self.src.i = 0
        print("Ready.\n")

    # ---------- persistence
    def save_participants(self):
        json.dump(self.participants, open(self.ppath, "w", encoding="utf-8"), indent=1)

    def log(self, **row):
        row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
        row.setdefault("threshold", self.thr)
        row.setdefault("model", self.model)
        row.setdefault("detector", self.detector)
        with open(self.lpath, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row.get(k, "") for k in LOG_HEAD])

    def next_id(self, prefix):
        n = 0
        if os.path.exists(self.lpath):
            for r in csv.DictReader(open(self.lpath, encoding="utf-8")):
                if r["txn_id"].startswith(prefix):
                    n = max(n, int(r["txn_id"][len(prefix):]))
        return f"{prefix}{n + 1:04d}"

    # ---------- capture + analysis
    def overlay(self, frame, title):
        cv2 = self.cv2
        view = frame.copy()
        cv2.putText(view, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(view, f"Condition: {self.condition}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(view, "SPACE capture | S screenshot | ESC cancel", (20, view.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return view

    def screenshot(self, view):
        p = os.path.join(self.args.data, "screenshots", f"{datetime.now():%Y%m%d_%H%M%S}.jpg")
        self.cv2.imwrite(p, view)
        print(f"    screenshot saved: {p}")

    def opencv_gui_ok(self):
        """True if this OpenCV build can open windows (the 'headless' build cannot)."""
        if getattr(self, "_gui", None) is None:
            try:
                self.cv2.namedWindow("_test")
                self.cv2.destroyWindow("_test")
                self._gui = True
            except Exception:
                self._gui = False
                print("    (OpenCV has no window support - using the Tkinter preview window instead)")
        return self._gui

    def capture_tk(self, title):
        """Fallback preview window using Tkinter (comes with Python)."""
        import tkinter as tk
        from PIL import Image, ImageTk
        cv2 = self.cv2
        state = {"frame": None, "view": None, "result": None}
        root = tk.Tk()
        root.title("CA1 live test - SPACE capture | S screenshot | ESC cancel")
        label = tk.Label(root)
        label.pack()

        def tick():
            f = self.src.read()
            if f is not None:
                state["frame"] = f
                state["view"] = self.overlay(f, title)
                im = Image.fromarray(cv2.cvtColor(state["view"], cv2.COLOR_BGR2RGB))
                im.thumbnail((1024, 600))
                photo = ImageTk.PhotoImage(im)
                label.configure(image=photo)
                label.image = photo
            root.after(30, tick)

        def key(event):
            k = event.keysym.lower()
            if k == "space" and state["frame"] is not None:
                state["result"] = state["frame"]
                root.destroy()
            elif k == "escape":
                root.destroy()
            elif k == "s" and state["view"] is not None:
                self.screenshot(state["view"])

        root.bind("<Key>", key)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        tick()
        root.lift()
        root.attributes("-topmost", True)
        root.after(800, lambda: root.attributes("-topmost", False))
        root.focus_force()
        root.mainloop()
        return state["result"]

    def capture(self, title):
        """Show the live preview; SPACE captures, S saves a screenshot, ESC cancels."""
        if self.args.headless:
            return self.src.read()
        if not self.opencv_gui_ok():
            return self.capture_tk(title)
        cv2 = self.cv2
        win = "CA1 live test - SPACE capture | S screenshot | ESC cancel"
        frame = None
        while True:
            frame = self.src.read()
            if frame is None:
                continue
            view = self.overlay(frame, title)
            cv2.imshow(win, view)
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                cv2.destroyWindow(win)
                return None
            if k in (ord("s"), ord("S")):
                self.screenshot(view)
            if k == 32:
                cv2.destroyWindow(win)
                cv2.waitKey(1)
                return frame

    def analyse(self, frame):
        """Return dict: face_found, conf, embedding, is_real, spoof_score, error."""
        out = {"face_found": False, "conf": None, "embedding": None, "is_real": None, "spoof": None, "error": ""}
        try:
            faces = self.DF.extract_faces(frame, detector_backend=self.detector, enforce_detection=True,
                                          anti_spoofing=True)
            f = max(faces, key=lambda x: x["facial_area"]["w"] * x["facial_area"]["h"])
            out["is_real"] = bool(f.get("is_real"))
            out["spoof"] = round(float(f.get("antispoof_score", 0)), 4)
            reps = self.DF.represent(frame, model_name=self.model, detector_backend=self.detector,
                                     enforce_detection=True, align=True)
            r = max(reps, key=lambda x: x["facial_area"]["w"] * x["facial_area"]["h"])
            out.update(face_found=True, conf=round(float(r.get("face_confidence") or 0), 3), embedding=r["embedding"])
            if len(reps) > 1:
                out["error"] = f"{len(reps)} faces in frame - largest used"
        except ValueError as exc:
            out["error"] = "no face detected" if "detected" in str(exc).lower() else str(exc)[:120]
        except Exception as exc:
            out["error"] = str(exc).replace("\n", " ")[:120]
        return out

    # ---------- operations
    def enrol(self):
        pid = ask("Participant ID", default=f"L{len(self.participants) + 1:03d}")
        if pid in self.participants and ask(f"{pid} already enrolled. Re-enrol? (y/n)", default="n").lower() != "y":
            return
        consent = ask("Consent form reference (e.g. CF-01)", allow_blank=True, default="")
        gender = ask("Gender (self-reported, optional: M/F/Other)", allow_blank=True, default="")
        notes = ask("Notes (glasses, beard, etc. - optional)", allow_blank=True, default="")
        txn = self.next_id("LE")
        print(f"\nEnrolment {txn} for {pid}: look straight at the camera, neutral expression.")
        for a in range(1, self.args.max_attempts + 1):
            frame = self.capture(f"ENROL {pid} - attempt {a}/{self.args.max_attempts}")
            if frame is None:
                print("    cancelled")
                return
            r = self.analyse(frame)
            ok = r["face_found"] and (r["conf"] or 0) * 100 >= self.args.min_quality
            self.log(kind="enrol", txn_id=txn, attempt=a, claimed_id=pid, presenter=pid, condition=self.condition,
                     face_found="Y" if r["face_found"] else "N", face_confidence=r["conf"],
                     is_real=r["is_real"], antispoof_score=r["spoof"], accepted_no_liveness="Y" if ok else "N",
                     accepted_with_liveness="Y" if ok and r["is_real"] else "N", notes=r["error"])
            print(f"    attempt {a}: {'PASS' if ok else 'FAIL'}  (face {'found' if r['face_found'] else 'NOT found'}, "
                  f"confidence {r['conf']}, liveness {'real' if r['is_real'] else 'spoof?' if r['is_real'] is False else '-'}) {r['error']}")
            if ok:
                self.participants[pid] = {"embedding": r["embedding"], "model": self.model, "detector": self.detector,
                                          "quality": r["conf"], "consent": consent, "gender": gender, "notes": notes,
                                          "enrolled": datetime.now().isoformat(timespec="seconds"),
                                          "enrol_txn": txn, "attempts": a}
                self.save_participants()
                print(f"    {pid} ENROLLED on attempt {a}.\n")
                return
        print(f"    {pid}: FAILURE TO ENROL after {self.args.max_attempts} attempts.\n")

    def pick_participant(self, prompt):
        if not self.participants:
            print("    Nobody is enrolled yet.")
            return None
        while True:
            p = ask(prompt, choices=sorted(self.participants))
            if p in self.participants:
                return p
            print(f"    '{p}' is not enrolled.")

    def transaction(self, kind):
        claimed = self.pick_participant("Claimed identity (who the system is asked to verify)")
        if not claimed:
            return
        if kind == "genuine":
            presenter, attack = claimed, ""
            prefix, title = "LG", f"VERIFY {claimed} (genuine)"
        else:
            attack = ask("Attack type", choices=ATTACK_TYPES)
            presenter = ask("Presented by (person ID / description, e.g. L002 or 'printed photo of L001')")
            prefix, title = "LI", f"ATTACK on {claimed}: {attack}"
        txn = self.next_id(prefix)
        template = self.participants[claimed]["embedding"]
        print(f"\n{txn}: {title} | condition: {self.condition}")
        acc_off = acc_on = False
        for a in range(1, self.args.max_attempts + 1):
            frame = self.capture(f"{title} - attempt {a}/{self.args.max_attempts}")
            if frame is None:
                print("    cancelled")
                break
            r = self.analyse(frame)
            dist = round(float(self.ver.find_cosine_distance(r["embedding"], template)), 4) if r["face_found"] else None
            m = dist is not None and dist <= self.thr
            live_ok = m and r["is_real"] is True
            acc_off |= m
            acc_on |= live_ok
            self.log(kind=kind, txn_id=txn, attempt=a, claimed_id=claimed, presenter=presenter, attack_type=attack,
                     condition=self.condition, face_found="Y" if r["face_found"] else "N", face_confidence=r["conf"],
                     distance=dist, is_real=r["is_real"], antispoof_score=r["spoof"],
                     accepted_no_liveness="Y" if m else "N", accepted_with_liveness="Y" if live_ok else "N",
                     notes=r["error"])
            print(f"    attempt {a}: distance {dist}  -> {'MATCH' if m else 'no match'} | anti-spoofing: "
                  f"{'real' if r['is_real'] else 'SPOOF' if r['is_real'] is False else '-'} ({r['spoof']}) "
                  f"-> with liveness {'ACCEPT' if live_ok else 'REJECT'} {r['error']}")
            if acc_on:
                break
        verdict = lambda x: "ACCEPTED" if x else "REJECTED"
        print(f"    {txn} result: liveness OFF {verdict(acc_off)} | liveness ON {verdict(acc_on)}\n")

    def set_condition(self):
        self.condition = ask("Condition for the next attempts", choices=CONDITIONS, default=self.condition)

    def summary(self):
        rows = list(csv.DictReader(open(self.lpath, encoding="utf-8")))
        print(f"\nEnrolled: {', '.join(sorted(self.participants)) or 'nobody'}")
        for kind in ("enrol", "genuine", "impostor"):
            txns = {r["txn_id"] for r in rows if r["kind"] == kind}
            print(f"  {kind:<9} transactions: {len(txns)}")
        print(f"Log: {self.lpath}\n")

    def delete_templates(self):
        if ask("Delete ALL enrolled face templates (the attempt log is kept)? type DELETE", default="no") == "DELETE":
            self.participants = {}
            self.save_participants()
            print("    Templates deleted.\n")

    def run(self):
        menu = {"1": ("Enrol a participant", self.enrol),
                "2": ("Genuine authentication attempt (FRR)", lambda: self.transaction("genuine")),
                "3": ("Impostor / spoof attempt (FAR)", lambda: self.transaction("impostor")),
                "4": ("Set condition (lighting, glasses, distance...)", self.set_condition),
                "5": ("Summary", self.summary),
                "X": ("Delete all enrolled templates (GDPR clean-up)", self.delete_templates),
                "Q": ("Quit", None)}
        while True:
            print(f"=== CA1 live test | {self.model}+{self.detector} | threshold {self.thr} | condition: {self.condition} ===")
            for k, (label, _) in menu.items():
                print(f"  {k}. {label}")
            c = ask("Choose").upper()
            if c == "Q":
                break
            if c in menu:
                menu[c][1]()
        self.src.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(os.path.expanduser("~"), "CA1_live_data"),
                    help="where templates and the attempt log are stored (keep it OUT of OneDrive)")
    ap.add_argument("--model", default="ArcFace")
    ap.add_argument("--detector", default="yunet")
    ap.add_argument("--threshold", type=float, default=0.68)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--min-quality", type=float, default=0, help="minimum detector confidence x100 to enrol")
    ap.add_argument("--source", help="TEST: folder of images used instead of the webcam")
    ap.add_argument("--headless", action="store_true", help="TEST: no preview window (captures immediately)")
    args = ap.parse_args()
    LiveTester(args).run()


if __name__ == "__main__":
    main()
