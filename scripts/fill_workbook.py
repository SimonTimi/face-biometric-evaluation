"""
Load the CSV results from run_fei_tests.py into the CA1 results workbook.

    python fill_workbook.py --results results --template "..\\CA1_Face_Biometric_Test.xlsx"
                            --out "..\\CA1_Face_Biometric_Test_FEI_results.xlsx"

The template is never modified; a new workbook is written to --out.
Main sheets (Enrolment, Genuine, Impostor) use the FIRST yaw configuration in the
run (SDK default, 15 deg). Every configuration is kept in the 'FEI ...' raw-data
sheets and compared on the 'FEI Analysis' sheet.
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from datetime import date

from openpyxl import load_workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

F = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(name=F, bold=True, color="FFFFFF", size=10)
BODY = Font(name=F, size=10)
DATA = Font(name=F, size=10, color="0000FF")
CALC = Font(name=F, size=10, color="000000")
SUB = Font(name=F, bold=True, size=11, color="1F3864")
TITLE = Font(name=F, bold=True, size=14, color="1F3864")
NOTE = Font(name=F, italic=True, size=9, color="595959")
NOFILL = PatternFill(fill_type=None)
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

MAX_ROW = 100004  # formula ranges cover data rows 5..100004
PROBES_MAIN = [12, 13, 14, 5, 6]  # genuine probes for the headline FRR
TH = "Settings!$B$18"
Q = "Settings!$B$14"
STYPE = "Settings!$B$17"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def header(ws, row, cols, widths=None):
    for i, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=i, value=c)
        cell.font, cell.fill, cell.alignment, cell.border = HDR_FONT, HDR_FILL, CENTER, BOX
    ws.row_dimensions[row].height = 32
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w


def put(ws, r, c, v, font=DATA, fmt=None):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font, cell.border = font, BOX
    cell.fill = NOFILL
    if fmt:
        cell.number_format = fmt
    return cell


def raw_sheet(wb, name, title, note, rows, cols):
    ws = wb.create_sheet(name)
    ws["A1"], ws["A1"].font = title, TITLE
    ws["A2"], ws["A2"].font = note, NOTE
    header(ws, 4, cols, [12] * len(cols))
    for r, row in enumerate(rows, 5):
        for c, v in enumerate(row, 1):
            ws.cell(row=r, column=c, value=v).font = BODY
    ws.freeze_panes = "A5"
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality-threshold", type=int, default=None,
                    help="Enrolment quality threshold (default: the SDK's default faces_quality_threshold)")
    args = ap.parse_args()

    R = args.results
    info = json.load(open(os.path.join(R, "run_info.json"), encoding="utf-8"))
    ext = read_csv(os.path.join(R, "extraction.csv"))
    gen = read_csv(os.path.join(R, "genuine.csv"))
    imp = read_csv(os.path.join(R, "impostor.csv"))
    idn = read_csv(os.path.join(R, "identification.csv"))
    for rows in (ext, gen, imp, idn):
        for r_ in rows:
            r_["cfg"] = r_.get("config") or r_.get("max_yaw")
    if "configs" in info:
        yaws = [c["config"] for c in info["configs"]]
    else:
        yaws = [str(y) for y in info["yaw_settings"]]
    main_yaw = yaws[0]
    DIST = info.get("score_type") == "Distance"
    ACC, REJ = ("<=", ">") if DIST else (">=", "<")
    engine = info.get("engine", "VeriLook")

    qdef = num(info.get("sdk_defaults", {}).get("faces_quality_threshold")) if not DIST else 0
    qthr = args.quality_threshold if args.quality_threshold is not None else (qdef if qdef is not None else 0)

    # lookups for the main configuration
    E = {(int(r["subject"]), int(r["image"])): r for r in ext if r["cfg"] == main_yaw}
    subjects = sorted({s for s, _ in E})

    def passes(s, i):
        r = E.get((s, i))
        return r is not None and r["detected"] == "Y" and (num(r["quality"]) or 0) >= qthr

    gender = {s: (E[(s, 11)]["gender_est"] if (s, 11) in E else "") for s in subjects}
    enrolled = {s for s in subjects if passes(s, 11)}  # matching uses the image-11 template

    wb = load_workbook(args.template)
    anomalies = []  # (sheet, row id, description, cause, action)

    # ---------------- Settings ----------------
    st = wb["Settings"]
    eng = info.get("engine_settings", {}).get(main_yaw, {})
    vals = {
        5: "Neurotechnology VeriLook (Biometric SDK 2025.2 trial) via pynsdk Python package",
        6: f"pynsdk {info.get('pynsdk_version', '')}; Python {info.get('python', '')}",
        7: "run_fei_tests.py + fill_workbook.py (custom batch scripts using the nsdk API)",
        8: "30-day trial",
        9: info.get("os", ""),
        10: info.get("machine", ""),
        12: eng.get("faces_template_size", info.get("template_size", "")),
        13: eng.get("faces_matching_speed", ""),
        14: qthr,
        15: "Not used for FEI still images",
        16: "n/a - every comparison scored with matching threshold 0",
    }
    if DIST:
        mc = info["configs"][0]
        vals = {
            5: "DeepFace (open-source face recognition framework, Python)",
            6: f"deepface {info.get('deepface_version', '')}; TensorFlow {info.get('tensorflow_version', '')}; Python {info.get('python', '')}",
            7: "run_fei_deepface.py + fill_workbook.py (custom batch scripts using the DeepFace API)",
            8: "Free / open source (MIT); models downloaded automatically",
            9: info.get("os", ""),
            10: info.get("machine", ""),
            12: f"Recognition model: {mc['model']} (cosine distance)",
            13: f"Face detector: {mc['detector']}",
            14: qthr,
            15: "anti_spoofing option (used for live spoof tests only)",
            16: "n/a - every comparison scored",
            17: "Distance",
            18: mc["default_threshold"],
        }
        st.cell(row=18, column=3, value=f"DeepFace's pre-tuned threshold for {mc['model']} + cosine. Accept when distance <= threshold.")
    for r, v in vals.items():
        st.cell(row=r, column=2, value=v)
    st.cell(row=14, column=3, value=(f"Minimum detector face confidence x100 for enrolment (0 = any detected face). "
                                     if DIST else f"Enrolment quality threshold applied to FEI results (SDK default = {qdef}). ")
            + "Change it here and FTE recalculates on the FEI Analysis sheet.")
    st.cell(row=21, column=1, value="Main configuration" if DIST else "Maximum yaw (main config)").font = Font(name=F, size=10)
    c = st.cell(row=21, column=2, value=main_yaw if DIST else int(main_yaw)); c.font = DATA; c.border = BOX
    st.cell(row=21, column=3, value=("model+detector. " if DIST else "Faces.MaximalYaw. ") + "Other configurations tested: " + ", ".join(yaws[1:])).font = NOTE
    st.cell(row=22, column=1, value="FEI run date").font = Font(name=F, size=10)
    c = st.cell(row=22, column=2, value=info.get("started", info.get("finished", ""))); c.font = DATA; c.border = BOX
    # Settings rows 24+ hold the attack-type list; leave untouched.

    # ---------------- Subjects ----------------
    sb = wb["Subjects"]
    for i, s in enumerate(subjects):
        r = 5 + i
        sb.cell(row=r, column=1, value=f"S{s:03d}").font = BODY
        row = [ "Dataset", "FEI", f"{s}-01.jpg ... {s}-14.jpg", gender[s], "19-40 (FEI range)", "",
                "n/a (public dataset)",
                f"Gender estimated by {engine} from image 11 (confidence {E.get((s, 11), {}).get('gender_confidence', '')})"]
        for c, v in enumerate(row, 2):
            put(sb, r, c, v)

    # ---------------- Enrolment ----------------
    en = wb["Enrolment"]
    for i, s in enumerate(subjects):
        r = 5 + i
        put(en, r, 2, f"S{s:03d}")
        put(en, r, 3, f"{s}-11.jpg (re-presented with {s}-12, {s}-13)")
        put(en, r, 4, "Frontal neutral; attempts 2-3 use the next frontal images")
        put(en, r, 5, qthr)
        used_q = ""
        for a, img in enumerate((11, 12, 13)):
            res = "Pass" if passes(s, img) else "Fail"
            put(en, r, 6 + a, res)
            if res == "Pass":
                used_q = num(E[(s, img)]["quality"])
                break
        for a2 in range(a + 1, 3):
            put(en, r, 6 + a2, None)
        put(en, r, 12, used_q)
        note = ""
        if not passes(s, 11):
            e11 = E.get((s, 11), {})
            why = e11.get("error") or f"quality {e11.get('quality')} < threshold {qthr}"
            note = f"Image 11 failed ({why}). Excluded from genuine/impostor matching."
            aid = f"A{len(anomalies) + 1:03d}"
            anomalies.append(("Enrolment", f"E{i + 1:04d}", f"S{s:03d} image 11 not enrolled: {why}",
                              "Pose/lighting/quality of the frontal image", note))
            put(en, r, 14, aid)
        put(en, r, 15, note)
        for c in range(1, 16):
            en.cell(row=r, column=c).fill = NOFILL

    # ---------------- Genuine ----------------
    ge = wb["Genuine (FRR)"]
    G = {(int(r["subject"]), int(r["probe_image"])): r for r in gen if r["cfg"] == main_yaw}
    labels = {int(r["image"]): r["image_label"] for r in ext}
    r = 5
    n = 0
    for s in subjects:
        if s not in enrolled:
            continue
        for p in PROBES_MAIN:
            g = G.get((s, p))
            if g is None:
                continue
            n += 1
            put(ge, r, 1, f"G{n:04d}", BODY)
            put(ge, r, 2, f"S{s:03d}")
            put(ge, r, 3, f"{s}-11.jpg")
            put(ge, r, 4, f"{s}-{p:02d}.jpg")
            put(ge, r, 5, "Dataset")
            put(ge, r, 6, labels.get(p, ""))
            put(ge, r, 7, "FEI (2005-06)")
            put(ge, r, 8, 1)
            if g["probe_detected"] == "Y":
                put(ge, r, 9, float(g["score"]) if DIST else num(g["score"]))
                put(ge, r, 13, None)
            else:
                put(ge, r, 9, 2 if DIST else 0)
                aid = f"A{len(anomalies) + 1:03d}"
                anomalies.append(("Genuine (FRR)", f"G{n:04d}", f"Probe {s}-{p:02d}.jpg: no face template",
                                  "Failure to acquire on probe", ("Scored 2 (max distance)" if DIST else "Scored 0") + " - counted as a false reject"))
                put(ge, r, 12, aid)
                put(ge, r, 13, f"Probe not acquired - scored {2 if DIST else 0} (false reject)")
            ge.cell(row=r, column=10, value=f'=IF(I{r}="","",IF(IF({STYPE}="Distance",I{r}<={TH},I{r}>={TH}),"Accept","False Reject"))').font = CALC
            ge.cell(row=r, column=11, value=f'=IF(B{r}="","",IFERROR(INDEX(Subjects!$E:$E,MATCH(B{r},Subjects!$A:$A,0)),""))').font = Font(name=F, size=10, color="008000")
            for c in range(1, 14):
                ge.cell(row=r, column=c).fill = NOFILL
            r += 1

    # ---------------- Impostor ----------------
    im = wb["Impostor (FAR)"]
    im.cell(row=4, column=13, value="Same est. gender?")
    im.cell(row=4, column=13).font, im.cell(row=4, column=13).fill = HDR_FONT, HDR_FILL
    im.cell(row=4, column=13).alignment = CENTER
    im.column_dimensions["M"].width = 11
    rows_imp = [x for x in imp if x["cfg"] == main_yaw and int(x["claimed_subject"]) in enrolled]
    rows_imp.sort(key=lambda x: (int(x["probe_subject"]), int(x["claimed_subject"])))
    top_imp = sorted(rows_imp, key=lambda x: float(x["score"] or 0), reverse=not DIST)[:5]
    top_keys = {(x["probe_subject"], x["claimed_subject"]) for x in top_imp}
    for k, x in enumerate(rows_imp):
        r = 5 + k
        p, g = int(x["probe_subject"]), int(x["claimed_subject"])
        im.cell(row=r, column=1, value=f"I{k + 1:05d}").font = BODY
        im.cell(row=r, column=2, value=f"S{g:03d}").font = DATA
        im.cell(row=r, column=3, value=f"S{p:03d}").font = DATA
        im.cell(row=r, column=4, value="Zero-effort (other subject)").font = DATA
        im.cell(row=r, column=5, value=f"{p}-12.jpg").font = DATA
        im.cell(row=r, column=6, value="Off").font = DATA
        im.cell(row=r, column=7, value="Dataset").font = DATA
        im.cell(row=r, column=8, value=1).font = DATA
        im.cell(row=r, column=9, value=(float(x["score"]) if DIST else num(x["score"]))).font = DATA
        im.cell(row=r, column=10, value=f'=IF(I{r}="","",IF(IF({STYPE}="Distance",I{r}<={TH},I{r}>={TH}),"False Accept","Reject"))').font = CALC
        same = "Y" if gender.get(p) and gender.get(p) == gender.get(g) else ("N" if gender.get(p) and gender.get(g) else "")
        im.cell(row=r, column=13, value=same).font = DATA
        if (x["probe_subject"], x["claimed_subject"]) in top_keys:
            aid = f"A{len(anomalies) + 1:03d}"
            anomalies.append(("Impostor (FAR)", f"I{k + 1:05d}",
                              f"{'Low impostor distance' if DIST else 'High impostor score'} {x['score']}: S{p:03d} (image 12) vs S{g:03d} template",
                              "Look-alike pair / similar appearance - inspect both images",
                              "One of the 5 closest impostor matches; check whether it is accepted at the operating threshold"))
            im.cell(row=r, column=11, value=aid).font = DATA
        for c in range(1, 13):
            im.cell(row=r, column=c).fill = NOFILL
    n_imp_rows = len(rows_imp)

    # identification failures -> anomalies
    for x in idn:
        if x["cfg"] == main_yaw and x["rank1_correct"] == "N":
            anomalies.append(("FEI Identification", f"S{int(x['probe_subject']):03d}",
                              f"Rank-1 identification error: S{int(x['probe_subject']):03d} image 12 best matched "
                              f"S{int(x['top1_subject']):03d} (score {x['top1_score']} vs genuine {x['genuine_score']}, rank {x['rank_of_genuine']})",
                              "Impostor template scored higher than the genuine one", "Reported in identification results"))

    # ---------------- threshold sweep values for distance scores ----------------
    if DIST:
        sw = wb["Threshold Sweep"]
        sw["B4"] = "Nominal FAR (VeriLook only)"
        for k in range(21):
            sw.cell(row=5 + k, column=1, value=round(0.05 * k, 2)).number_format = "0.00"
            sw.cell(row=5 + k, column=2, value=None)
        sw["L5"].number_format = "0.00"
        wb["Summary"]["D15"].number_format = "0.00"
        sw["K9"] = "Distance scores: accept when distance <= threshold (Settings: Score type = Distance)."
        sw["K9"].font = NOTE

    # ---------------- extend formula ranges ----------------
    for name in ("Summary", "Threshold Sweep"):
        ws = wb[name]
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("=") and "20004" in cell.value:
                    cell.value = cell.value.replace("$20004", f"${MAX_ROW}")

    # ---------------- raw data sheets ----------------
    raw_sheet(wb, "FEI Extraction", "FEI raw extraction results (all configurations)",
              "One row per image per configuration. Source: extraction.csv",
              [[x["cfg"], int(x["subject"]), int(x["image"]), x["image_label"], x["file"], x["detected"],
                num(x["quality"]), x["gender_est"], num(x["gender_confidence"]),
                float(x["yaw_measured"]) if x["yaw_measured"] not in ("", None) else None, num(x["ms"]), x["error"]]
               for x in ext],
              ["Config", "Subject", "Image", "Image label", "File", "Detected", "Quality", "Gender (est.)",
               "Gender conf.", "Yaw measured", "Time (ms)", "Error"])
    raw_sheet(wb, "FEI Genuine (all)", "FEI raw genuine scores - every image vs own image-11 template",
              "Includes all subjects with an image-11 template (no quality threshold). Source: genuine.csv",
              [[x["cfg"], int(x["subject"]), int(x["enrol_image"]), int(x["probe_image"]), x["probe_label"],
                x["probe_detected"], (float(x["score"]) if DIST and x["score"] else num(x["score"]))] for x in gen],
              ["Config", "Subject", "Enrol image", "Probe image", "Probe label", "Probe detected", "Score"])
    raw_sheet(wb, "FEI Impostor (all)", "FEI raw impostor scores - image 12 vs every other subject's image-11 template, all configurations",
              "Source: impostor.csv", [[x["cfg"], int(x["probe_subject"]), int(x["claimed_subject"]),
                                        float(x["score"]) if DIST else num(x["score"])] for x in imp],
              ["Config", "Probe subject", "Claimed subject", "Score"])
    raw_sheet(wb, "FEI Identification", "FEI 1:N identification - image 12 vs all image-11 templates",
              "Rank of the genuine template among all enrolled templates. Source: identification.csv",
              [[x["cfg"], int(x["probe_subject"]), (float(x["genuine_score"]) if DIST and x["genuine_score"] else num(x["genuine_score"])), num(x["top1_subject"]),
                (float(x["top1_score"]) if DIST and x["top1_score"] else num(x["top1_score"])), num(x["rank_of_genuine"]), x["rank1_correct"]] for x in idn],
              ["Config", "Probe subject", "Genuine score", "Top-1 subject", "Top-1 score", "Rank of genuine", "Rank-1 correct"])

    # ---------------- FEI Analysis ----------------
    fa = wb.create_sheet("FEI Analysis", 2)
    fa["A1"], fa["A1"].font = "FEI Analysis - effect of pose, lighting, expression and settings", TITLE
    fa["A2"], fa["A2"].font = ("All figures are formulas over the FEI raw sheets. Operating threshold and quality "
                               "threshold come from Settings."), NOTE
    fa.column_dimensions["A"].width = 30
    for col in "BCDEFGHIJKLM":
        fa.column_dimensions[col].width = 13
    EXT = "'FEI Extraction'!"
    last_e = 4 + len(ext)
    rngE = lambda c: f"{EXT}${c}$5:${c}${last_e}"

    # per-configuration decision thresholds (main config linked to Settings)
    fa["O4"], fa["O4"].font = "Decision threshold per configuration (editable)", SUB
    for i, h in enumerate(["Config", "Threshold"]):
        c = fa.cell(row=5, column=15 + i, value=h); c.font, c.fill, c.alignment, c.border = HDR_FONT, HDR_FILL, CENTER, BOX
    cfg_thr = {}
    defaults = {c["config"]: c.get("default_threshold") for c in info.get("configs", [])}
    for j, y in enumerate(yaws):
        r = 6 + j
        put(fa, r, 15, y if DIST else int(y), BODY)
        if j == 0:
            put(fa, r, 16, f"={TH}", Font(name=F, size=10, color="008000"), "0.00" if DIST else "0")
        else:
            put(fa, r, 16, defaults.get(y, None) if DIST else f"={TH}", DATA if DIST else Font(name=F, size=10, color="008000"), "0.00" if DIST else "0")
        cfg_thr[y] = f"$P${r}"
    fa.cell(row=6 + len(yaws), column=15, value="Main config follows Settings!B18; others default to the model's pre-tuned DeepFace threshold." if DIST else "All configurations use Settings!B18.").font = NOTE
    fa.column_dimensions["O"].width = 18; fa.column_dimensions["P"].width = 11

    # A. extraction / FTE by image and yaw setting
    fa["A4"], fa["A4"].font = "A. Template creation (FTE) by image and configuration", SUB
    cols = ["Image"]
    for y in yaws:
        cols += [f"Detected % ({y})", f"FTE % at quality thr. ({y})", f"Mean quality ({y})"]
    header(fa, 5, cols)
    Qc = lambda y: f'"{y}"'
    for k in range(14):
        r = 6 + k
        img = k + 1
        put(fa, r, 1, f"{img:02d} - {labels.get(img, '')}", BODY)
        for j, y in enumerate(yaws):
            c0 = 2 + j * 3
            tot = f'COUNTIFS({rngE("A")},{Qc(y)},{rngE("C")},{img})'
            det = f'COUNTIFS({rngE("A")},{Qc(y)},{rngE("C")},{img},{rngE("F")},"Y")'
            okq = f'COUNTIFS({rngE("A")},{Qc(y)},{rngE("C")},{img},{rngE("F")},"Y",{rngE("G")},">="&{Q})'
            put(fa, r, c0, f"=IF({tot}=0,\"\",{det}/{tot})", CALC, "0.0%")
            put(fa, r, c0 + 1, f"=IF({tot}=0,\"\",1-{okq}/{tot})", CALC, "0.0%")
            put(fa, r, c0 + 2, f'=IFERROR(AVERAGEIFS({rngE("G")},{rngE("A")},{Qc(y)},{rngE("C")},{img},{rngE("F")},"Y"),"")', CALC, "0.0")
    ch = LineChart(); ch.title = "FTE by FEI image (pose / lighting)"; ch.y_axis.title = "FTE"; ch.y_axis.number_format = "0%"
    for j, y in enumerate(yaws):
        ch.add_data(Reference(fa, min_col=3 + j * 3, min_row=5, max_row=19), titles_from_data=True)
    ch.set_categories(Reference(fa, min_col=1, min_row=6, max_row=19)); ch.height = 9; ch.width = 20
    fa.add_chart(ch, "A64")

    # B. genuine FRR by probe image at the operating threshold
    GEN = "'FEI Genuine (all)'!"
    last_g = 4 + len(gen)
    rngG = lambda c: f"{GEN}${c}$5:${c}${last_g}"
    fa["A22"], fa["A22"].font = "B. Genuine FRR by probe image at each configuration's threshold (probe vs own image-11 template)", SUB
    cols = ["Probe image"]
    for y in yaws:
        cols += [f"Attempts ({y})", f"Probe not acquired ({y})", f"FRR ({y})"]
    header(fa, 23, cols)
    probe_imgs = [i for i in range(1, 15) if i != 11]
    for k, img in enumerate(probe_imgs):
        r = 24 + k
        put(fa, r, 1, f"{img:02d} - {labels.get(img, '')}", BODY)
        for j, y in enumerate(yaws):
            c0 = 2 + j * 3
            att = f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{img})'
            nd = f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{img},{rngG("F")},"N")'
            low = f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{img},{rngG("F")},"Y",{rngG("G")},"{REJ}"&{cfg_thr[y]})'
            put(fa, r, c0, f"={att}", CALC, "#,##0")
            put(fa, r, c0 + 1, f"={nd}", CALC, "#,##0")
            put(fa, r, c0 + 2, f"=IF({att}=0,\"\",({nd}+{low})/{att})", CALC, "0.0%")
    ch2 = BarChart(); ch2.title = "FRR by probe image at operating threshold"; ch2.y_axis.number_format = "0%"
    for j, y in enumerate(yaws):
        ch2.add_data(Reference(fa, min_col=4 + j * 3, min_row=23, max_row=23 + len(probe_imgs)), titles_from_data=True)
    ch2.set_categories(Reference(fa, min_col=1, min_row=24, max_row=23 + len(probe_imgs))); ch2.height = 9; ch2.width = 20
    fa.add_chart(ch2, "H64")

    # C. rank-1 identification
    IDN = "'FEI Identification'!"
    last_i = 4 + len(idn)
    rngI = lambda c: f"{IDN}${c}$5:${c}${last_i}"
    fa["A40"], fa["A40"].font = "C. 1:N identification (image 12 searched against all image-11 templates)", SUB
    header(fa, 41, ["Config", "Probes searched", "Rank-1 correct", "Rank-1 identification rate"])
    for j, y in enumerate(yaws):
        r = 42 + j
        put(fa, r, 1, y if DIST else int(y), BODY)
        put(fa, r, 2, f'=COUNTIFS({rngI("A")},{Qc(y)},{rngI("G")},"Y")+COUNTIFS({rngI("A")},{Qc(y)},{rngI("G")},"N")', CALC, "#,##0")
        put(fa, r, 3, f'=COUNTIFS({rngI("A")},{Qc(y)},{rngI("G")},"Y")', CALC, "#,##0")
        put(fa, r, 4, f"=IF(B{r}=0,\"\",C{r}/B{r})", CALC, "0.00%")

    # D. FAR same vs different estimated gender
    IMP = "'Impostor (FAR)'!"
    rngM = lambda c: f"{IMP}${c}$5:${c}${MAX_ROW}"
    fa["A47"], fa["A47"].font = "D. Zero-effort FAR by estimated gender pairing (main configuration)", SUB
    header(fa, 48, ["Pairing", "Impostor attempts", "False accepts", "FAR", "Mean impostor score / distance"])
    for k, (lab, v) in enumerate((("Same estimated gender", "Y"), ("Different estimated gender", "N"))):
        r = 49 + k
        put(fa, r, 1, lab, BODY)
        put(fa, r, 2, f'=COUNTIFS({rngM("M")},"{v}",{rngM("I")},"<>")', CALC, "#,##0")
        put(fa, r, 3, f'=COUNTIFS({rngM("M")},"{v}",{rngM("J")},"False Accept")', CALC, "#,##0")
        put(fa, r, 4, f"=IF(B{r}=0,\"\",C{r}/B{r})", CALC, "0.000%")
        put(fa, r, 5, f'=IFERROR(AVERAGEIFS({rngM("I")},{rngM("M")},"{v}"),"")', CALC, "0.0")

    # E. score distributions
    GS = f"'Genuine (FRR)'!$I$5:$I${MAX_ROW}"
    IS = f"'Impostor (FAR)'!$I$5:$I${MAX_ROW}"
    fa["G40"], fa["G40"].font = "E. Score distribution (main sheets)", SUB
    header_cells = ["Score from", "Score to", "Genuine %", "Impostor %"]
    for i, h in enumerate(header_cells):
        c = fa.cell(row=41, column=7 + i, value=h); c.font, c.fill, c.alignment, c.border = HDR_FONT, HDR_FILL, CENTER, BOX
    bins = [round(0.05 * k, 2) for k in range(25)] if DIST else list(range(0, 200, 10)) + [200]
    for k in range(len(bins) - 1):
        r = 42 + k
        lo, hi = bins[k], bins[k + 1]
        put(fa, r, 7, lo, BODY); put(fa, r, 8, hi if k < len(bins) - 2 else 100000, BODY)
        put(fa, r, 9, f'=IF(COUNT({GS})=0,"",COUNTIFS({GS},">="&G{r},{GS},"<"&H{r})/COUNT({GS}))', CALC, "0.0%")
        put(fa, r, 10, f'=IF(COUNT({IS})=0,"",COUNTIFS({IS},">="&G{r},{IS},"<"&H{r})/COUNT({IS}))', CALC, "0.0%")
    last_bin = 42 + len(bins) - 2
    put(fa, last_bin + 2, 7, "Genuine mean / " + ("max" if DIST else "min"), BODY)
    put(fa, last_bin + 2, 9, f"=IFERROR(AVERAGE({GS}),\"\")", CALC, "0.000" if DIST else "0.0"); put(fa, last_bin + 2, 10, f"=IFERROR({'MAX' if DIST else 'MIN'}({GS}),\"\")", CALC, "0.000" if DIST else "0")
    put(fa, last_bin + 3, 7, "Impostor mean / " + ("min" if DIST else "max"), BODY)
    put(fa, last_bin + 3, 9, f"=IFERROR(AVERAGE({IS}),\"\")", CALC, "0.000" if DIST else "0.0"); put(fa, last_bin + 3, 10, f"=IFERROR({'MIN' if DIST else 'MAX'}({IS}),\"\")", CALC, "0.000" if DIST else "0")
    ch3 = BarChart(); ch3.title = "Genuine vs impostor score distribution"; ch3.y_axis.number_format = "0%"
    ch3.add_data(Reference(fa, min_col=9, min_row=41, max_row=last_bin), titles_from_data=True)
    ch3.add_data(Reference(fa, min_col=10, min_row=41, max_row=last_bin), titles_from_data=True)
    ch3.set_categories(Reference(fa, min_col=7, min_row=42, max_row=last_bin)); ch3.height = 9; ch3.width = 20
    fa.add_chart(ch3, "A82")
    # F. per-configuration headline comparison at each configuration's own threshold
    IMA = "'FEI Impostor (all)'!"
    last_m = 4 + len(imp)
    rngA = lambda c: f"{IMA}${c}$5:${c}${last_m}"
    fa["O12"], fa["O12"].font = "F. Configuration comparison (each at its own threshold)", SUB
    hdr_f = ["Config", "Threshold", "FTE (image 11)", "FRR (probes 12,13,14,05,06)", "FAR (zero-effort)", "Rank-1 ID rate"]
    for i, h in enumerate(hdr_f):
        c = fa.cell(row=13, column=15 + i, value=h); c.font, c.fill, c.alignment, c.border = HDR_FONT, HDR_FILL, CENTER, BOX
    fa.row_dimensions[13].height = 42
    for col in "QRST":
        fa.column_dimensions[col].width = 14
    for j, y in enumerate(yaws):
        r = 14 + j
        t = cfg_thr[y]
        put(fa, r, 15, y if DIST else int(y), BODY)
        put(fa, r, 16, f"={t}", CALC, "0.00" if DIST else "0")
        tot11 = f'COUNTIFS({rngE("A")},{Qc(y)},{rngE("C")},11)'
        ok11 = f'COUNTIFS({rngE("A")},{Qc(y)},{rngE("C")},11,{rngE("F")},"Y",{rngE("G")},">="&{Q})'
        put(fa, r, 17, f"=IF({tot11}=0,\"\",1-{ok11}/{tot11})", CALC, "0.0%")
        att = "+".join(f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{p})' for p in PROBES_MAIN)
        nd = "+".join(f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{p},{rngG("F")},"N")' for p in PROBES_MAIN)
        lo = "+".join(f'COUNTIFS({rngG("A")},{Qc(y)},{rngG("D")},{p},{rngG("F")},"Y",{rngG("G")},"{REJ}"&{t})' for p in PROBES_MAIN)
        put(fa, r, 18, f"=IF(({att})=0,\"\",({nd}+{lo})/({att}))", CALC, "0.0%")
        ia = f'COUNTIFS({rngA("A")},{Qc(y)})'
        iacc = f'COUNTIFS({rngA("A")},{Qc(y)},{rngA("D")},"{ACC}"&{t})'
        put(fa, r, 19, f"=IF({ia}=0,\"\",{iacc}/{ia})", CALC, "0.00%")
        put(fa, r, 20, f"=D{42 + j}", CALC, "0.0%")
    fa.cell(row=14 + len(yaws), column=15, value="FAR uses every impostor pair for that configuration; FTE uses the quality threshold on Settings.").font = NOTE

    fa["A62"], fa["A62"].font = "Charts", SUB

    # ---------------- Anomalies ----------------
    an = wb["Anomalies"]
    for c in range(1, 8):
        an.cell(row=5, column=c, value=None).fill = NOFILL
    for k, (sheet, rid, desc, cause, action) in enumerate(anomalies):
        r = 5 + k
        for c, v in enumerate([f"A{k + 1:03d}", sheet, rid, str(date.today()), desc, cause, action], 1):
            put(an, r, c, v)

    # ---------------- ReadMe note ----------------
    rm = wb["ReadMe"]
    r = rm.max_row + 2
    rm.cell(row=r, column=1, value="FEI RESULTS").font = SUB
    rm.cell(row=r, column=2, value=(
        f"Loaded {date.today()} from {os.path.abspath(R)} ({engine}). {len(subjects)} subjects; main configuration = "
        f"{main_yaw}; enrolment quality threshold {qthr}. Genuine sheet = probes {PROBES_MAIN} vs image 11; "
        f"Impostor sheet = image 12 vs every other subject's image-11 template ({n_imp_rows:,} rows). "
        "Add live-subject rows BELOW the FEI rows.")).font = BODY
    rm.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")

    wb.move_sheet("FEI Analysis", offset=0)
    from openpyxl.workbook.properties import CalcProperties
    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    wb.save(args.out)
    print(f"Saved {args.out}: {len(subjects)} subjects, {len(enrolled)} enrolled, "
          f"{n} genuine rows, {n_imp_rows} impostor rows, {len(anomalies)} anomalies")


if __name__ == "__main__":
    main()
