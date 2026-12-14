"""
Add the live webcam test results (live_test.py) to the CA1 results workbook.

    python add_live_to_workbook.py --data "%USERPROFILE%\\CA1_live_data"
        --workbook "..\\CA1_Face_Biometric_Test_DeepFace_results.xlsx"
        --out "..\\CA1_Face_Biometric_Test_FINAL.xlsx"

The input workbook (FEI results) is not changed: a new workbook is written, so you can re-run this
after every live session and always get one complete file.

What is added (below the FEI rows, so all Summary / Threshold Sweep formulas include them):
  * Subjects     - one row per participant (L001...), Source = Live
  * Enrolment    - one row per enrolment transaction (up to 3 attempts)
  * Genuine      - one row per genuine transaction; score = best (lowest) distance over its attempts
                   (decision with anti-spoofing OFF, like the FEI tests)
  * Impostor     - one row per impostor / spoof transaction (anti-spoofing OFF)
  * Live Attempts     - every single attempt from the log (raw data)
  * Live Transactions - one row per transaction with the liveness-OFF and liveness-ON decisions
  * Live Liveness     - FAR / FRR with anti-spoofing OFF vs ON, per attack type, plus APCER / BPCER
  * Anomalies    - live false rejects, accepted attacks, failures to enrol
"""
import argparse
import csv
import json
import os
from collections import OrderedDict

from openpyxl import load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

F = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(name=F, bold=True, color="FFFFFF", size=10)
BODY = Font(name=F, size=10)
DATA = Font(name=F, size=10, color="0000FF")
CALC = Font(name=F, size=10, color="000000")
LINK = Font(name=F, size=10, color="008000")
SUB = Font(name=F, bold=True, size=11, color="1F3864")
TITLE = Font(name=F, bold=True, size=14, color="1F3864")
NOTE = Font(name=F, italic=True, size=9, color="595959")
NOFILL = PatternFill(fill_type=None)
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
TH, STYPE, Q = "Settings!$B$18", "Settings!$B$17", "Settings!$B$14"
MAXD = 2.0
NON_PAD = {"Zero-effort (other subject)", "Same gender/age impostor", "Lookalike / relative", "Makeup / disguise"}  # distance used when no usable face was captured (always rejected)


def first_empty(ws, col, start=5):
    r = start
    while ws.cell(row=r, column=col).value not in (None, ""):
        r += 1
    return r


def put(ws, r, c, v, font=DATA, fmt=None):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font, cell.border, cell.fill = font, BOX, NOFILL
    if fmt:
        cell.number_format = fmt
    return cell


def header(ws, row, cols, widths=None):
    for i, h in enumerate(cols, 1):
        c = ws.cell(row=row, column=i, value=h)
        c.font, c.fill, c.alignment, c.border = HDR_FONT, HDR_FILL, CENTER, BOX
    ws.row_dimensions[row].height = 34
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.expanduser("~"), "CA1_live_data"))
    ap.add_argument("--workbook", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log = list(csv.DictReader(open(os.path.join(args.data, "live_log.csv"), encoding="utf-8")))
    ppath = os.path.join(args.data, "participants.json")
    people = json.load(open(ppath, encoding="utf-8")) if os.path.exists(ppath) else {}
    if not log:
        raise SystemExit("The live log is empty - run live_test.py first.")

    # optional manual corrections (relabelled attempts etc.), kept next to the log
    cpath = os.path.join(args.data, "corrections.json")
    n_corr = 0
    if os.path.exists(cpath):
        corr = json.load(open(cpath, encoding="utf-8"))
        for c in corr.get("transactions", []):
            for r in log:
                if r["txn_id"] == c["txn_id"]:
                    r.update(c.get("set", {}))
                    if c.get("note"):
                        r["notes"] = (r["notes"] + "; " if r["notes"] else "") + c["note"]
                    if c.get("new_txn_id"):
                        r["txn_id"] = c["new_txn_id"]
                    n_corr += 1
        for pid, upd in corr.get("participants", {}).items():
            people.setdefault(pid, {}).update(upd)
        print(f"Applied {n_corr} attempt corrections from {cpath}")

    # group attempts into transactions (in order)
    txns = OrderedDict()
    for r in log:
        txns.setdefault(r["txn_id"], []).append(r)

    wb = load_workbook(args.workbook)
    if wb["Settings"]["B17"].value != "Distance":
        raise SystemExit("This workbook is not in Distance mode - use the DeepFace results workbook.")
    anomalies = []

    # ---------------- Subjects ----------------
    sb = wb["Subjects"]
    ids = sorted({r["claimed_id"] for r in log if r["kind"] == "enrol"} | set(people))
    r0 = first_empty(sb, 2)  # first row with no Source value
    for k, pid in enumerate(ids):
        r = r0 + k
        p = people.get(pid, {})
        put(sb, r, 1, pid, BODY)
        for c, v in enumerate(["Live", "Webcam (live_test.py)", f"template only - enrolled {p.get('enrolled', '')}",
                               p.get("gender", ""), "", p.get("notes", ""), p.get("consent", ""),
                               "" if p else "Not currently enrolled (failed to enrol or template deleted)"], 2):
            put(sb, r, c, v)

    # ---------------- Enrolment ----------------
    en = wb["Enrolment"]
    r = first_empty(en, 2)
    n_en = 0
    for txn, rows in txns.items():
        if rows[0]["kind"] != "enrol":
            continue
        n_en += 1
        put(en, r, 1, txn, BODY)
        put(en, r, 2, rows[0]["claimed_id"])
        put(en, r, 3, "Webcam capture")
        put(en, r, 4, rows[0]["condition"])
        put(en, r, 5, f"={Q}", LINK)
        passed_q = None
        for a in range(3):
            if a < len(rows):
                ok = rows[a]["face_found"] == "Y"
                put(en, r, 6 + a, "Pass" if rows[a]["accepted_no_liveness"] == "Y" else "Fail")
                if rows[a]["accepted_no_liveness"] == "Y":
                    passed_q = fnum(rows[a]["face_confidence"])
            else:
                put(en, r, 6 + a, None)
        en.cell(row=r, column=9, value=f'=IF(B{r}="","",COUNTA(F{r}:H{r}))').font = CALC
        en.cell(row=r, column=10, value=f'=IF(COUNTA(F{r}:H{r})=0,"",IF(COUNTIF(F{r}:H{r},"Pass")>0,"Enrolled","FTE"))').font = CALC
        en.cell(row=r, column=11, value=f'=IF(J{r}="","",IF(AND(J{r}="Enrolled",F{r}="Fail"),"Yes","No"))').font = CALC
        put(en, r, 12, round(passed_q * 100) if passed_q is not None else None)
        en.cell(row=r, column=13, value=f'=IF(B{r}="","",IFERROR(INDEX(Subjects!$E:$E,MATCH(B{r},Subjects!$A:$A,0)),""))').font = LINK
        notes = "; ".join(f"att{x['attempt']}: {x['notes']}" for x in rows if x["notes"])
        if all(x["accepted_no_liveness"] != "Y" for x in rows):
            aid = f"LA{len(anomalies) + 1:03d}"
            anomalies.append(("Enrolment", txn, f"{rows[0]['claimed_id']} failed to enrol ({len(rows)} attempts). {notes}",
                              rows[0]["condition"], "Counted as one failure to enrol"))
            put(en, r, 14, aid)
        put(en, r, 15, notes or None)
        r += 1

    # ---------------- per-transaction decisions ----------------
    def txn_scores(rows):
        d_off = [fnum(x["distance"]) for x in rows if x["face_found"] == "Y" and fnum(x["distance"]) is not None]
        d_on = [fnum(x["distance"]) for x in rows if x["face_found"] == "Y" and x["is_real"] == "True"
                and fnum(x["distance"]) is not None]
        return (min(d_off) if d_off else MAXD), (min(d_on) if d_on else MAXD)

    # ---------------- Genuine ----------------
    ge = wb["Genuine (FRR)"]
    r = first_empty(ge, 2)
    for txn, rows in txns.items():
        if rows[0]["kind"] != "genuine":
            continue
        off, on = txn_scores(rows)
        first_ok = next((int(x["attempt"]) for x in rows if x["accepted_no_liveness"] == "Y"), len(rows))
        put(ge, r, 1, txn, BODY)
        put(ge, r, 2, rows[0]["claimed_id"])
        put(ge, r, 3, "Enrolment template")
        put(ge, r, 4, "Webcam capture")
        put(ge, r, 5, "Live")
        put(ge, r, 6, rows[0]["condition"])
        put(ge, r, 7, rows[0]["timestamp"][:10])
        put(ge, r, 8, first_ok)
        put(ge, r, 9, off, DATA, "0.0000")
        ge.cell(row=r, column=10, value=f'=IF(I{r}="","",IF(IF({STYPE}="Distance",I{r}<={TH},I{r}>={TH}),"Accept","False Reject"))').font = CALC
        ge.cell(row=r, column=11, value=f'=IF(B{r}="","",IFERROR(INDEX(Subjects!$E:$E,MATCH(B{r},Subjects!$A:$A,0)),""))').font = LINK
        flags = [x for x in rows if x["is_real"] == "False"]
        note = f"best distance over {len(rows)} attempt(s); anti-spoofing flagged {len(flags)} genuine attempt(s) as spoof" if flags \
            else f"best distance over {len(rows)} attempt(s)"
        put(ge, r, 13, note)
        if all(x["accepted_no_liveness"] != "Y" for x in rows):
            aid = f"LA{len(anomalies) + 1:03d}"
            anomalies.append(("Genuine (FRR)", txn, f"Genuine {rows[0]['claimed_id']} rejected (" + ("no face detected in any attempt" if off >= MAXD else f"best distance {off}") + ")",
                              rows[0]["condition"], "Counted as one false reject"))
            put(ge, r, 12, aid)
        r += 1

    # ---------------- Impostor ----------------
    im = wb["Impostor (FAR)"]
    r = first_empty(im, 2)
    for txn, rows in txns.items():
        if rows[0]["kind"] != "impostor":
            continue
        off, on = txn_scores(rows)
        first_ok = next((int(x["attempt"]) for x in rows if x["accepted_no_liveness"] == "Y"), len(rows))
        vals = [txn, rows[0]["claimed_id"], rows[0]["presenter"], rows[0]["attack_type"], "Live presentation",
                "Off (On: see Live Liveness)", "Live", first_ok]
        for c, v in enumerate(vals, 1):
            put(im, r, c, v, BODY if c == 1 else DATA)
        put(im, r, 9, off, DATA, "0.0000")
        im.cell(row=r, column=10, value=f'=IF(I{r}="","",IF(IF({STYPE}="Distance",I{r}<={TH},I{r}>={TH}),"False Accept","Reject"))').font = CALC
        put(im, r, 12, f"condition: {rows[0]['condition']}; {len(rows)} attempt(s); best distance with liveness on: {on}")
        if any(x["accepted_no_liveness"] == "Y" for x in rows):
            aid = f"LA{len(anomalies) + 1:03d}"
            live_txt = "ALSO passed anti-spoofing" if any(x["accepted_with_liveness"] == "Y" for x in rows) else "blocked by anti-spoofing"
            anomalies.append(("Impostor (FAR)", txn, f"{rows[0]['attack_type']} accepted for {rows[0]['claimed_id']} "
                              f"(distance {off}); {live_txt}", rows[0]["condition"], "Counted as a false accept"))
            put(im, r, 11, aid)
        r += 1

    # ---------------- Live Attempts (raw) ----------------
    la = wb.create_sheet("Live Attempts")
    la["A1"], la["A1"].font = "Live webcam attempts (raw log)", TITLE
    la["A2"], la["A2"].font = f"Source: {os.path.join(args.data, 'live_log.csv')}. One row per attempt.", NOTE
    head = ["timestamp", "kind", "txn_id", "attempt", "claimed_id", "presenter", "attack_type", "condition",
            "face_found", "face_confidence", "distance", "is_real", "antispoof_score",
            "accepted_no_liveness", "accepted_with_liveness", "threshold", "model", "detector", "notes"]
    header(la, 4, head, [18, 9, 9, 7, 9, 18, 22, 22, 8, 9, 9, 8, 9, 10, 10, 9, 9, 8, 30])
    for k, x in enumerate(log, 5):
        for c, h in enumerate(head, 1):
            v = x.get(h, "")
            if h in ("face_confidence", "distance", "antispoof_score", "threshold"):
                v = fnum(v)
            elif h == "attempt":
                v = int(v)
            la.cell(row=k, column=c, value=v).font = BODY
    la.freeze_panes = "A5"
    last_a = 4 + len(log)

    # ---------------- Live Transactions ----------------
    lt = wb.create_sheet("Live Transactions")
    lt["A1"], lt["A1"].font = "Live transactions - decisions with anti-spoofing OFF and ON", TITLE
    lt["A2"], lt["A2"].font = ("Best (lowest) distance over the attempts of each transaction. 'ON' only counts attempts "
                               "anti-spoofing judged real. Decisions use the Settings threshold."), NOTE
    header(lt, 4, ["Transaction", "Kind", "Claimed ID", "Presenter", "Attack type", "Condition", "Attempts",
                   "Best distance (liveness OFF)", "Best distance (liveness ON)", "Accepted - OFF", "Accepted - ON",
                   "Attempts flagged spoof"], [11, 9, 9, 18, 24, 22, 8, 12, 12, 10, 10, 10])
    k = 5
    for txn, rows in txns.items():
        if rows[0]["kind"] == "enrol":
            continue
        off, on = txn_scores(rows)
        vals = [txn, rows[0]["kind"], rows[0]["claimed_id"], rows[0]["presenter"],
                rows[0]["attack_type"] or "Genuine user", rows[0]["condition"], len(rows), off, on]
        for c, v in enumerate(vals, 1):
            lt.cell(row=k, column=c, value=v).font = BODY
        lt.cell(row=k, column=8).number_format = lt.cell(row=k, column=9).number_format = "0.0000"
        lt.cell(row=k, column=10, value=f'=IF(H{k}<={TH},"Y","N")').font = CALC
        lt.cell(row=k, column=11, value=f'=IF(I{k}<={TH},"Y","N")').font = CALC
        lt.cell(row=k, column=12, value=sum(1 for x in rows if x["is_real"] == "False")).font = BODY
        k += 1
    last_t = max(k - 1, 5)
    lt.freeze_panes = "A5"

    # ---------------- Live Liveness ----------------
    ll = wb.create_sheet("Live Liveness")
    ll["A1"], ll["A1"].font = "Live tests - effect of anti-spoofing (liveness) on FAR and FRR", TITLE
    ll["A2"], ll["A2"].font = ("All figures are formulas over 'Live Transactions' and 'Live Attempts'. "
                               "APCER = attack attempts wrongly judged real; BPCER = genuine attempts wrongly judged spoof."), NOTE
    T = lambda c: f"'Live Transactions'!${c}$5:${c}${last_t}"
    A = lambda c: f"'Live Attempts'!${c}$5:${c}${last_a}"
    ll["A4"], ll["A4"].font = "A. Circumvention by attack type", SUB
    header(ll, 5, ["Attack type", "Transactions", "Accepted - liveness OFF", "FAR - OFF", "Accepted - liveness ON",
                   "FAR - ON", "Attempts with a face", "Attempts judged real", "APCER"],
           [30, 12, 13, 10, 13, 10, 12, 12, 10])
    types = list(OrderedDict.fromkeys(x["attack_type"] for x in log if x["kind"] == "impostor"))
    for j, t in enumerate(types):
        r = 6 + j
        put(ll, r, 1, t, BODY)
        put(ll, r, 2, f'=COUNTIFS({T("B")},"impostor",{T("E")},SUBSTITUTE(A{r},"~","~~"))', CALC, "0")
        put(ll, r, 3, f'=COUNTIFS({T("B")},"impostor",{T("E")},SUBSTITUTE(A{r},"~","~~"),{T("J")},"Y")', CALC, "0")
        put(ll, r, 4, f'=IF(B{r}=0,"",C{r}/B{r})', CALC, "0.0%")
        put(ll, r, 5, f'=COUNTIFS({T("B")},"impostor",{T("E")},SUBSTITUTE(A{r},"~","~~"),{T("K")},"Y")', CALC, "0")
        put(ll, r, 6, f'=IF(B{r}=0,"",E{r}/B{r})', CALC, "0.0%")
        put(ll, r, 7, f'=COUNTIFS({A("B")},"impostor",{A("G")},SUBSTITUTE(A{r},"~","~~"),{A("I")},"Y")', CALC, "0")
        put(ll, r, 8, f'=COUNTIFS({A("B")},"impostor",{A("G")},SUBSTITUTE(A{r},"~","~~"),{A("I")},"Y",{A("L")},"True")', CALC, "0")
        if t in NON_PAD:
            for c in (7, 8, 9):
                put(ll, r, c, "n/a", BODY)
        else:
            put(ll, r, 9, f'=IF(G{r}=0,"",H{r}/G{r})', CALC, "0.0%")
    ll.cell(row=6 + max(len(types), 1), column=1,
            value="APCER is only meaningful for presentation attacks (photos, screens, masks); n/a for real people.").font = NOTE
    end_a = 6 + max(len(types), 1)
    rb = end_a + 3
    ll.cell(row=rb - 1, column=1, value="B. Genuine users (FRR) and liveness false alarms").font = SUB
    for i, h in enumerate(["Condition", "Transactions", "Rejected - liveness OFF", "FRR - OFF", "Rejected - liveness ON",
                           "FRR - ON", "Attempts with a face", "Attempts judged spoof", "BPCER"], 1):
        c = ll.cell(row=rb, column=i, value=h); c.font, c.fill, c.alignment, c.border = HDR_FONT, HDR_FILL, CENTER, BOX
    conds = list(OrderedDict.fromkeys(x["condition"] for x in log if x["kind"] == "genuine")) + ["ALL"]
    for j, cnd in enumerate(conds):
        r = rb + 1 + j
        crit_t = "" if cnd == "ALL" else f',{T("F")},SUBSTITUTE(A{r},"~","~~")'
        crit_a = "" if cnd == "ALL" else f',{A("H")},SUBSTITUTE(A{r},"~","~~")'
        put(ll, r, 1, cnd, Font(name=F, size=10, bold=(cnd == "ALL")))
        put(ll, r, 2, f'=COUNTIFS({T("B")},"genuine"{crit_t})', CALC, "0")
        put(ll, r, 3, f'=COUNTIFS({T("B")},"genuine"{crit_t},{T("J")},"N")', CALC, "0")
        put(ll, r, 4, f'=IF(B{r}=0,"",C{r}/B{r})', CALC, "0.0%")
        put(ll, r, 5, f'=COUNTIFS({T("B")},"genuine"{crit_t},{T("K")},"N")', CALC, "0")
        put(ll, r, 6, f'=IF(B{r}=0,"",E{r}/B{r})', CALC, "0.0%")
        put(ll, r, 7, f'=COUNTIFS({A("B")},"genuine"{crit_a},{A("I")},"Y")', CALC, "0")
        put(ll, r, 8, f'=COUNTIFS({A("B")},"genuine"{crit_a},{A("I")},"Y",{A("L")},"False")', CALC, "0")
        put(ll, r, 9, f'=IF(G{r}=0,"",H{r}/G{r})', CALC, "0.0%")
    if types:
        ch = BarChart(); ch.title = "Attack success rate: anti-spoofing OFF vs ON"; ch.y_axis.number_format = "0%"
        ch.add_data(Reference(ll, min_col=4, min_row=5, max_row=5 + len(types)), titles_from_data=True)
        ch.add_data(Reference(ll, min_col=6, min_row=5, max_row=5 + len(types)), titles_from_data=True)
        ch.set_categories(Reference(ll, min_col=1, min_row=6, max_row=5 + len(types)))
        ch.height, ch.width = 9, 20
        ll.add_chart(ch, f"A{rb + len(conds) + 3}")

    # ---------------- Anomalies ----------------
    an = wb["Anomalies"]
    r = first_empty(an, 1)
    for (sheet, rid, desc, cause, action) in anomalies:
        aid = f"LA{anomalies.index((sheet, rid, desc, cause, action)) + 1:03d}"
        for c, v in enumerate([aid, sheet, rid, "", desc, f"Condition: {cause}", action], 1):
            put(an, r, c, v)
        r += 1

    from openpyxl.workbook.properties import CalcProperties
    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    wb.save(args.out)
    kinds = lambda k: sum(1 for t in txns.values() if t[0]["kind"] == k)
    print(f"Saved {args.out}: {len(ids)} live participants, {kinds('enrol')} enrolments, {kinds('genuine')} genuine and "
          f"{kinds('impostor')} impostor/spoof transactions, {len(anomalies)} anomalies")


if __name__ == "__main__":
    main()
