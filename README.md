# Face Biometric Authentication: Test & Evaluation with DeepFace (ArcFace)

*Year 4, H4016 Biometrics & Forensics Applications, TU Dublin · Simon Timi*

I designed and ran a test plan for a single-mode face authentication system built on the open-source [DeepFace](https://github.com/serengil/deepface) framework, measuring **FTE, FRR and FAR**. The tests use 200 subjects from the FEI face database (≈40,000 impostor comparisons) plus live webcam tests that include presentation attacks.

## Headline results (ArcFace + YuNet, cosine distance, threshold 0.68)

| Metric | Trials | Rate | 95% CI |
|---|---|---|---|
| Failure to Enrol (FTE) | 202 | **0.00%** | 0.00–1.87% |
| False Rejection (FRR) | 1,015 | **4.43%** | 3.33–5.88% |
| False Acceptance (FAR) | 39,806 | **3.02%** | 2.85–3.19% |

- Equal error rate ≈ **4.3%**. Tightening the threshold to 0.45 cuts FAR to ≈0.013%, at the cost of ≈7% FRR.
- The **face detector mattered more than the recognition model**. On full-profile images, YuNet's FTE was 8.5% against 98% for OpenCV Haar.
- **Presentation attacks:** a photo shown on a phone screen was accepted in live tests *even with DeepFace's anti-spoofing (MiniFASNet) switched on*.
- **Verdict:** fine as a convenience log-in with a password fallback, but not as the only authentication factor where security matters.

![FAR and FRR against threshold](docs/figures/far_frr_threshold.png)
![Distance distributions](docs/figures/distance_distribution.png)
![Attack success](docs/figures/attack_success.png)

## How it works
- `scripts/run_fei_deepface.py`: batch tests on FEI. It embeds every image once, then computes genuine comparisons (FRR), impostor comparisons (FAR, 200 × 199) and 1:N identification rank, for several model and detector configurations.
- `scripts/live_test.py`: a live webcam harness for enrolment, genuine attempts and spoof attempts. Each attempt is scored with anti-spoofing both **off and on**, and up to 3 attempts count as one transaction. For GDPR, it stores only embeddings, never photos, and has a delete-all option.
- `scripts/fill_workbook.py`, `add_live_to_workbook.py`: write the results into the analysis workbook (`results/test-results-workbook.xlsx`), including the threshold sweep and confidence intervals.
- `results/deepface/`: raw CSV outputs and run metadata.
- [`docs/report.pdf`](docs/report.pdf): full test plan, results and discussion.

## Run it
```bash
pip install -r requirements.txt
python scripts/run_fei_deepface.py --help     # point it at a local copy of the FEI database
python scripts/live_test.py                   # webcam tests
```
The FEI face images aren't included. They're available from the [FEI Face Database](https://fei.edu.br/~cet/facedatabase.html) under its own terms. Live-test participants gave consent and are pseudonymised.

**Skills:** biometric performance testing (ISO/IEC 19795-style FTE/FRR/FAR), presentation-attack testing, Python, data analysis, privacy-aware test design.
