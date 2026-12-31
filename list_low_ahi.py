# list_low_ahi.py  (save inside "Project Files" and run: python list_low_ahi.py)
import glob, csv
from sdb_pipeline_batch import load_subject

rows = []
for d in glob.glob("iSLEEP_BATCH_*/SN*"):
    s = load_subject(d)
    rows.append((s["name"], d, round(s["ahi"], 1)))
rows.sort(key=lambda r: int(r[0][2:]))

low = [r for r in rows if r[2] < 5]
print(len(low), "patients with AHI < 5:")
for r in low:
    print(r)

with open("ahi_per_patient.csv", "w", newline="") as f:
    csv.writer(f).writerows([("subject", "folder", "ahi")] + rows)