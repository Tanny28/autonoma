"""Write Elec2 as a CSV for the replay harness (the demo).

Same encoding as training: day as an integer, class as 1 (UP) or 0 (DOWN).

Run:  python scripts/export_elec2_csv.py
Out:  results/elec2.csv
"""

from pathlib import Path

from sklearn.datasets import fetch_openml

OUT = Path("results/elec2.csv")

if __name__ == "__main__":
    frame = fetch_openml(data_id=151, as_frame=True).frame
    frame["day"] = frame["day"].astype(int)
    frame["class"] = (frame["class"] == "UP").astype(int)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"wrote {len(frame)} rows to {OUT}")
