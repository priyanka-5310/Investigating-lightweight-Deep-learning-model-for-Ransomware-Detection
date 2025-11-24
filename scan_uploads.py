import csv
import os
from malware_detector import scan_directory_to_results

UPLOADS_DIR = os.path.join(os.path.dirname(__file__), "uploads")
OUT_CSV = os.path.join(os.path.dirname(__file__), "malware_scan_results.csv")

def main():
    print(f"Scanning uploads directory: {UPLOADS_DIR}")
    results = scan_directory_to_results(UPLOADS_DIR)
    with open(OUT_CSV, "w", newline='', encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file_path", "findings"])
        for path, findings in results.items():
            writer.writerow([path, " | ".join(findings)])
    print(f"Scan complete. Results written to: {OUT_CSV}")

if __name__ == "__main__":
    main()
