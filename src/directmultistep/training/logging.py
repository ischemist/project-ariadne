import csv
import re
from pathlib import Path
from typing import Any


class CSVLogger:
    """
    a simple csv logger that handles training restarts.

    creates a new log file for each run (e.g., iter_0.csv, iter_1.csv)
    to avoid overwriting previous logs when resuming a run.
    """

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir: Path = log_dir
        self.log_file: Path = self._get_new_log_file()
        self.fieldnames: list[str] | None = None

    def _get_new_log_file(self) -> Path:
        """finds the next available log file index."""
        existing_logs = list(self.log_dir.glob("iter_*.csv"))
        if not existing_logs:
            return self.log_dir / "iter_0.csv"

        max_iter = -1
        for log in existing_logs:
            match = re.search(r"iter_(\d+).csv", log.name)
            if match:
                max_iter = max(max_iter, int(match.group(1)))
        return self.log_dir / f"iter_{max_iter + 1}.csv"

    def log(self, data: dict[str, Any]) -> None:
        """logs a dictionary of metrics to the csv file."""
        if self.fieldnames is None:
            self.fieldnames = list(data.keys())
            with open(self.log_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            # only write keys that are in the header
            writer.writerow({k: data.get(k) for k in self.fieldnames})
