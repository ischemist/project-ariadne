import csv
import re
from pathlib import Path
from typing import Any


class CSVLogger:
    """
    a simple csv logger that handles training restarts and evolving metrics.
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

    def _rewrite_with_new_header(self, new_data: dict[str, Any]) -> None:
        """
        private helper to handle the complex case of rewriting the csv
        with an updated header when new metric keys are found.
        """
        # 1. read all existing data into memory.
        with open(self.log_file, newline="") as f:
            # this explicit type hint solves the mypy errors.
            existing_data: list[dict[str, Any]] = list(csv.DictReader(f))

        # 2. compute the new, sorted header.
        assert self.fieldnames is not None
        current_keys = set(self.fieldnames)
        new_keys = set(new_data.keys())
        self.fieldnames = sorted(list(current_keys.union(new_keys)))

        # 3. rewrite the entire file with the new header and all data.
        with open(self.log_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(existing_data)
            writer.writerow(new_data)

    def log(self, data: dict[str, Any]) -> None:
        """
        logs a dictionary of metrics. handles creating and updating the csv header.
        """
        # case 1: this is the very first log call for this file.
        if not self.log_file.exists():
            self.fieldnames = sorted(data.keys())
            with open(self.log_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()
                writer.writerow(data)
            return

        # case 2: file exists, but this logger instance hasn't read the header yet.
        if self.fieldnames is None:
            with open(self.log_file, newline="") as f:
                reader = csv.reader(f)
                self.fieldnames = sorted(next(reader))

        # now we have a header. check if the new data fits the schema.
        if set(data.keys()).issubset(set(self.fieldnames)):
            # case 3: simple append, no new keys.
            with open(self.log_file, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writerow(data)
        else:
            # case 4: new keys found, trigger the complex rewrite.
            self._rewrite_with_new_header(data)
