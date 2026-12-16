"""Zero-dependency live progress bar for TTY terminals and SLURM logs."""

from __future__ import annotations

import sys
import time


class ProgressBar:
    def __init__(self, total: int, desc: str = "", width: int = 26) -> None:
        self.total = max(1, total)
        self.desc = desc
        self.width = width
        self.current = 0
        self.start_time = time.perf_counter()
        isatty_fn = getattr(sys.stdout, "isatty", None)
        self.is_tty = bool(isatty_fn()) if callable(isatty_fn) else False
        self._last_logged_pct = -1

    def update(self, n: int = 1, postfix: str = "") -> None:
        self.current = min(self.total, self.current + n)
        pct = int((self.current / self.total) * 100)
        elapsed = time.perf_counter() - self.start_time
        rate = self.current / max(elapsed, 1e-6)
        eta = (self.total - self.current) / max(rate, 1e-6)

        filled = int(self.width * self.current // self.total)
        bar = "█" * filled + "░" * (self.width - filled)
        suffix = f" | {postfix}" if postfix else ""
        line = f"{self.desc}: |{bar}| {self.current}/{self.total} [{pct:3d}% | {elapsed:5.1f}s<{eta:4.1f}s]{suffix}"

        if self.is_tty:
            sys.stdout.write(f"\r{line}")
            if self.current >= self.total:
                sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            if pct >= self._last_logged_pct + 25 or self.current >= self.total:
                self._last_logged_pct = pct
                print(line, flush=True)

    def close(self) -> None:
        if self.current < self.total:
            self.update(self.total - self.current)
