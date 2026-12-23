"""Console spinner for long steps: cycles through braille frames on one line.

    ⠋ swap: 3/100 done  02:14

The spinner runs in a background thread and redraws its line every 0.1 s with
the label, an optional status (e.g. "3/100 done") and the elapsed time. Messages
printed through Spinner.write clear the line first, so output never mixes with
the spinner. It is shown only on an interactive console; when output is
redirected to a file (or on Kaggle) it stays silent, and write() prints normally.
Set the environment variable ELF_NO_SPINNER=1 to turn it off.

If the console cannot show braille characters, it falls back to | / - \\.
"""
import os
import sys
import threading
import time

FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
ASCII_FRAMES = "|/-\\"


def clear_line(stream=None):
    """Text that erases a spinner line, for printing from another process.

    Worker processes cannot reach the main process's Spinner, so they start each
    printed line with this to wipe whatever the spinner last drew.

    Args:
        stream (TextIO | None): Output stream (default sys.stdout).

    Returns:
        str: Carriage return, spaces and carriage return on a console; "" otherwise.
    """
    stream = stream or sys.stdout
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError):
        tty = False
    return "\r" + " " * 79 + "\r" if tty and not os.environ.get("ELF_NO_SPINNER") else ""


class Spinner:
    """Braille spinner shown while a long step runs.

    Use as a context manager:

        with Spinner("reading files") as sp:
            for f in files:
                ...
                sp.write(f"{f}: ok")      # printed above the spinner
                sp.status(f"{k}/{n}")     # shown next to the label

    Attributes:
        label (str): Text after the spinner frame.
        enabled (bool): False when output is not an interactive console.
    """

    def __init__(self, label, stream=None, interval=0.1):
        """Prepare the spinner (it starts with start() or `with`).

        Args:
            label (str): Text after the spinner frame.
            stream (TextIO | None): Output stream (default sys.stdout).
            interval (float): Seconds between frames.

        Returns:
            None
        """
        self.label = label
        self.stream = stream or sys.stdout
        self.interval = interval
        self._status = ""
        self._paused = False
        self._width = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = time.time()
        try:
            tty = self.stream.isatty()
        except (AttributeError, ValueError):
            tty = False
        self.enabled = tty and not os.environ.get("ELF_NO_SPINNER")
        self.frames = FRAMES
        enc = getattr(self.stream, "encoding", None) or "ascii"
        try:
            FRAMES.encode(enc)
        except (UnicodeEncodeError, LookupError):
            self.frames = ASCII_FRAMES

    def start(self):
        """Start drawing in a background thread.

        Returns:
            Spinner: self.
        """
        self._t0 = time.time()
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        """Stop drawing and erase the spinner line.

        Returns:
            None
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._lock:
            self._erase()

    def __enter__(self):
        """Start the spinner on entering a `with` block.

        Returns:
            Spinner: self.
        """
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        """Stop the spinner on leaving a `with` block (also on errors).

        Args:
            exc_type (type | None): Exception type, if any.
            exc (BaseException | None): Exception, if any.
            tb (TracebackType | None): Traceback, if any.

        Returns:
            bool: False, so exceptions propagate.
        """
        self.stop()
        return False

    def status(self, text):
        """Set the text shown after the label (e.g. "3/100 done").

        Args:
            text (str): Status text.

        Returns:
            None
        """
        self._status = text

    def pause(self):
        """Erase the line and stop drawing until resume() (for direct prints).

        Returns:
            None
        """
        with self._lock:
            self._paused = True
            self._erase()

    def resume(self):
        """Continue drawing after pause().

        Returns:
            None
        """
        self._paused = False

    def write(self, msg):
        """Print a message line without mixing it into the spinner line.

        Args:
            msg (str): Message (one line).

        Returns:
            None
        """
        with self._lock:
            self._erase()
            print(msg, file=self.stream, flush=True)

    def _erase(self):
        """Erase the last drawn spinner line (call with the lock held).

        Returns:
            None
        """
        if self.enabled and self._width:
            self.stream.write("\r" + " " * self._width + "\r")
            self.stream.flush()
            self._width = 0

    def _run(self):
        """Background loop: draw one frame every `interval` seconds.

        Returns:
            None
        """
        k = 0
        while not self._stop.wait(self.interval):
            if self._paused:
                continue
            secs = int(time.time() - self._t0)
            clock = f"{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}" if secs >= 3600 \
                else f"{secs // 60:02d}:{secs % 60:02d}"
            frame = self.frames[k % len(self.frames)]
            text = f"{frame} {self.label}" + (f": {self._status}" if self._status else "")
            line = f"{text}  {clock}"[:79]
            with self._lock:
                if self._paused or self._stop.is_set():
                    continue
                pad = max(0, self._width - len(line))
                self.stream.write("\r" + line + " " * pad)
                self.stream.flush()
                self._width = len(line)
            k += 1
