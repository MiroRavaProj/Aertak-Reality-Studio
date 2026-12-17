"""``python -m aertak.work JOB.json``: run one step of a pipeline."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from aertak.work.job import Job, Stopped
from engine.backend.errors import out_of_memory


def in_words(error: BaseException) -> str:
    """What to tell the user; the log has the error itself."""
    text = str(error)
    low = text.lower()
    if out_of_memory(text):
        if sys.platform == "darwin":       # its graphics card has no memory of its own
            return "The Mac ran out of memory. Close other programs, then continue."
        return ("The graphics card ran out of memory. Close other programs that use it, and untick \"Show the "
                "model while it trains\", then continue.")
    if isinstance(error, MemoryError) or "unable to allocate" in low:
        return "The computer ran out of memory (RAM). Close other programs, then continue."
    return text or type(error).__name__


def memory_note() -> str:
    """The graphics memory at this moment, for the log of a step that ran out of it."""
    from engine.backend.platform import query_video_memory
    measured = query_video_memory("")
    return "" if measured is None else (f"[memory] {measured[1] / 2 ** 30:.2f} GiB in use by this program, of "
                                        f"{measured[0] / 2 ** 30:.2f} GiB it can have now")


def main() -> int:
    job = Job(sys.argv[1])
    os.environ["AERTAK_RUN_DIR"] = str(Path(job["temp"]) / "training")
    job.listen()
    try:
        from aertak.tools import tool
        tool(job["tool"]).run(job)
        job.check()
    except Stopped:
        job.emit("stopped")
        return 2
    except Exception as error:                         # noqa: BLE001 - reported to the service
        traceback.print_exc()
        if out_of_memory(str(error)):
            print(memory_note(), flush=True)
        job.emit("error", message=in_words(error))
        return 1
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
