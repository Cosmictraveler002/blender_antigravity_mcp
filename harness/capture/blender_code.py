"""
Blender code for capture (Stage 4)
==================================
Assembles the bpy code sent to Blender: the compat helpers, the camera maths
(``camera_math.py``, same source as tested here) and the capture job
(``blender_scripts/capture_job.py``), and runs a job with polling (4.7):

    start  -> returns a job id at once (one render per Blender timer step)
    status -> progress and finished results (polled; each call is short)
    cancel -> stops the job; the scene is restored by the job itself

``run_capture_job`` never keeps one socket call open for the whole render, so
long captures don't hit the per-call timeout; the overall budget is the
capture timeout.
"""

import inspect
import json
import os
import time
from typing import Any, Callable, Dict, Optional

from harness.blender.client import get_stdout, is_error, send_blender_code
from harness.blender.compat import BLENDER_COMPAT_SNIPPET
from harness.capture import camera_math

_JOB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_scripts", "capture_job.py")


def camera_math_source() -> str:
    return inspect.getsource(camera_math)


def capture_library_code() -> str:
    """Definitions only (compat + camera maths + capture helpers and job)."""
    with open(_JOB_FILE, encoding="utf-8") as f:
        job = f.read()
    return BLENDER_COMPAT_SNIPPET + "\n" + camera_math_source() + "\n" + job + "\n"


def _call(fn: str, arg: Any) -> str:
    return capture_library_code() + f"\n{fn}(json.loads({json.dumps(json.dumps(arg))}))\n"


def start_code(params: Dict[str, Any]) -> str:
    return _call("harness_capture_start", params)


def status_code(job_id: str) -> str:
    return _call("harness_capture_status", job_id)


def cancel_code(job_id: str) -> str:
    return _call("harness_capture_cancel", job_id)


def _tagged(stdout: str, tag: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(tag):
            return json.loads(line[len(tag):])
    return None


def run_capture_job(params: Dict[str, Any], host: Optional[str] = None, port: Optional[int] = None,
                    call_timeout: float = 60.0, total_timeout: float = 1800.0, poll_interval: float = 1.0,
                    send: Callable = None, on_progress: Callable = None, sleep: Callable = time.sleep,
                    clock: Callable = time.monotonic) -> Dict[str, Any]:
    """
    Start a capture job and poll it to the end. Returns the final job status
    (``status`` complete); raises RuntimeError on errors, timeouts and
    cancellation, after asking Blender to cancel when it timed out.
    """
    send = send or send_blender_code

    def call(code):
        res = send(code, host=host, port=port, timeout=call_timeout)
        if is_error(res):
            raise RuntimeError(f"capture: Blender call failed ({res.get('error_type', 'error')}): "
                               f"{res.get('message', 'unknown error')}")
        return get_stdout(res)

    started = _tagged(call(start_code(params)), "__CAPTURE_JOB__")
    if not started:
        raise RuntimeError("capture: job did not start (no __CAPTURE_JOB__ line)")
    job_id, t0, last = started["job_id"], clock(), -1
    while True:
        sleep(poll_interval)
        st = _tagged(call(status_code(job_id)), "__CAPTURE_STATUS__") or {"status": "unknown"}
        if on_progress and st.get("done") != last:
            last = st.get("done")
            on_progress(st)
        if st["status"] == "complete":
            return st
        if st["status"] in ("error", "cancelled", "unknown"):
            raise RuntimeError(f"capture job {job_id} {st['status']}: {st.get('error') or ''}\n"
                               f"{st.get('traceback') or ''}".rstrip())
        if clock() - t0 > total_timeout:
            try:
                call(cancel_code(job_id))
            finally:
                raise RuntimeError(f"capture job {job_id} exceeded {total_timeout:.0f}s "
                                   f"({st.get('done')}/{st.get('total')} renders); cancelled")
