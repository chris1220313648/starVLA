"""Run the native LIBERO worker with bounded simulator lifetime on this EGL node."""
from functools import partial
from unittest.mock import patch

from roboscope_kit.runtime.benchmarks.libero import worker


if __name__ == "__main__":
    # The SDK commits both episode records before recycling and keeps the policy resident.
    with patch.object(worker, "WorkerLoop", partial(worker.WorkerLoop, recycle_after_records=2)):
        worker.main()
