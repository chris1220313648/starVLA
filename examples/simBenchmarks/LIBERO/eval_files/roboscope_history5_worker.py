"""Run the native LIBERO worker with bounded simulator lifetime on this EGL node."""
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from roboscope_kit.runtime.benchmarks.libero import worker
from roboscope_kit.runtime.benchmarks.libero.adapter import write_libero_config


if __name__ == "__main__":
    # Other workers can be rewriting the shared SDK config while LIBERO reads it.
    with TemporaryDirectory(prefix="roboscope-libero-") as config_dir:
        write_libero_config(Path(config_dir) / "config.yaml", Path(os.environ["LIBERO_HOME"]))
        os.environ["LIBERO_CONFIG_PATH"] = config_dir
        with patch.object(worker, "WorkerLoop", partial(worker.WorkerLoop, recycle_after_records=2)):
            worker.main()
