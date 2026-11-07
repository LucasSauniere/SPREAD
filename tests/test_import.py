"""Import-time behaviour of the package (risks R-06, R-19), run in fresh interpreters."""
import os
import subprocess
import sys

import pytest


def _python(code, **env_changes):
    env = {k: v for k, v in os.environ.items() if k not in env_changes or env_changes[k] is not None}
    env.update({k: v for k, v in env_changes.items() if v is not None})
    env["CUDA_VISIBLE_DEVICES"] = ""  # behave as a CPU host
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)


def test_import_with_global_path_set(tmp_path):
    r = _python("import spread, spread.classifier, spread.denoiser, spread.psfcraft; print(spread.__name__)",
                GLOBAL_PATH=str(tmp_path))
    assert r.returncode == 0, r.stderr


def test_public_names():
    import spread
    for name in ["PSF_Reader", "display_datasets", "GaussianDiffusion", "Trainer_Spread",
                 "get_default_task_configs", "set_deterministic"]:
        assert hasattr(spread, name), name


@pytest.mark.xfail(strict=True, reason="R-06: on CPU hosts data_utils joins GLOBAL_PATH=None at import time")
def test_import_without_global_path_on_cpu_host():
    r = _python("import spread", GLOBAL_PATH=None)
    assert r.returncode == 0, r.stderr


@pytest.mark.xfail(strict=True, reason="R-19: importing spread sets matplotlib rcParams['font.size'] = 20")
def test_import_leaves_matplotlib_settings_alone(tmp_path):
    r = _python("import matplotlib; d = matplotlib.rcParams['font.size']; import spread; "
                "assert matplotlib.rcParams['font.size'] == d", GLOBAL_PATH=str(tmp_path))
    assert r.returncode == 0, r.stderr


def test_set_deterministic_seeds_all_generators():
    import random

    import numpy as np
    import torch
    from spread import set_deterministic
    set_deterministic(5)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_deterministic(5)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == a
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
