import numpy as np
import pytest
from src.config import KERNELS
from src.models.svm_models import build_svm, inspect_svm
from src.preprocessing.transform import make_pipeline


@pytest.mark.parametrize("name", list(KERNELS))
def test_dual_reconstruction(name, splits):
    Xtr, ytr = splits["train"]
    p = make_pipeline(build_svm(name)[0]).fit(Xtr, ytr)
    info = inspect_svm(p[-1], p[:-1].transform(Xtr), ytr)
    assert info["max_reconstruction_error"] < 1e-8
    assert np.isclose(info["sum_alpha_y"], 0, atol=1e-6)
    assert info["max_alpha"] <= p[-1].C + 1e-9
