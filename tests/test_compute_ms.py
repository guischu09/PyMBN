
from tests.helpers import legacy_setup
import numpy as np

def test_compute_ms():

    setup = legacy_setup()
    np.random.seed(setup.seed)