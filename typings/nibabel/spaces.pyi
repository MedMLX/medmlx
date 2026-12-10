from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

def vox2out_vox(
    mapped_voxels: tuple[Sequence[int], NDArray[np.float64]],
    voxel_sizes: NDArray[np.float64],
) -> tuple[tuple[int, ...], NDArray[np.float64]]: ...
