import numpy as np
import pytest

from demo import make_video
from stiffness import StiffnessMap, process


@pytest.mark.parametrize("seed", range(6))
def test_the_stiff_area_is_deformed_less(tmp_path, seed):
    case = make_video(tmp_path / "in.mp4", seed=seed)
    count, relative = process(tmp_path / "in.mp4", tmp_path / "out.mp4")
    inner = np.zeros_like(case.inclusion)
    inner[14:-14, 14:-14] = True
    assert count == 60
    assert relative[case.inclusion].mean() < 0.75 * relative[inner & ~case.inclusion].mean()


def test_no_map_without_pressing():
    state = StiffnessMap()
    still = np.random.default_rng(0).integers(0, 255, (80, 80), dtype=np.uint8)
    assert all(state.update(still) is None for _ in range(10))


def test_wrong_region_and_missing_file(tmp_path):
    make_video(tmp_path / "in.mp4", frames=8)
    with pytest.raises(ValueError):
        process(tmp_path / "in.mp4", tmp_path / "out.mp4", roi=(100, 100, 100, 100))
    with pytest.raises(ValueError):
        process(tmp_path / "missing.mp4", tmp_path / "out.mp4")
