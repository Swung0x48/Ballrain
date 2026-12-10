import numpy as np
import pytest

from ballrain.segsearch.ownrows import merge


def part(path, run, delta_ms):
    data = dict(obs=np.zeros((4, 3), np.float32), act=np.arange(4),
                frame=np.arange(4), sector=np.ones(4), ball=np.ones(4),
                counter=np.array([0, 0, 1, 1]), run=np.array([run] * 4),
                runs=np.array([run]), features=np.array("{}"))
    if delta_ms is not None:
        data["delta_ms"] = np.float32(delta_ms)
    np.savez_compressed(path, **data)


def test_merge_preserves_frame_interval_and_training_metadata(tmp_path):
    source, out = tmp_path / "source.npz", tmp_path / "merged.npz"
    part(source, "own", 1000 / 264)
    merge(str(out), 4, [str(source)])
    with np.load(out) as z:
        assert float(z["delta_ms"]) == pytest.approx(1000 / 264)
        assert z["ranges"].tolist() == [[0, 4]]
        assert len(z["act"]) == 4


def test_merge_rejects_incompatible_legacy_frame_interval(tmp_path):
    current, legacy = tmp_path / "current.npz", tmp_path / "legacy.npz"
    part(current, "current", 1000 / 264)
    part(legacy, "legacy", None)
    with pytest.raises(ValueError, match="frame intervals"):
        merge(str(tmp_path / "merged.npz"), 8, [str(current), str(legacy)])
