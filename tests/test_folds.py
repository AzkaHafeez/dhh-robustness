import numpy as np
import pytest

from src.data.esc50 import split_indices


@pytest.mark.parametrize("fold", [1, 2, 3, 4, 5])
def test_split(esc50, fold):
    wavs, meta = esc50
    tr, va, te = split_indices(meta, fold)
    assert len(te) == 400 and (meta.fold.to_numpy()[te] == fold).all()
    assert len(tr) + len(va) == 1600 and 140 <= len(va) <= 180
    assert not set(tr) & set(va) and not (set(tr) | set(va)) & set(te)
    src = meta.src_file.to_numpy()
    assert not set(src[tr]) & set(src[va]), "validation shares a source recording with training"
    key = (meta.src_file.astype(str) + "_" + meta.target.astype(str)).to_numpy()
    assert not set(key[te]) & set(key[np.r_[tr, va]])
    assert len(np.unique(meta.target.to_numpy()[tr])) == 50
    assert wavs.shape == (2000, 80000)
