import numpy as np
import torch

from urdu_llm.cpt.train import TokenWindowDataset


def test_model_receives_unshifted_causal_labels(tmp_path):
    source = tmp_path / "validation.bin"
    np.arange(32, dtype="<u2").tofile(source)
    dataset = TokenWindowDataset(source, None, block_size=8, samples=1,
                                 urdu_fraction=1.0, seed=2026)
    item = dataset[0]
    assert torch.equal(item["input_ids"], item["labels"])
    assert item["input_ids"].shape == (8,)
