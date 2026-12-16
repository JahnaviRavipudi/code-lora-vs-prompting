"""CPU-only checks for the training helpers; the GPU training loop itself runs on Colab."""
from codetune.data import Pair
from codetune.train import TARGET_MODULES, pad_features, parse_args, split_pairs


def test_padding_masks_attention_and_loss():
    batch = pad_features(
        [
            {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
            {"input_ids": [8], "attention_mask": [1], "labels": [8]},
        ],
        pad_id=0,
    )
    assert batch["input_ids"] == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[-100, 6, 7], [8, -100, -100]]


def test_split_is_deterministic_disjoint_and_complete():
    pairs = [Pair(i, f"p{i}", f"c{i}") for i in range(50)]
    train, held = split_pairs(pairs, 0.1, seed=0)
    assert (train, held) == split_pairs(pairs, 0.1, seed=0)
    assert len(held) == 5 and len(train) == 45
    assert sorted(p.task_id for p in train + held) == list(range(50))
    assert train != split_pairs(pairs, 0.1, seed=1)[0]


def test_tiny_dataset_still_holds_one_out():
    train, held = split_pairs([Pair(0, "a", "b"), Pair(1, "c", "d")], 0.1, seed=0)
    assert len(held) == 1 and len(train) == 1


def test_defaults_target_every_projection():
    args = parse_args([])
    assert args.rank == 16 and args.alpha == 32 and not args.load_in_4bit
    assert set(TARGET_MODULES) >= {"q_proj", "v_proj", "down_proj"}
