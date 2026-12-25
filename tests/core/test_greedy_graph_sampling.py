from unittest.mock import Mock

import torch
from minisgl.layers.embedding import ParallelLMHead


def test_tensor_parallel_greedy_matches_full_vocab_argmax() -> None:
    shards = [
        torch.tensor([[4, 4, 1], [-9, -8, -7], [0, 2, 1], [1, torch.nan, 2]], dtype=torch.bfloat16),
        torch.tensor(
            [[4, 4, 1000], [-5, -6, 1000], [3, 9, 1000], [torch.nan, 0, 1000]],
            dtype=torch.bfloat16,
        ),
    ]
    vocab_ranges = [(0, 3), (3, 2)]
    candidates = []
    for shard, (start, length) in zip(shards, vocab_ranges, strict=True):
        scores, indices = shard[:, :length].max(dim=-1)
        candidates.append(
            torch.stack((scores.float().view(torch.int32), indices.int() + start), -1)
        )
    full_vocab = torch.cat([shards[0], shards[1][:, :2]], dim=-1)
    expected = full_vocab.argmax(dim=-1)

    for shard, vocab_range, candidate in zip(shards, vocab_ranges, candidates, strict=True):
        head = ParallelLMHead.__new__(ParallelLMHead)
        head.tp_size = 2
        head.vocab_range = vocab_range
        head._comm = Mock()
        head._comm.all_gather.return_value = torch.cat(candidates, dim=0)

        assert torch.equal(head._sample_greedy(shard), expected)
        assert torch.equal(head._comm.all_gather.call_args.args[0], candidate)
