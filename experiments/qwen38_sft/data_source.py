"""Read prepared JSONL samples on demand to bound host memory usage."""

import json
import random
from array import array

from miles.rollout.data_source import RolloutDataSource
from miles.utils.types import Sample


class _Rows:
    def __init__(self, path, seed):
        self.file = open(path, "rb")
        self.offsets = array("Q")
        offset = 0
        for line in self.file:
            if line.strip():
                self.offsets.append(offset)
            offset += len(line)
        self.order = range(len(self.offsets))
        self.seed = seed

    @property
    def samples(self):
        return self

    def __len__(self):
        return len(self.offsets)

    def shuffle(self, epoch):
        self.order = list(range(len(self)))
        random.Random(self.seed + epoch).shuffle(self.order)

    def __getitem__(self, batch_slice):
        samples = []
        for index in self.order[batch_slice]:
            self.file.seek(self.offsets[index])
            row = json.loads(self.file.readline())
            samples.append(Sample(prompt=row["messages"], metadata=row["metadata"]))
        return samples


class IndexedDataSource(RolloutDataSource):
    def __init__(self, args):
        # Keep Miles' batching, sample IDs and checkpoint cursor. Supply disk-backed rows.
        super().__init__(args.model_copy(update={"rollout_global_dataset": False}))
        self.args = args
        self.dataset = _Rows(args.prompt_data, args.rollout_seed)
        if args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)
