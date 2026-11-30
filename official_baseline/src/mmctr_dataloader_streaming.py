import numpy as np
import pandas as pd
import torch
import pyarrow.parquet as pq

from torch.utils.data import IterableDataset, DataLoader

class StreamingParquetDataset(IterableDataset):

    def __init__(self, data_path, batch_size=1024):
        super().__init__()

        self.data_path = data_path
        self.batch_size = batch_size

        self.parquet_file = pq.ParquetFile(data_path)
        self.num_samples = self.parquet_file.metadata.num_rows

    def __iter__(self):

        for batch in self.parquet_file.iter_batches(
            batch_size=self.batch_size
        ):
            yield batch.to_pandas()



class StreamingBatchCollator:

    def __init__(self, feature_map, item_info, max_len=50):

        self.feature_map = feature_map
        self.item_info = pd.read_parquet(item_info)
        self.max_len = max_len

        self.all_cols = set(
            list(feature_map.features.keys()) + feature_map.labels
        )

    def __call__(self, df):

        batch_dict = {}

        for col in df.columns:
            if col in self.all_cols:
                if col not in ["hist_seq", "item_id"]:
                    batch_dict[col] = torch.tensor(
                        df[col].to_numpy()
                    )

        histories = [
            seq[-self.max_len:]
            for seq in df["hist_seq"]
        ]

        batch_seqs = np.zeros(
            (len(histories), self.max_len),
            dtype=np.int64
        )

        for i, seq in enumerate(histories):
            batch_seqs[i, -len(seq):] = seq

        mask = torch.tensor(
            (batch_seqs > 0).astype(np.float32)
        )

        item_ids = df["item_id"].to_numpy()

        batch_items = np.concatenate(
            [batch_seqs, item_ids.reshape(-1, 1)],
            axis=1
        ).flatten()

        item_info = self.item_info.iloc[batch_items]

        item_dict = {}

        for col in item_info.columns:
            if col in self.all_cols:
                item_array = np.array(item_info[col].to_list())

                if col == "item_emb_d128":
                    item_dict[col] = torch.tensor(item_array, dtype=torch.float32)
                else:
                    item_dict[col] = torch.from_numpy(item_array)

        return batch_dict, item_dict, mask


class MMCTRStreamingDataLoader:

    def __init__(
        self,
        feature_map,
        data_path,
        item_info,
        batch_size=1024,
        max_len=50
    ):
        self.dataset = StreamingParquetDataset(
            data_path,
            batch_size=batch_size
        )

        self.collator = StreamingBatchCollator(
            feature_map,
            item_info,
            max_len=max_len
        )

        self.batch_size = batch_size
        self.num_samples = self.dataset.num_samples
        self.num_batches = int(
            np.ceil(self.num_samples / batch_size)
        )

    def __iter__(self):
        for df in self.dataset:
            yield self.collator(df)

    def __len__(self):
        return self.num_batches
