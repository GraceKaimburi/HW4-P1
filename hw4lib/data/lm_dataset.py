from typing import Tuple, List
import os
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset 
from torch.nn.utils.rnn import pad_sequence
from .tokenizer import H4Tokenizer

class LMDataset(Dataset):
    def __init__(self, partition: str, config: dict, tokenizer: H4Tokenizer):
        self.config = config
        self.partition = partition
        self.tokenizer = tokenizer

        # Get special token IDs by encoding the literal token strings
        self.eos_token = tokenizer.encode('[EOS]')[0]
        self.sos_token = tokenizer.encode('[SOS]')[0]
        self.pad_token = tokenizer.encode('[PAD]')[0]

        self.text_dir = os.path.join(config['root'], partition)
        self.text_files = sorted([
            os.path.join(self.text_dir, f) for f in os.listdir(self.text_dir) if f.endswith('.npy')
        ])

        subset_size = config.get('subset_size', None)
        if subset_size is not None:
            self.text_files = self.text_files[:subset_size]

        self.transcripts_shifted = []
        self.transcripts_golden = []
        self.total_chars = 0
        self.total_tokens = 0
        self.text_max_len = 0

        print(f"Loading transcripts for {partition} partition...")
        for file in tqdm(self.text_files):
            transcript = np.load(file, allow_pickle=True).item()
            if not isinstance(transcript, str):
                transcript = str(transcript)
            self.total_chars += len(transcript)

            tokenized = tokenizer.encode(transcript)
            self.total_tokens += len(tokenized)
            self.text_max_len = max(self.text_max_len, len(tokenized) + 1)

            shifted = [self.sos_token] + tokenized
            golden = tokenized + [self.eos_token]
            self.transcripts_shifted.append(shifted)
            self.transcripts_golden.append(golden)

        self.avg_chars_per_token = self.total_chars / self.total_tokens if self.total_tokens > 0 else 0
        if len(self.transcripts_shifted) != len(self.transcripts_golden):
            raise ValueError("Shifted and golden transcripts are misaligned")
        self.length = len(self.transcripts_shifted)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        return torch.LongTensor(self.transcripts_shifted[idx]), torch.LongTensor(self.transcripts_golden[idx])

    def collate_fn(self, batch):
        shifted, golden = zip(*batch)
        lengths = torch.tensor([len(s) for s in shifted])
        padded_shifted = pad_sequence(shifted, batch_first=True, padding_value=self.pad_token)
        padded_golden = pad_sequence(golden, batch_first=True, padding_value=self.pad_token)
        return padded_shifted, padded_golden, lengths
