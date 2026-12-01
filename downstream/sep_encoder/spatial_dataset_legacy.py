from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from diarizen.spatial_features.gcc_phat import get_gcc_for_all_channel_pairs_torch


def read_scp(path):
    result = {}
    with open(path) as handle:
        for line in handle:
            fields = line.rstrip("\n").split(None, 1)
            if len(fields) == 2:
                result[fields[0]] = fields[1]
    return result


class SpatialSeparationDataset(Dataset):
    """Separation dataset that also returns GCC features from ``spatial.scp``."""

    def __init__(self, data_dir, rate=16000, chunk_size=4.0, n_fft=512,
                 hop_length=160, win_length=400, ref_channel=0,
                 spatial_scp="spatial.scp", spatial_fft=1024,
                 spatial_fmin=125, spatial_fmax=3500, **kwargs):
        self.root = Path(data_dir)
        self.rate = rate
        self.chunk_size = int(chunk_size * rate) if chunk_size > 0 else -1
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, win_length
        self.ref_channel = ref_channel
        self.spatial_fft = spatial_fft
        self.spatial_fmin, self.spatial_fmax = spatial_fmin, spatial_fmax
        self.wav = read_scp(self.root / "wav.scp")
        self.mix = read_scp(self.root / "mix.scp")
        self.spatial = read_scp(self.root / spatial_scp) if (self.root / spatial_scp).exists() else self.mix
        self.s1, self.s2 = read_scp(self.root / "s1.scp"), read_scp(self.root / "s2.scp")
        self.uttlist = sorted(set(self.wav) & set(self.mix) & set(self.spatial) & set(self.s1) & set(self.s2))
        if not self.uttlist:
            raise RuntimeError(f"No aligned separation entries in {self.root}")

    def __len__(self):
        return len(self.uttlist)

    def _read(self, path):
        audio, sample_rate = sf.read(path, dtype="float32")
        if sample_rate != self.rate:
            raise ValueError(f"Expected {self.rate} Hz, got {sample_rate}: {path}")
        return audio

    def _gcc(self, audio):
        if audio.ndim != 2 or audio.shape[1] < 2:
            raise ValueError("spatial.scp must point to multichannel WAV files")
        size, shift = self.spatial_fft, self.hop_length
        audio = audio.T
        if audio.shape[1] < size:
            audio = np.pad(audio, ((0, 0), (0, size - audio.shape[1])))
        frames = [audio[:, i:i + size] for i in range(0, audio.shape[1] - size + 1, shift)]
        stft = np.stack([np.fft.rfft(frame, n=size, axis=-1) for frame in frames])
        gcc = get_gcc_for_all_channel_pairs_torch(
            torch.from_numpy(stft), f_min=self.spatial_fmin,
            f_max=self.spatial_fmax, apply_ifft=False
        )
        return gcc.float()

    def __getitem__(self, index):
        utt = self.uttlist[index]
        main = self._read(self.wav[utt])
        mix = self._read(self.mix[utt])
        spatial = self._read(self.spatial[utt])
        target = np.stack([self._read(self.s1[utt]), self._read(self.s2[utt])])
        if main.ndim == 2:
            main = main[:, self.ref_channel]
        if mix.ndim == 2:
            mix = mix[:, self.ref_channel]
        if spatial.ndim != 2:
            raise ValueError(f"Spatial audio is not multichannel: {utt}")
        length = min(len(main), len(mix), target.shape[1], spatial.shape[0])
        main, mix, target, spatial = main[:length], mix[:length], target[:, :length], spatial[:length]
        if self.chunk_size > 0:
            if length > self.chunk_size:
                start = np.random.randint(0, length - self.chunk_size + 1)
                main, mix = main[start:start + self.chunk_size], mix[start:start + self.chunk_size]
                target, spatial = target[:, start:start + self.chunk_size], spatial[start:start + self.chunk_size]
            else:
                pad = self.chunk_size - length
                main, mix = np.pad(main, (0, pad)), np.pad(mix, (0, pad))
                target = np.pad(target, ((0, 0), (0, pad)))
                spatial = np.pad(spatial, ((0, pad), (0, 0)))
        window = torch.hann_window(self.win_length)
        src = torch.stft(torch.from_numpy(mix), self.n_fft, self.hop_length, self.win_length, window=window, return_complex=True)
        tgt = torch.stft(torch.from_numpy(target), self.n_fft, self.hop_length, self.win_length, window=window, return_complex=True)
        src = src.transpose(0, 1).unsqueeze(0)
        tgt = tgt.transpose(1, 2)
        src_mag = src.abs() + 1e-10
        tgt_mag = tgt.abs() + 1e-10
        return (torch.from_numpy(main), torch.from_numpy(target), torch.from_numpy(mix),
                src_mag, tgt_mag, src / src_mag, tgt / tgt_mag, self._gcc(spatial), utt)

    @staticmethod
    def collate_fn(batch):
        batch = sorted(batch, key=lambda item: -item[1].shape[-1])
        main, target, mix, src_mag, tgt_mag, src_phase, tgt_phase, gcc, utt = zip(*batch)
        return (list(main), torch.stack(target), torch.stack(mix), torch.stack(src_mag),
                torch.stack(tgt_mag), torch.stack(src_phase), torch.stack(tgt_phase), list(gcc), list(utt))
