import math
from pathlib import Path

import numpy as np
import paderbox as pb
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
    """Separation dataset using the same GCC pipeline as ASR HSCMA.

    GCC uses 1024-point STFTs, 320-sample shifts (20 ms), 125-3500 Hz,
    selected AMI microphones [0, 2, 4, 6], and the magnitude channel exactly
    as in downstream/asr_enc_hscma/dataset_spatial.py.
    """

    def __init__(self, data_dir, rate=16000, chunk_size=4.0, n_fft=512,
                 hop_length=160, win_length=400, ref_channel=0,
                 spatial_fft=1024, spatial_shift=320,
                 spatial_fmin=125, spatial_fmax=3500,
                 spatial_channels=(0, 2, 4, 6), spatial_scp=None, **kwargs):
        self.root = Path(data_dir)
        self.rate = rate
        self.chunk_size = int(chunk_size * rate) if chunk_size > 0 else -1
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, win_length
        self.ref_channel = ref_channel
        self.spatial_fft, self.spatial_shift = spatial_fft, spatial_shift
        self.spatial_fmin, self.spatial_fmax = spatial_fmin, spatial_fmax
        self.spatial_channels = list(spatial_channels)
        self.wav = read_scp(self.root / "wav.scp")
        self.mix = read_scp(self.root / "mix.scp")
        spatial_path = self.root / spatial_scp if spatial_scp else None
        self.spatial = read_scp(spatial_path) if spatial_path and spatial_path.exists() else self.mix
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

    def _pad_data(self, data):
        length = data.shape[-1]
        n_ref = math.floor((length - 400) / 320) + 1
        n_big = math.floor((length - self.spatial_fft) / 320) + 1
        target = (max(n_ref, n_big) - 1) * 320 + self.spatial_fft
        pad = max(0, target - length)
        if pad:
            data = np.concatenate([data, np.repeat(data[:, -1:], pad, axis=1)], axis=1)
        return data

    def _gcc_features(self, audio):
        if audio.ndim != 2:
            raise ValueError("spatial input must be multichannel")
        if max(self.spatial_channels) >= audio.shape[1]:
            raise ValueError(f"Requested channels {self.spatial_channels}, audio has {audio.shape[1]}")
        audio = audio[:, self.spatial_channels].T
        data = self._pad_data(audio)
        sigs_stft = pb.transform.stft(
            data, size=self.spatial_fft, shift=self.spatial_shift,
            pad=False, fading=False
        )
        magnitude = torch.from_numpy(
            np.abs(pb.transform.stft(
                data[0], size=self.spatial_fft, shift=self.spatial_shift,
                pad=False, fading=False
            ))[:, int(round(self.spatial_fmin / (self.rate / 2) * (self.spatial_fft // 2 + 1))):
            int(round(self.spatial_fmax / (self.rate / 2) * (self.spatial_fft // 2 + 1)))]
        )
        gcc = get_gcc_for_all_channel_pairs_torch(
            torch.from_numpy(sigs_stft), f_min=self.spatial_fmin,
            f_max=self.spatial_fmax, apply_ifft=False
        )
        return torch.cat([gcc, magnitude[:, None, :]], dim=1).to(torch.complex64)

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
        src_mag, tgt_mag = src.abs() + 1e-10, tgt.abs() + 1e-10
        return (torch.from_numpy(main), torch.from_numpy(target), torch.from_numpy(mix),
                src_mag, tgt_mag, src / src_mag, tgt / tgt_mag, self._gcc_features(spatial), utt)

    @staticmethod
    def collate_fn(batch):
        batch = sorted(batch, key=lambda item: -item[1].shape[-1])
        main, target, mix, src_mag, tgt_mag, src_phase, tgt_phase, gcc, utt = zip(*batch)
        return (list(main), torch.stack(mix), torch.stack(target), torch.stack(src_mag),
                torch.stack(tgt_mag), torch.stack(src_phase), torch.stack(tgt_phase), list(gcc), list(utt))
