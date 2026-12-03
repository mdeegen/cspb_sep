from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from asteroid.metrics import get_metrics

COMPUTE_METRICS = ["si_sdr"]

from .expert_base import DownstreamExpert as BaseExpert
from .spatial_dataset import SpatialSeparationDataset
from .spatial_models import (
    load_spatial_encoder,
    load_pretrained_mask_head,
    SpatialMaskHead,
    FiLMSeparationRNN,
    SepRNN,
)
from s3prl.downstream.sep_ami.loss import MaskLoss


class DownstreamExpert(BaseExpert):
    """Spatial-encoder pretraining and frozen-encoder FiLM separation."""

    def __init__(
        self, upstream_dim, upstream_rate, downstream_expert, expdir, **kwargs
    ):
        nn.Module.__init__(self)
        self.upstream_dim = upstream_dim
        self.upstream_rate = upstream_rate
        self.datarc = downstream_expert["datarc"]
        self.loaderrc = downstream_expert["loaderrc"]
        self.modelrc = downstream_expert["modelrc"]
        self.conditioning_type = self.modelrc.get("conditioning_type", "embedding")
        self.expdir = expdir
        # self.register_buffer("best_score", torch.tensor(float("inf")))
        self.register_buffer("best_score", torch.ones(1) * -10000)
        self.mode = self.modelrc.get("mode", "conditioned")
        self.objective = MaskLoss(
            self.modelrc.get("mask_type", "AM"),
            self.modelrc.get("loss_type", "L1"),
            self.datarc["num_speakers"],
        )
        self.spatial_config = self.modelrc["spatial_encoder"]["config"]
        self.share_mag_phase_attention = self.modelrc["spatial_encoder"].get(
            "share_mag_phase_attention", True
        )
        self.spatial_dim = int(self.modelrc["spatial_encoder"]["output_dim"])
        self._spatial_encoder = load_spatial_encoder(
            self.spatial_config,
            self.modelrc["spatial_encoder"].get("checkpoint"),
            freeze=self.mode == "conditioned"
            and self.modelrc["spatial_encoder"].get("freeze", True),
            share_mag_phase_attention=self.share_mag_phase_attention,
            checkpoint_type=self.modelrc["spatial_encoder"].get(
                "checkpoint_type",
                "s3prl",
            ),
        )
        bins = self.datarc["n_fft"] // 2 + 1
        mask_activation = self.modelrc.get("mask_activation", "none")
        if self.mode == "spatial_pretrain":
            # self.mask_head = SpatialMaskHead(
            #     self.spatial_dim,
            #     bins,
            #     self.datarc["num_speakers"],
            #     mask_activation=mask_activation,
            # )
            # self.model = self.mask_head
            # TODO: input dim und concatenate? später das concatenate machen? Und wird model richtig aufgerufne
            # self.mask_head = SepRNN(
            #     input_dim=self.spatial_dim,
            #     num_bins=bins,
            #     rnn="lstm",
            #     num_spks=self.datarc["num_speakers"],
            #     num_layers=self.modelrc.get("rnn_layers", 3),
            #     hidden_size=self.modelrc.get("hidden_size", 256),
            #     dropout=self.modelrc.get("dropout", 0.1),
            #     non_linear="none",
            #     bidirectional=True,
            # )
            self.concatenate = self.datarc.get("concatenate", True)
            input_dim = (
                self.spatial_dim + bins if self.concatenate else self.spatial_dim
            )

            self.mask_head = SepRNN(
                input_dim=input_dim,
                num_bins=bins,
                rnn="lstm",
                num_spks=self.datarc["num_speakers"],
                num_layers=self.modelrc.get("rnn_layers", 3),
                hidden_size=self.modelrc.get("hidden_size", 256),
                dropout=self.modelrc.get("dropout", 0.1),
                non_linear="none",
                bidirectional=True,
            )
            self.model = self.mask_head
        elif self.mode == "conditioned":
            input_dim = upstream_dim + bins
            conditioning_dim = self.spatial_dim

            if self.conditioning_type == "predicted_mask":
                mask_config = self.modelrc["mask_conditioning"]
                mask_input_dim = (
                    self.spatial_dim + bins
                    if mask_config.get("concatenate", True)
                    else self.spatial_dim
                )

                self.mask_head = SepRNN(
                    input_dim=mask_input_dim,
                    num_bins=bins,
                    rnn="lstm",
                    num_spks=self.datarc["num_speakers"],
                    num_layers=mask_config.get("rnn_layers", 3),
                    hidden_size=mask_config.get("hidden_size", 256),
                    dropout=mask_config.get("dropout", 0.1),
                    non_linear="none",
                    bidirectional=True,
                )
                load_pretrained_mask_head(
                    self.modelrc["spatial_encoder"]["checkpoint"],
                    self.mask_head,
                )
                mask_head_frozen = mask_config.get("freeze", True)
                self.mask_head.requires_grad_(not mask_head_frozen)
                if mask_head_frozen:
                    self.mask_head.eval()

                conditioning_dim = self.datarc["num_speakers"] * bins
            elif self.conditioning_type != "embedding":
                raise ValueError(f"Unknown conditioning_type: {self.conditioning_type}")

            self.model = FiLMSeparationRNN(
                input_dim=input_dim,
                conditioning_dim=conditioning_dim,
                num_bins=bins,
                num_speakers=self.datarc["num_speakers"],
                hidden_size=self.modelrc.get("hidden_size", 256),
                num_layers=self.modelrc.get("rnn_layers", 3),
                dropout=self.modelrc.get("dropout", 0.1),
                mask_activation=mask_activation,
            )
        else:
            raise ValueError(f"Unknown sep_encoder mode: {self.mode}")

        self.train_dataset = self._dataset(
            self.loaderrc["train_dir"], self.datarc["chunk_size"]
        )
        self.dev_dataset = self._dataset(self.loaderrc["dev_dir"], -1)
        self.test_dataset = self._dataset(self.loaderrc["test_dir"], -1)

    def _dataset(self, path, chunk_size):
        return SpatialSeparationDataset(
            path,
            rate=self.datarc["rate"],
            chunk_size=chunk_size,
            n_fft=self.datarc["n_fft"],
            hop_length=self.datarc["hop_length"],
            win_length=self.datarc["win_length"],
            ref_channel=self.datarc.get("ref_channel", 0),
            spatial_scp=self.datarc.get("spatial_scp"),
            spatial_fft=self.datarc.get("spatial_fft", 1024),
            spatial_shift=self.datarc.get("spatial_shift", 320),
            spatial_channels=self.datarc.get("spatial_channels", [0, 2, 4, 6]),
            spatial_fmin=self.datarc.get("spatial_fmin", 125),
            spatial_fmax=self.datarc.get("spatial_fmax", 3500),
        )

    def _get_train_dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.loaderrc["train_batchsize"],
            shuffle=True,
            num_workers=self.loaderrc["num_workers"],
            collate_fn=dataset.collate_fn,
            pin_memory=True,
        )

    def _get_eval_dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.loaderrc["eval_batchsize"],
            shuffle=False,
            num_workers=4,
            collate_fn=dataset.collate_fn,
            pin_memory=True,
        )

    def _encode_spatial(self, spatial_features):
        spatial = torch.nn.utils.rnn.pad_sequence(spatial_features, batch_first=True)
        encoded = self._spatial_encoder(spatial)
        if isinstance(encoded, (tuple, list)):
            encoded = encoded[0]
        return encoded

    def forward(
        self,
        mode,
        features,
        src_audio,
        tgt_audios,
        src_stft_mag,
        tgt_stft_mag,
        src_stft_phase,
        tgt_stft_phase,
        spatial_features,
        uttname_list,
        records,
        **kwargs,
    ):
        device = next(self.model.parameters()).device
        if src_audio.ndim != 2 or tgt_audios.ndim != 3:
            raise ValueError(
                f"Expected src_audio (B,T) and tgt_audios (B,S,T), got {tuple(src_audio.shape)} and {tuple(tgt_audios.shape)}"
            )
        spatial_features = [item.to(device) for item in spatial_features]
        conditioning = self._encode_spatial(spatial_features)
        # HSCMA GCC features and WavLM are 20 ms; separation STFT is 10 ms.
        # Keep the encoder frame rate identical to ASR and expand only here.
        conditioning = torch.repeat_interleave(conditioning, 2, dim=1)
        src_mag = src_stft_mag[:, 0].to(device)
        tgt_mag = tgt_stft_mag.to(device)
        src_phase = src_stft_phase[:, 0].to(device)
        tgt_phase = tgt_stft_phase.to(device)
        min_length = min(conditioning.size(1), src_mag.size(1), tgt_mag.size(2))
        conditioning = conditioning[:, :min_length]
        src_mag = src_mag[:, :min_length]
        tgt_mag = tgt_mag[:, :, :min_length]
        src_phase = src_phase[:, :min_length]
        tgt_phase = tgt_phase[:, :, :min_length]

        if self.mode == "spatial_pretrain":
            if self.concatenate:
                # print(
                #     f"Concatenating conditioning and log1p(src_mag) for mask head input. Shape: ",
                #     conditioning.shape,
                #     src_mag.shape,
                # )
                head_input = torch.cat([conditioning, torch.log1p(src_mag)], dim=-1)
            else:
                head_input = conditioning

            prediction = self.mask_head(head_input)
            # prediction = self.mask_head(conditioning)
        else:
            features = torch.stack(features).to(device)
            if self.upstream_rate == 320:
                features = torch.repeat_interleave(features, 2, dim=1)
            features = features[:, :min_length]
            model_input = torch.cat([features, torch.log1p(src_mag)], dim=-1)

            if (
                self.mode == "conditioned"
                and self.conditioning_type == "predicted_mask"
            ):
                mask_input = (
                    torch.cat([conditioning, torch.log1p(src_mag)], dim=-1)
                    if self.modelrc["mask_conditioning"].get("concatenate", True)
                    else conditioning
                )
                predicted_masks = self.mask_head(mask_input)
                conditioning = predicted_masks.flatten(start_dim=2)

            prediction = self.model(model_input, conditioning)

        src_audio = src_audio.to(device)
        tgt_audios = tgt_audios.to(device)
        loss, perm_list, _ = self.objective(
            prediction,
            src_mag,
            tgt_mag,
            src_phase,
            tgt_phase,
            src_audio,
            tgt_audios,
        )
        records["loss"].append(float(loss.detach().cpu()))

        if mode in {"dev", "test"}:
            pred_stft_mag = src_mag.unsqueeze(1) * prediction.permute(0, 2, 1, 3)
            pred_stft = pred_stft_mag * src_phase.unsqueeze(1)
            batch_size, num_sources = pred_stft.shape[:2]
            pred_audio = torch.istft(
                pred_stft.reshape(
                    batch_size * num_sources, pred_stft.size(2), pred_stft.size(3)
                ).permute(0, 2, 1),
                n_fft=self.datarc["n_fft"],
                hop_length=self.datarc["hop_length"],
                win_length=self.datarc["win_length"],
                window=torch.hann_window(self.datarc["win_length"], device=device),
                center=True,
            ).reshape(batch_size, num_sources, -1)
            pred_audio_padded = torch.zeros_like(tgt_audios)
            copy_length = min(pred_audio.size(2), tgt_audios.size(2))
            pred_audio_padded[:, :, :copy_length] = pred_audio[:, :, :copy_length]
            # target_for_metrics = tgt_audios[:, perm_list[0], :pred_audio_padded.size(2)]
            # metrics = get_metrics(
            #     src_audio.detach().cpu().numpy(),
            #     target_for_metrics.detach().cpu().numpy(),
            #     pred_audio_padded.detach().cpu().numpy(),
            #     sample_rate=self.datarc["rate"],
            #     metrics_list=COMPUTE_METRICS,
            #     compute_permutation=False,
            # )
            target_for_metrics = tgt_audios[
                0, perm_list[0], : pred_audio_padded.size(2)
            ]
            metrics = get_metrics(
                src_audio.detach().cpu().numpy(),
                target_for_metrics.detach().cpu().numpy(),
                pred_audio_padded[0].detach().cpu().numpy(),
                sample_rate=self.datarc["rate"],
                metrics_list=COMPUTE_METRICS,
                compute_permutation=False,
            )
            for metric in COMPUTE_METRICS:
                improvement = metrics[metric] - metrics["input_" + metric]
                records[metric].append(float(improvement))
        return loss

    def log_records(
        self, mode, records, logger, global_step, batch_ids, total_batch_num, **kwargs
    ):
        loss = float(np.mean(records["loss"]))
        logger.add_scalar(f"sep_encoder/{mode}-loss", loss, global_step=global_step)
        save_names = []
        if mode in {"dev", "test"} and "si_sdr" in records:
            si_sdr = float(np.mean(records["si_sdr"]))
            logger.add_scalar(
                f"sep_encoder/{mode}-si_sdr_improvement",
                si_sdr,
                global_step=global_step,
            )
            with (Path(self.expdir) / f"{mode}_metrics.txt").open("w") as output:
                print(f"loss: {loss:.6f}", file=output)
                print(f"si_sdr_improvement: {si_sdr:.6f}", file=output)
        # if mode == "dev" and loss < float(self.best_score):
        #     self.best_score.fill_(loss)
        #     save_names.append(f"best-states-{mode}.ckpt")
        # return save_names
        save_ckpt = []
        if not mode == "train":
            assert "si_sdr" in records
            if mode == "dev" and np.mean(records["si_sdr"]) > self.best_score:
                self.best_score = torch.ones(1) * np.mean(records["si_sdr"])
                save_ckpt.append(f"best-states-{mode}.ckpt")
        return save_ckpt

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "conditioned" and self.modelrc["spatial_encoder"].get(
            "freeze", True
        ):
            self._spatial_encoder.eval()
        if (
            self.mode == "conditioned"
            and self.conditioning_type == "predicted_mask"
            and getattr(self, "mask_head", None) is not None
            and self.modelrc.get("mask_conditioning", {}).get("freeze", True)
        ):
            self.mask_head.eval()
        return self
