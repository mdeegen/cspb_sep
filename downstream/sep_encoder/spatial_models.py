import inspect

import torch
import torch.nn as nn
from diarizen.models.eend.model_wavlm_conformer_gcc_solo_cspb_asr_sep_encoder import (
    Model as CSPBSpatialEncoder,
)


def load_pretrained_mask_head(checkpoint, mask_head):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    downstream = state.get("Downstream")
    if downstream is None:
        raise RuntimeError("Checkpoint enthält keinen Downstream-State")

    for prefix in ("mask_head.", "model."):
        mask_state = {
            key[len(prefix) :]: value
            for key, value in downstream.items()
            if key.startswith(prefix)
        }
        if mask_state:
            mask_head.load_state_dict(mask_state, strict=True)
            return

    raise RuntimeError(
        "Keine Masken-Head-Gewichte im Spatial-Pretraining-Checkpoint gefunden"
    )


def load_spatial_encoder(
    config,
    checkpoint=None,
    freeze=False,
    share_mag_phase_attention=True,
    checkpoint_type="s3prl",
):
    encoder_config = dict(config)

    signature = inspect.signature(CSPBSpatialEncoder.__init__)
    if "share_mag_phase_attention" not in signature.parameters:
        raise TypeError(
            "The isolated sep-encoder Spatial Encoder lacks "
            "the attention-sharing parameter"
        )

    encoder_config["share_mag_phase_attention"] = share_mag_phase_attention
    encoder = CSPBSpatialEncoder(**encoder_config)

    if checkpoint:
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint_type not in {"s3prl", "diarizen"}:
            raise ValueError(
                "checkpoint_type must be either 's3prl' or 'diarizen', "
                f"got {checkpoint_type!r}"
            )

        if checkpoint_type == "s3prl":
            if "Downstream" in state:
                downstream = state["Downstream"]
                encoder_state = None

                for prefix in (
                    "_spatial_encoder.",
                    "spatial_encoder.",
                    "model.0.",
                ):
                    candidate = {
                        key[len(prefix) :]: value
                        for key, value in downstream.items()
                        if key.startswith(prefix)
                    }

                    if candidate:
                        encoder_state = candidate
                        break

                if encoder_state is None:
                    raise RuntimeError(
                        "No spatial-encoder parameters found in checkpoint; "
                        f"available keys: {list(downstream)[:10]}"
                    )

                state = encoder_state
            else:
                state = state.get(
                    "state_dict",
                    state.get("model", state),
                )

            encoder.load_state_dict(state, strict=True)

        else:
            # DiariZen stores a direct model state_dict in
            # checkpoints/best/pytorch_model.bin.
            state = state.get(
                "state_dict",
                state.get("model", state),
            )

            # Support checkpoints saved with a DDP/module prefix.
            state = {key.removeprefix("module."): value for key, value in state.items()}

            # The DiariZen diarization classifier is not used by the
            # separation conditioning encoder.
            state = {
                key: value
                for key, value in state.items()
                if not key.startswith("classifier.")
            }

            missing, unexpected = encoder.load_state_dict(
                state,
                strict=False,
            )

            allowed_missing = {
                key for key in encoder.state_dict() if key.startswith("classifier.")
            }

            unexpected_missing = set(missing) - allowed_missing

            if unexpected_missing:
                raise RuntimeError(
                    "Unexpected missing keys while loading DiariZen "
                    f"checkpoint: {sorted(unexpected_missing)}"
                )

            if unexpected:
                raise RuntimeError(
                    "Unexpected keys while loading DiariZen checkpoint: "
                    f"{sorted(unexpected)}"
                )

            print(
                "Loaded DiariZen encoder weights. "
                f"Ignored classifier keys: {sorted(allowed_missing)}"
            )

    if freeze:
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)

        encoder.eval()

    return encoder


class FiLM(nn.Module):
    def __init__(self, feature_dim, conditioning_dim, hidden=128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(conditioning_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * feature_dim),
        )

    def forward(self, features, conditioning):
        if conditioning.ndim == 2:
            conditioning = conditioning[:, None, :]
        gamma, beta = self.projection(conditioning).chunk(2, dim=-1)
        return gamma * features + beta


class SpatialMaskHead(nn.Module):
    def __init__(self, input_dim, num_bins, num_speakers=2, mask_activation="relu"):
        super().__init__()
        self.output = nn.Linear(input_dim, num_bins * num_speakers)
        if mask_activation == "relu":
            self.activation = nn.ReLU()
        elif mask_activation == "none":
            self.activation = nn.Identity()
        elif mask_activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported mask activation: {mask_activation}")
        self.num_bins = num_bins
        self.num_speakers = num_speakers

    def forward(self, x):
        masks = self.activation(self.output(x))
        return masks.view(x.size(0), x.size(1), self.num_speakers, self.num_bins)


class FiLMSeparationRNN(nn.Module):
    def __init__(
        self,
        input_dim,
        conditioning_dim,
        num_bins,
        num_speakers=2,
        hidden_size=256,
        num_layers=3,
        dropout=0.1,
        mask_activation="relu",
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        if mask_activation == "relu":
            self.mask_activation = nn.ReLU()
        elif mask_activation == "none":
            self.mask_activation = nn.Identity()
        elif mask_activation == "sigmoid":
            self.mask_activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported mask activation: {mask_activation}")
        current = input_dim
        for index in range(num_layers):
            self.layers.append(FiLM(current, conditioning_dim))
            self.layers.append(
                nn.LSTM(current, hidden_size, 1, batch_first=True, bidirectional=True)
            )
            current = 2 * hidden_size
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(current, num_bins * num_speakers)
        self.num_bins, self.num_speakers = num_bins, num_speakers

    def forward(self, features, conditioning):
        x = features
        for index, layer in enumerate(self.layers):
            if index % 2 == 0:
                x = layer(x, conditioning)
            else:
                x, _ = layer(x)
                x = self.dropout(x)
        masks = self.mask_activation(self.output(x))
        return masks.view(x.size(0), x.size(1), self.num_speakers, self.num_bins)


class SepRNN(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        num_bins,
        rnn="lstm",
        num_spks=2,
        num_layers=3,
        hidden_size=896,
        dropout=0.0,
        non_linear="relu",
        bidirectional=True,
    ):
        super(SepRNN, self).__init__()
        self.num_bins = num_bins
        self.num_spks = num_spks
        rnn = rnn.upper()
        if rnn not in ["RNN", "LSTM", "GRU"]:
            raise ValueError("Unsupported rnn type: {}".format(rnn))
        self.rnn = getattr(torch.nn, rnn)(
            input_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.drops = torch.nn.Dropout(p=dropout)
        self.linear = torch.nn.Linear(
            hidden_size * 2 if bidirectional else hidden_size, num_bins * self.num_spks
        )
        self.non_linear = {
            "relu": torch.nn.functional.relu,
            "sigmoid": torch.sigmoid,
            "tanh": torch.nn.functional.tanh,
            "none": torch.nn.Identity(),
        }[non_linear]

    def forward(self, x):
        x, _ = self.rnn(x)
        x = self.drops(x)
        output = self.non_linear(self.linear(x)).view(x.size(0), x.size(1), 2, -1)
        return output
