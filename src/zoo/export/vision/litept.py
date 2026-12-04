"""LitePT semantic segmentation export (CVPR 2026, prs-eth/LitePT).

The backbone is the native port of ``zoo.model.litept``; the weights are the
official checkpoints published with the paper.
"""

import math
import os
import pickle
from pathlib import Path
from typing import NamedTuple

import pooch
import torch
from torch import nn

from zoo.model.litept import (
    Block,
    Embedding,
    GridPoolMax,
    GridUnpooling,
    LitePTSegmentor,
    Point,
    PointLayout,
    PointROPEAttention,
    SubMConv3dOp,
    build_litept,
)

from .. import EXPORT

# Official checkpoints published with the paper on
# https://huggingface.co/prs-eth/LitePT/tree/main, one per released
# semantic-segmentation config. The instance-segmentation checkpoints need the
# PointGroup head, which the standalone LitePT package does not ship.
_LITEPT_URL = "https://huggingface.co/prs-eth/LitePT/resolve/main"
_LITEPT_WEIGHTS = {
    # (variant, dataset): (run, sha256 of model/model_best.pth)
    ("small", "nuscenes"): (
        "nuscenes-semseg-litept-small-v1m1",
        "95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30",
    ),
    ("small", "waymo"): (
        "waymo-semseg-litept-small-v1m1",
        "1cdd94d67885734a4baee7f407547cb2eee44e5fb374f686def9ac8c92c36f8f",
    ),
    ("small", "scannet"): (
        "scannet-semseg-litept-small-v1m1",
        "4fc1c7780acaab6b68d34ed10ba6a44e73d2a820894fb4242b96750d34b6fcd3",
    ),
    ("small", "structured3d"): (
        "structured3d-semseg-litept-small-v1m1",
        "3acf34122130a48422b77abd0caf086fb3d8d9a7f1964194613daa69c7a2e036",
    ),
    ("base", "structured3d"): (
        "structured3d-semseg-litept-base-v1m1",
        "53b18ba61d02d9f24244e02b788acaa45427a6a66cda2d6086291286d2f320a4",
    ),
    ("large", "structured3d"): (
        "structured3d-semseg-litept-large-v1m1",
        "e50bd2161362de1b4a602e17eace5d819f9c2f9eebfe62dbf0708e18691d3fa2",
    ),
    ("large", "nuscenes"): (
        "nuscenes-semseg-litept-large-v1m1",
        "8cb963dc6a3d53b9175cb0cc587464308d1f6c90e0993860036ed11df42076c6",
    ),
}


class _Dataset(NamedTuple):
    """What the reference data pipelines feed the backbone."""

    in_channels: int  # xyz + intensity for LiDAR, color + normal for RGB-D
    num_classes: int
    grid_size: float  # voxel size of the pipeline's ``GridSample``


_DATASETS = {
    "nuscenes": _Dataset(4, 16, 0.05),
    "waymo": _Dataset(4, 22, 0.05),
    "scannet": _Dataset(6, 20, 0.02),
    "structured3d": _Dataset(6, 25, 0.02),
}


def litept_weights_dir() -> Path:
    """Cache directory of the official checkpoints (``LITEPT_WEIGHTS_DIR``)."""
    cache = os.environ.get("LITEPT_WEIGHTS_DIR")
    return Path(cache) if cache else Path(pooch.os_cache("zoo")) / "litept"


def fetch_litept_weights(variant: str, dataset: str, progressbar: bool = True) -> Path:
    """Download an official LitePT checkpoint into the pooch cache.

    The download is verified against a pinned SHA-256 and reused on later runs.
    """
    run, digest = _LITEPT_WEIGHTS[(variant, dataset)]
    return Path(
        pooch.retrieve(
            url=f"{_LITEPT_URL}/{run}/model/model_best.pth",
            known_hash=digest,
            fname=f"{run}.pth",
            path=litept_weights_dir(),
            progressbar=progressbar,
        )
    )


class _Skipped:
    """Stand-in for everything in a checkpoint that is not a tensor."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        pass


class _TensorOnlyUnpickler(pickle.Unpickler):
    """Unpickler that resolves the tensor protocol only; the rest is inert."""

    _TENSOR_PROTOCOL = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) in self._TENSOR_PROTOCOL:
            return super().find_class(module, name)
        return _Skipped


class _tensor_only_pickle:
    """Stand-in for the ``pickle`` module carrying the tensor-only unpickler."""

    __name__ = __name__  # torch.load probes the module name for a dill check
    Unpickler = _TensorOnlyUnpickler


def read_state_dict(checkpoint: str | os.PathLike) -> dict[str, torch.Tensor]:
    """Load a LitePT state dict (accepts the official ``state_dict`` wrapper)."""
    # the official file also pickles the optimizer, LR-scheduler and GradScaler
    # state, and refers to numpy and the builtin getattr: too much to allowlist
    # for weights_only=True. Only the tensor protocol is resolved instead, no
    # other checkpoint code runs.
    state = torch.load(
        checkpoint,
        map_location="cpu",
        pickle_module=_tensor_only_pickle,
        weights_only=False,
    )
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    assert isinstance(state, dict)
    return {key.removeprefix("module."): value for key, value in state.items()}


def _synthetic_voxels(num_points: int) -> torch.Tensor:
    """Unique voxel coordinates at half occupancy, as export inputs."""
    side = math.ceil((2 * num_points) ** (1 / 3))
    generator = torch.Generator().manual_seed(0)
    flat = torch.randperm(side**3, generator=generator)[:num_points]
    return torch.stack([flat // side**2, (flat // side) % side, flat % side], 1)


@EXPORT.register("litept")
class ExportLitePT(nn.Module):
    """LitePT semantic segmentation: a point cloud in, class logits out.

    This is ``zoo.model.litept.LitePTSegmentor`` with its reference forward; the
    inputs are what the ``Collect`` transform of the reference data pipeline
    hands to the model.

    Inputs:
        feat: ``(N, in_channels)`` per-voxel features, as the reference
            pipelines collect them: xyz + intensity for nuScenes and Waymo
            (``zoo.model.litept.grid_sample`` yields this form), color / 255 +
            normal for ScanNet and Structured3D.
        grid_coord: ``(N, 3)`` int64 voxel indices, one row per voxel.
        offset: ``(B,)`` int64 end index of every cloud in the packed input.

    Outputs:
        seg_logits: ``(N, num_classes)`` class scores of every voxel.

    Examples:
        uv run zoo-export litept
        uv run zoo-export litept --variant=base --dataset=structured3d

    .. note::
        Point and cloud counts are dynamic in the exported model. The layout
        bookkeeping (serialization orders, neighbour tables, pooling clusters,
        patch padding) runs inside the graph, as ``PointLayout``: a ``TopK``
        over every point, ``Unique``, ``NonZero``, ``CumSum`` and ``Range`` of
        data-dependent sizes. onnxruntime runs it; TensorRT does not: its
        parser rejects the ``Unique`` (trtexec 10.16), while the rest of the
        model builds as it is.
        ``--export-with-hier`` makes ``PointLayout`` a single sub-function of
        the combined model, taking ``grid_coord`` and ``offset``; the other
        functions are plain network. Add ``-d <dir>`` to keep its body as
        ``PointLayout_<i>.onnx``. An engine build swaps the function for the
        TensorRT ``PointLayout`` plugin, and the sparse convolution and the
        grid pooling (``SubMConv3dOp``, ``GridPoolMax``, whose dense
        formulation materializes every point's neighbours) for their
        gather-GEMM plugins (``xpu-low-level/src/nvidia/plugins/litept``):
        ``xpu nv dump litept.onnx --nested-operators 'PointLayout.*'
        'SubMConv3dOp.*' 'GridPoolMax.*'``. A ``torch.compile`` kernel bundle
        cannot stand in: the module graph-breaks at every sort, unique and
        data-dependent size, and the replay is static-shape. The attention is
        the ONNX ``Attention`` operator (opset 23) in fp16, the head
        dimension padded to 32: the form TensorRT's fused kernel takes.
        ``max_points`` bounds the clusters of every pooling stage of a
        TensorRT engine, which sizes the stage's buffers for it; unbounded, a
        stage takes the extent of the input, which with the plugins builds
        on a 16 GiB card for 835k voxels (4.6 GiB at the peak of the build,
        1.8 GiB at run time). The bound remains a contract: an inference past
        it fails. This export traces the shapes of the export
        inputs. Pass constructor options as ``--name=value``: a bare value
        after the module name is read as an input shape. The reference
        reshuffles the serialization orders on every call, evaluation included;
        the exported model keeps them in the configured order.
    """

    # the operators with a TensorRT plugin come first: the layout TensorRT
    # cannot run, and the two that would materialize every neighbour's features
    hier = [
        PointLayout,
        SubMConv3dOp,
        GridPoolMax,
        PointROPEAttention,
        Block,
        GridUnpooling,
        Embedding,
    ]

    def __init__(
        self,
        variant: str = "small",
        dataset: str = "nuscenes",
        num_points: int = 16384,
        checkpoint: str = "",
        random_init: bool = False,
        max_points: str = "",
    ):
        """Loads the official checkpoint by default.

        Args:
            variant: ``small``, ``base`` or ``large`` architecture.
            dataset: ``nuscenes``, ``waymo``, ``scannet`` or ``structured3d``;
                selects the released checkpoint, the input features and classes.
            num_points: voxels of the synthetic cloud used as export inputs.
            checkpoint: explicit checkpoint path; overrides the download.
            random_init: skip the weights entirely (no download, random init).
            max_points: bound on the clusters of every pooling stage on a
                TensorRT engine, comma-separated, one per stage (0: no bound).
        """
        super().__init__()
        spec = _DATASETS[dataset]
        if (variant, dataset) not in _LITEPT_WEIGHTS:
            raise ValueError(
                f"no released LitePT checkpoint for variant={variant!r} on "
                f"dataset={dataset!r}; pick one of {sorted(_LITEPT_WEIGHTS)}"
            )
        self.model = LitePTSegmentor(
            spec.num_classes,
            72,
            build_litept(
                variant,
                spec.in_channels,
                shuffle_orders=False,
                max_points=[int(s) for s in max_points.split(",")]
                if max_points
                else None,
            ),
        )
        self.in_channels = spec.in_channels
        self.grid_size = spec.grid_size
        self.num_points = num_points
        self.eval()
        if not random_init:
            source = (
                Path(checkpoint)
                if checkpoint
                else fetch_litept_weights(variant, dataset)
            )
            self.model.load_state_dict(read_state_dict(source))

    def train(self, mode: bool = True) -> "ExportLitePT":
        """Keep batch norm on its running statistics.

        Older tracers switch modules to train mode while exporting.
        """
        return super().train(False)

    def forward(
        self, feat: torch.Tensor, grid_coord: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        """Args:
        feat: ``(N, in_channels)`` voxel features.
        grid_coord: ``(N, 3)`` int64 voxel indices.
        offset: ``(B,)`` int64 end index of every cloud in the packed input.
        """
        point = Point(feat=feat, grid_coord=grid_coord, offset=offset)
        return self.model(point)["seg_logits"]

    @property
    def default_inputs(self) -> dict[str, torch.Tensor]:
        """A synthetic single cloud, in the form the reference pipeline collects."""
        coord = _synthetic_voxels(self.num_points)
        feat = torch.rand(
            coord.shape[0], self.in_channels, generator=torch.Generator().manual_seed(1)
        )
        feat[:, :3] += coord.float() * self.grid_size
        return {
            "feat": feat,
            "grid_coord": coord,
            "offset": torch.tensor([coord.shape[0]]),
        }

    @property
    def input_names(self) -> list[str]:
        return ["feat", "grid_coord", "offset"]

    @property
    def output_names(self) -> list[str]:
        return ["seg_logits"]

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Points and clouds vary with the scene."""
        return {
            "feat": {0: "points"},
            "grid_coord": {0: "points"},
            "offset": {0: "clouds"},
            "seg_logits": {0: "points"},
        }
