"""LitePT: Lighter Yet Stronger Point Transformer (CVPR 2026).

Ported from https://github.com/prs-eth/LitePT (``litept/model.py``,
``litept/serialization/*``, ``libs/pointrope/pointrope_torch.py`` and the
``DefaultSegmentorV2`` head of ``models/default.py``) with the forward of the
reference kept as is: a packed point cloud goes in, per-point features come out.

The port keeps every parameter name of the reference implementation, so the
official checkpoints still load. Only execution-level details changed:

* ``spconv.SubMConv3d`` (a compiled CUDA extension) is replaced by a gather +
  matmul over a neighbour table, which exports to ONNX ``Gather``/``MatMul``.
* ``flash_attn.flash_attn_varlen_qkvpacked_func`` and the CUDA PointROPE kernel
  are replaced by explicit matmul/softmax attention and the reference's own
  pure-PyTorch PointROPE.
* ``torch_scatter.segment_csr`` is replaced by ``amax`` over a padded member
  table (short clusters repeat their last member, which a max reduction is
  invariant to).
* timm ``DropPath`` and the dropouts are inert at inference and are gone.
* The layout bookkeeping of the reference -- serialization codes, neighbour
  tables, pooling clusters, patch padding -- is written as plain tensor ops in
  :class:`PointLayout` (``LitePT.plan``) instead of ``unique(dim=...)``,
  ``searchsorted`` and Python loops over tensor contents, so the whole forward
  exports to ONNX with dynamic point and cloud counts. It sorts and takes
  unique keys, which ONNX expresses with a ``TopK`` over every point,
  ``Unique``, ``NonZero`` and ``Range`` of data-dependent sizes: onnxruntime
  runs them, TensorRT does not. It is a module of its own, so the hierarchical
  export makes it one sub-function next to the network that consumes it.
"""

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from functools import partial

import onnx
import torch
import torch.nn.functional as F
from torch import Tensor, nn

NormLayer = Callable[[int], nn.Module]
ORDERS = ("z", "z-trans", "hilbert", "hilbert-trans")
MAX_DEPTH = 16  # voxels per axis the serialization codes are defined for


def _tracing() -> bool:
    """Whether a tracer or an exporter is recording: no Python integers from
    tensor contents then."""
    return torch.jit.is_tracing() or torch.compiler.is_compiling()  # pyright: ignore[reportPrivateImportUsage]


ATTENTION_HEAD_SIZE = 32
"""The head dimension the exported attention is padded to: TensorRT gives its
dedicated attention kernel (the one that never materializes the ``patch x
patch`` scores, 166 MiB instead of 2.6 GiB for one stage-3 block on a
building) only to fp16 with a head size it knows; 18 in fp32 it refuses."""


@torch.library.custom_op("zoo::patch_attention", mutates_args=())
def patch_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    keep: Tensor,
    scale: float,
    head_size: int,
) -> Tensor:
    """``softmax(q k^T * scale) v`` over the keys ``keep`` marks: the reference's
    attention, in fp32 as it runs it. The export is the ONNX ``Attention``
    operator with the head dimension padded to ``ATTENTION_HEAD_SIZE`` in fp16,
    which is what TensorRT's dedicated kernel takes."""

    del head_size  # the export pads to it; the eager attention needs no padding
    scores = query @ key.transpose(-1, -2) * scale
    return torch.softmax(scores.masked_fill(~keep, -torch.inf), dim=-1) @ value


@patch_attention.register_fake
def _(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    keep: Tensor,
    scale: float,
    head_size: int,
) -> Tensor:
    del keep, scale, head_size
    return torch.empty_like(query)


def _constant(value, kind: str):
    """The Python value of a scalar the tracer passes as a graph node."""
    return torch.onnx.symbolic_helper._maybe_get_const(value, kind)  # pyright: ignore[reportPrivateImportUsage]


def _symbolic_patch_attention(g, query, key, value, keep, scale, head_size):
    """The ONNX ``Attention`` operator (opset 23): ``[batch, heads, slots,
    dim]`` inputs with one head each, a boolean key mask shared by the heads
    and the queries, the head dimension zero-padded (a dot product and the
    value mix ignore the padding) and everything in fp16."""

    def padded(t):
        pads = g.op(
            "Constant",
            value_t=torch.tensor(
                [0, 0, 0, 0, 0, 0, 0, ATTENTION_HEAD_SIZE - _constant(head_size, "i")]
            ),
        )
        zero = g.op("Constant", value_t=torch.tensor(0.0, dtype=torch.float16))
        return g.op(
            "Pad",
            g.op("Cast", t, to_i=onnx.TensorProto.FLOAT16),
            pads,
            zero,
            mode_s="constant",
        )

    out = g.op(
        "Attention",
        padded(query),
        padded(key),
        padded(value),
        keep,
        is_causal_i=0,
        q_num_heads_i=1,
        kv_num_heads_i=1,
        scale_f=_constant(scale, "f"),
        softcap_f=0.0,
    )
    return g.op("Cast", out, to_i=onnx.TensorProto.FLOAT)


try:
    torch.onnx.register_custom_op_symbolic(
        "zoo::patch_attention", _symbolic_patch_attention, 18
    )
except RuntimeError:  # registered already in this process
    pass


def offset2batch(offset: Tensor) -> Tensor:
    """Cloud index of every point of clouds packed with ``offset``."""
    count = offset - torch.cat([offset.new_zeros(1), offset[:-1]])
    start = torch.cumsum(count, 0) - count
    point = torch.arange(offset[-1], device=offset.device)  # pyright: ignore[reportArgumentType, reportCallIssue]
    return (start[None, :] <= point[:, None]).sum(1) - 1


def batch2offset(batch: Tensor) -> Tensor:
    """End index of every cloud in points packed by ``batch``."""
    return torch.cumsum(torch.bincount(batch), dim=0).long()


class Point(dict):
    """Point structure of the reference: a dict whose entries are attributes.

    ``offset`` (the end index of every cloud) and ``batch`` (the cloud index of
    every point) are derived from each other when only one is given.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key in [key for key, value in self.items() if value is None]:
            del self[key]
        if "batch" not in self and "offset" in self:
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self and "batch" in self:
            self["offset"] = batch2offset(self.batch)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _ravel(coord: Tensor, batch: Tensor, extent: Tensor) -> Tensor:
    """Scalar key of ``(batch, x, y, z)``, ordered like the reference ``unique``."""
    key = batch
    for axis in range(3):
        key = key * extent[axis] + coord[..., axis]
    return key


def _neighbors(coord: Tensor, batch: Tensor, kernel_size: int) -> Tensor:
    """``[k**3, N]`` table: the point at ``coord + offset``, or -1 if the voxel
    is empty.

    Offsets are enumerated x-major, like the axes of the spconv kernel. The
    points and all their queries are sorted by key, a point right before the
    queries it answers, and every query reads the first entry of its run.
    """
    radius = kernel_size // 2
    axis = torch.arange(-radius, radius + 1, device=coord.device)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    # shift by the radius so that neighbour keys never wrap into another axis
    extent = coord.amax(0) + 2 * radius + 1
    shifted = coord + radius
    key = _ravel(shifted, batch, extent)
    query = _ravel(shifted[None] + offsets.reshape(-1, 3)[:, None], batch[None], extent)
    # the tag orders a point before the queries of its key
    tagged = torch.cat([2 * key[None], 2 * query + 1], 0).flatten()
    order = torch.argsort(tagged)
    sorted_key = tagged[order] // 2
    start = torch.cat(
        [sorted_key.new_ones(1, dtype=torch.bool), sorted_key[1:] != sorted_key[:-1]]
    )
    position = torch.arange(tagged.shape[0], device=coord.device)
    # first entry of the run every sorted entry sits in
    run = position[start][torch.cumsum(start.long(), 0) - 1]
    answer = order[run][torch.argsort(order)]  # back to the concatenated order
    table = answer[coord.shape[0] :].reshape(query.shape)
    return torch.where(table < coord.shape[0], table, -1)


def _pool(
    coord: Tensor, batch: Tensor, stride: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Group points by ``coord // stride``, like the reference ``GridPooling``.

    Returns the pooled ``(grid_coord, batch)`` of the clusters, ``cluster``
    (point -> cluster, the ``pooling_inverse`` of the reference) and a
    ``[stride**3, clusters]`` member table.
    """
    pooled = torch.div(coord, stride, rounding_mode="trunc")
    key = _ravel(pooled, batch, pooled.amax(0) + 1)
    _, cluster, count = torch.unique(
        key, sorted=True, return_inverse=True, return_counts=True
    )
    # points grouped by cluster, the CSR layout the reference feeds to segment_csr
    indices = torch.argsort(cluster)
    end = torch.cumsum(count, 0)
    start = end - count
    # a cluster holds at most ``stride**3`` points; a short one repeats its last
    # member, which the max reduction is invariant to
    slot = start + torch.arange(stride**3, device=coord.device)[:, None]
    member = indices[torch.clamp(slot, max=(end - 1)[None])]
    head = indices[start]
    return pooled[head], batch[head], cluster, member


def _patches(batch: Tensor, patch_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """``pad``/``unpad``/``valid`` of the reference ``Point.get_padding_and_inverse``.

    ``pad`` maps every slot of the patch-aligned sequence to a point and ``unpad``
    maps every point to its slot. The reference feeds flash attention ragged
    lengths; here every cloud is padded to whole patches and ``valid`` tells
    which slots hold a point the reference attends to: all real ones and the
    tail of the previous patch that fills a trailing partial patch, but not the
    filler of a cloud shorter than one patch.
    """
    cloud = torch.arange(batch.amax() + 1, device=batch.device)  # pyright: ignore[reportArgumentType, reportCallIssue]
    count = (batch[None, :] == cloud[:, None]).sum(1)
    padded = (count + patch_size - 1) // patch_size * patch_size
    start, start_pad = torch.cumsum(count, 0) - count, torch.cumsum(padded, 0) - padded
    # per slot: its cloud's point count, padded size, first point and local index
    position = torch.arange(padded.sum(), device=batch.device)  # pyright: ignore[reportArgumentType, reportCallIssue]
    slot = (start_pad[None, :] <= position[:, None]).sum(1) - 1  # its cloud
    slot_count, slot_padded = count[slot], padded[slot]
    slot_start, local = start[slot], position - start_pad[slot]
    # slots past the end of a cloud repeat its first points
    pad = slot_start + torch.where(local < slot_count, local, local % slot_count)
    # the tail of a trailing partial patch repeats the tail of the previous patch
    tail = (slot_count > patch_size) & (
        local >= slot_padded - patch_size + slot_count % patch_size
    )
    pad = torch.where(tail, slot_start + local - patch_size, pad)
    unpad = (
        torch.arange(batch.shape[0], device=batch.device) + (start_pad - start)[batch]
    )
    valid = (local < slot_count) | (slot_count > patch_size)
    return pad, unpad, valid


def _z_order_code(coord: Tensor) -> Tensor:
    """Interleave the low ``MAX_DEPTH`` bits of (x, y, z), x most significant."""
    bit = torch.arange(MAX_DEPTH, device=coord.device)
    weight = 2 ** (
        3 * bit[None, :] + torch.tensor([[2], [1], [0]], device=coord.device)
    )
    return ((coord[:, :, None] // 2**bit).remainder(2) * weight).sum((1, 2))


def _hilbert_codes(coord: Tensor, depths: Sequence[int]) -> Tensor:
    """``[N, len(depths)]`` Hilbert distance of every point (Skilling, 2004).

    Column ``i`` is the distance in a cube of side ``2 ** depths[i]``: the same
    bit shuffling as the reference ``serialization/hilbert.py``, computed for
    all the depths at once and without in-place updates.
    """
    depth = torch.tensor(depths, device=coord.device)
    width = max(depths)
    bit = torch.arange(width, device=coord.device)
    inside = bit[None, :] < depth[:, None]  # the window bits of every depth
    # bits of every coordinate, most significant first: [N, depth, axis, bit]
    shift = (depth[:, None] - 1 - bit[None, :]).clamp(min=0)
    gray = (coord[:, None, :, None] // 2 ** shift[None, :, None, :]).remainder(2)
    gray = gray.bool() & inside[None, :, None, :]
    for i in range(width):
        later = inside & (bit > i)  # the bits an update reaches
        for dim in range(3):
            mask = gray[:, :, dim, i][:, :, None]
            first, current = gray[:, :, 0, :], gray[:, :, dim, :]
            first = first ^ (mask & later)
            flip = ~mask & later & (first ^ current)
            current, first = current ^ flip, first ^ flip
            # write the two rows back with boolean logic: a Where between
            # booleans has no onnxruntime implementation
            gray = torch.stack(
                [
                    first if axis == 0 else current if axis == dim else gray[:, :, axis]
                    for axis in range(3)
                ],
                dim=2,
            )
    # Gray code -> binary: every bit is the parity of the bits up to it
    place = torch.arange(3 * width, device=coord.device)
    size = 3 * depth[:, None]
    binary = (
        gray.permute(0, 1, 3, 2)
        .reshape(coord.shape[0], len(depths), 3 * width)
        .long()
        .cumsum(-1)
        % 2
    )
    weight = 2 ** (size - 1 - place[None, :]).clamp(min=0) * (place[None, :] < size)
    return (binary * weight).sum(-1)


def _serialize(coord: Tensor, batch: Tensor, orders: Sequence[str]) -> Tensor:
    """``[len(orders), N]`` code of every point under each serialization order.

    The reference measures the depth of the serialization cube from the largest
    coordinate, and the Hilbert curve depends on that depth. In a traced graph
    the depth is data-dependent, so the code of every candidate depth is
    computed and the one of the measured depth is kept.
    """
    if _tracing():
        depths = list(range(1, MAX_DEPTH + 1))
    else:
        depths = [int(coord.amax() + 1).bit_length()]
    depth = (
        coord.amax() + 1 >= 2 ** torch.arange(MAX_DEPTH, device=coord.device)
    ).sum()  # bit length of max + 1
    candidate = torch.tensor(depths, device=coord.device)
    swapped = coord[:, [1, 0, 2]]
    cloud = batch[:, None] * 2 ** (3 * candidate)  # the cloud index sits above the code
    code = []
    for order in orders:
        if order in ("z", "z-trans"):
            curve = _z_order_code(coord if order == "z" else swapped)[:, None].expand(
                -1, len(depths)
            )
        elif order in ("hilbert", "hilbert-trans"):
            curve = _hilbert_codes(coord if order == "hilbert" else swapped, depths)
        else:
            raise NotImplementedError(f"unknown serialization order {order}")
        code.append(torch.where(depth == candidate[None], curve + cloud, 0).sum(1))
    return torch.stack(code)


def _patch_layout(
    coord: Tensor,
    batch: Tensor,
    patch_size: int,
    orders: Sequence[str],
    shuffle_orders: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """``[rows, P]`` slot -> point, ``[rows, N]`` point -> slot and ``[P]`` mask.

    ``P`` is the patch-aligned (padded) length; row ``i`` follows the ``i``-th
    serialization order (``block.order_index``).
    """
    order = torch.argsort(_serialize(coord, batch, orders), dim=-1)
    inverse = torch.argsort(order, dim=-1)  # the inverse of a permutation
    pad, unpad, valid = _patches(batch, patch_size)
    order, inverse = order[:, pad], unpad[inverse]
    if shuffle_orders:
        permutation = torch.randperm(len(orders), device=order.device)
        order, inverse = order[permutation], inverse[permutation]
    return order, inverse, torch.where(valid, 0.0, -torch.inf)


class PointROPE(nn.Module):
    """Rotary embedding applied to the three equal slices of every head.

    Identical to the reference's pure-PyTorch ``pointrope_torch.py`` except that
    the cos/sin table is evaluated instead of indexed by position: a table sized
    by ``positions.max()`` would be frozen at trace time.
    """

    def __init__(self, freq: float = 100.0, f0: float = 1.0):
        super().__init__()
        self.freq = freq
        self.f0 = f0

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        """Args:
        tokens: ``[..., heads, dim]`` with ``dim`` a multiple of six: one even
            slice per axis.
        positions: ``[..., 3]`` integer coordinates, one per token.
        """
        assert tokens.shape[-1] % 6 == 0, "head dim must be a multiple of 6"
        dim = tokens.shape[-1] // 3
        inv_freq = self.f0 / (
            self.freq ** (torch.arange(0, dim, 2, device=tokens.device) / dim)
        )
        freqs = positions[..., None].float() * inv_freq
        freqs = torch.cat((freqs, freqs), dim=-1)
        cos, sin = freqs.cos(), freqs.sin()
        rotated = []
        for axis in range(3):
            part = tokens[..., axis * dim : (axis + 1) * dim]
            first, second = part.chunk(2, dim=-1)
            half = torch.cat((-second, first), dim=-1)
            rotated.append(
                part * cos[..., axis, None, :] + half * sin[..., axis, None, :]
            )
        return torch.cat(rotated, dim=-1)


class SubMConv3dOp(nn.Module):
    """Sub-manifold sparse 3D convolution as an operator: the kernel is an
    argument.

    ``neighbors`` is a ``[k**3, N]`` table: entry ``[j, i]`` is the point at
    ``grid_coord[i] + offset[j]`` (offsets x-major, like the kernel axes) or -1
    when that voxel is empty; -1 gathers a zero row.

    The operator is a module of its own so that the hierarchical export makes
    the kernel an input of its function: the TensorRT ``SubMConv3d`` plugin
    (a gather-GEMM, which never materializes the im2col) is created from the
    call as it is.
    """

    def forward(
        self,
        feat: Tensor,
        neighbors: Tensor,
        weight: Tensor,
        bias: Tensor | None = None,
    ) -> Tensor:
        """Args:
        feat: ``(N, in_channels)`` point features.
        neighbors: ``(k**3, N)`` int neighbour table of :func:`_neighbors`.
        weight: ``(out_channels, k, k, k, in_channels)`` kernel, x-major.
        bias: ``(out_channels,)`` or none.
        """
        # im2col: one row per point holding all of its neighbours
        col = F.pad(feat, (0, 0, 0, 1))[neighbors.t()].flatten(1)
        return F.linear(col, weight.flatten(1), bias)


class SubMConv3d(nn.Module):
    """Sub-manifold sparse 3D convolution, the ``spconv.SubMConv3d`` equivalent:
    the layer holds the kernel, :class:`SubMConv3dOp` applies it.

    ``neighbors`` is a ``[k**3, N]`` table: entry ``[j, i]`` is the point at
    ``grid_coord[i] + offset[j]`` (offsets x-major, like the kernel axes) or -1
    when that voxel is empty; -1 gathers a zero row.
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, bias: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # spconv layout: [out, kx, ky, kz, in]
        self.weight = nn.Parameter(
            torch.empty(
                out_channels, kernel_size, kernel_size, kernel_size, in_channels
            )
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(in_channels * kernel_size**3)
            nn.init.uniform_(self.bias, -bound, bound)
        self.op = SubMConv3dOp()

    def forward(self, feat: Tensor, neighbors: Tensor) -> Tensor:
        """Args:
        feat: ``(N, in_channels)`` point features.
        neighbors: ``(k**3, N)`` int neighbour table of :func:`_neighbors`.
        """
        return self.op(feat, neighbors, self.weight, self.bias)


class Embedding(nn.Module):
    """Stem: sparse 5x5x5 convolution, batch norm and GELU."""

    def __init__(
        self,
        in_channels: int,
        embed_channels: int,
        norm_layer: NormLayer,
        act_layer: Callable[[], nn.Module],
    ):
        super().__init__()
        self.stem = nn.Sequential(
            OrderedDict(
                conv=SubMConv3d(in_channels, embed_channels, 5, bias=False),
                norm=norm_layer(embed_channels),
                act=act_layer(),
            )
        )

    def forward(self, feat: Tensor, neighbors: Tensor) -> Tensor:
        conv, norm, act = self.stem
        return act(norm(conv(feat, neighbors)))


class GridPoolMax(nn.Module):
    """The projection and the max of :class:`GridPooling` as an operator: a
    module of its own so that the hierarchical export makes them arguments, and
    the TensorRT ``GridPoolMax`` plugin (a gather-GEMM with the max, which never
    materializes the members' projected features) takes the call as it is.
    """

    def forward(
        self, feat: Tensor, members: Tensor, weight: Tensor, bias: Tensor
    ) -> Tensor:
        """Args:
        feat: ``(N, in_channels)`` point features.
        members: ``[stride**3, clusters]`` table of :func:`_pool`.
        weight: ``(out_channels, in_channels)`` projection.
        bias: ``(out_channels,)`` projection bias.

        Returns ``(clusters, out_channels)``.
        """
        return F.linear(feat[members.t()], weight, bias).amax(dim=1)


class GridPooling(nn.Module):
    """Stride pooling: project, max over every ``stride`` voxel, then norm + act."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
        norm_layer: NormLayer | None = None,
        act_layer: Callable[[], nn.Module] | None = None,
    ):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)
        self.norm = (
            nn.Sequential(norm_layer(out_channels)) if norm_layer else nn.Identity()
        )
        self.act = act_layer() if act_layer else nn.Identity()
        self.op = GridPoolMax()

    def forward(self, feat: Tensor, members: Tensor) -> Tensor:
        """Args:
        feat: ``(N, in_channels)`` point features.
        members: ``[stride**3, clusters]`` table of :func:`_pool`.
        """
        proj = self.op(feat, members, self.proj.weight, self.proj.bias)
        return self.act(self.norm(proj))


class GridUnpooling(nn.Module):
    """Upsample by index and add the skip features of the finer level."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm_layer: NormLayer | None = None,
        act_layer: Callable[[], nn.Module] | None = None,
    ):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_channels, out_channels))
        self.proj_skip = nn.Sequential(nn.Linear(skip_channels, out_channels))
        for branch in (self.proj, self.proj_skip):
            if norm_layer:
                branch.append(norm_layer(out_channels))
            if act_layer:
                branch.append(act_layer())

    def forward(self, skip: Tensor, feat: Tensor, cluster: Tensor) -> Tensor:
        """Args:
        skip: ``(M, skip_channels)`` features of the finer level.
        feat: ``(clusters, in_channels)`` features of the coarser level.
        cluster: ``(M,)`` finer point -> coarser cluster.
        """
        return self.proj_skip(skip) + self.proj(feat[cluster])


class MLP(nn.Module):
    """Very simple multi-layer perceptron (FFN)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int | None = None,
        out_channels: int | None = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class PointROPEAttention(nn.Module):
    """Attention over patches of the serialized point sequence, with PointROPE.

    The reference delegates to ``flash_attn_varlen_qkvpacked_func``; this is the
    same softmax(Q K^T * scale) V over every patch of the patch-aligned input.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        rope_freq: float,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        order_index: int = 0,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.patch_size = patch_size
        self.order_index = order_index

        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.rope = PointROPE(freq=rope_freq)

    def forward(
        self, feat: Tensor, coord: Tensor, order: Tensor, inverse: Tensor, mask: Tensor
    ) -> Tensor:
        """Args:
        feat: ``(N, channels)`` point features.
        coord: ``(N, 3)`` integer voxel coordinates.
        order: ``(P,)`` patch-aligned slot -> point.
        inverse: ``(N,)`` point -> patch-aligned slot.
        mask: ``(P,)`` additive attention bias, ``-inf`` for slots to ignore.
        """
        heads = self.num_heads
        head_dim = self.channels // heads
        q, k, v = (
            t.reshape(-1, heads, head_dim)
            for t in self.qkv(feat[order]).chunk(3, dim=-1)
        )
        pos = coord[order]
        # rotate in float32 whatever the activation dtype, as the reference does
        q = self.rope(q.float(), pos).to(q.dtype)
        k = self.rope(k.float(), pos).to(k.dtype)
        # [slots, heads, dim] -> [patches, heads, patch_size, dim]
        q, k, v = (
            t.reshape(-1, self.patch_size, heads, head_dim).transpose(1, 2)
            for t in (q, k, v)
        )
        # the keys to attend to, shared by the heads and the queries; the
        # operator pads the head dimension, the padding is dropped here
        keep = mask.reshape(-1, 1, 1, self.patch_size) > -1
        if torch.compiler.is_exporting():  # the dynamo exporter: the plain ops
            scores = q @ k.transpose(-1, -2) * self.scale
            attn = torch.softmax(scores.masked_fill(~keep, -torch.inf), dim=-1) @ v
        else:
            attn = torch.ops.zoo.patch_attention(q, k, v, keep, self.scale, head_dim)[
                ..., :head_dim
            ]
        attn = attn.transpose(1, 2).reshape(-1, self.channels)
        return self.proj(attn[inverse])


class Block(nn.Module):
    """Residual block: sparse-conv position encoding, patch attention and MLP."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int = 48,
        mlp_ratio: float = 4,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        norm_layer: NormLayer = nn.LayerNorm,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        pre_norm: bool = True,
        order_index: int = 0,
        enable_conv: bool = True,
        enable_attn: bool = True,
        rope_freq: float = 100.0,
    ):
        super().__init__()
        self.enable_conv = enable_conv
        self.enable_attn = enable_attn
        self.pre_norm = pre_norm
        self.order_index = order_index

        if self.enable_conv:
            self.conv = nn.Sequential(
                SubMConv3d(channels, channels, 3, bias=True),
                nn.Linear(channels, channels),
                norm_layer(channels),
            )
        else:
            self.norm0 = nn.Sequential(norm_layer(channels))

        if self.enable_attn:
            self.norm1 = nn.Sequential(norm_layer(channels))
            self.attn = PointROPEAttention(
                channels=channels,
                patch_size=patch_size,
                rope_freq=rope_freq,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                order_index=order_index,
            )
            self.norm2 = nn.Sequential(norm_layer(channels))
            self.mlp = nn.Sequential(
                MLP(channels, int(channels * mlp_ratio), channels, act_layer)
            )

    def forward(
        self,
        feat: Tensor,
        coord: Tensor,
        neighbors: Tensor | None = None,
        order: Tensor | None = None,
        inverse: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """``feat``/``coord`` are ``(N, channels)`` and ``(N, 3)``; the rest are
        the ``stage<s>_*`` layout tensors, only those the block was built with.
        """
        if self.enable_conv:
            assert neighbors is not None
            feat = feat + self.conv[2](self.conv[1](self.conv[0](feat, neighbors)))
        else:
            feat = self.norm0(feat)

        if self.enable_attn:
            assert order is not None and inverse is not None and mask is not None
            index = self.order_index
            residual = feat
            feat = self.norm1(feat) if self.pre_norm else feat
            feat = self.attn(feat, coord, order[index], inverse[index], mask)
            feat = residual + feat
            if not self.pre_norm:
                feat = self.norm1(feat)
            residual = feat
            feat = self.norm2(feat) if self.pre_norm else feat
            feat = residual + self.mlp(feat)
            if not self.pre_norm:
                feat = self.norm2(feat)
        return feat


class PointLayout(nn.Module):
    """The layout of a point cloud: every index tensor LitePT runs on.

    This is the bookkeeping of the reference forward -- serialization codes,
    neighbour tables, pooling clusters, patch padding -- as plain tensor ops,
    so it traces with dynamic point and cloud counts. It has no weight.

    ``forward(grid_coord, offset)`` returns:

    * ``stem_neighbors``: ``[125, N]`` neighbour table of the 5x5x5 stem.
    * ``pool<s>``: ``[stride**3, N_s]`` members of every stride-``s`` cluster of
      stage ``s``, ``cluster<s>``: ``[N_{s-1}]`` finer point -> cluster, and
      ``stage<s>_coord``: ``[N_s, 3]`` voxel coordinate of the clusters.
    * ``stage<s>_neighbors``: ``[27, N_s]`` table of the 3x3x3 position encoding
      of stage ``s``.
    * ``stage<s>_order``: ``[rows, P_s]`` patch-aligned slot -> point,
      ``stage<s>_inverse``: ``[rows, N_s]`` point -> slot, one row per
      serialization order the blocks of stage ``s`` use, and ``stage<s>_mask``:
      ``[P_s]`` attention bias of the slots.

    Args: the stage configuration of :class:`LitePT`. ``order_rows`` is how
        many serialization orders the blocks of every stage use.
        ``max_points`` bounds the clusters of every pooling stage.

    The function is replaced by the TensorRT ``PointLayout`` plugin
    (``xpu-low-level/src/nvidia/plugins/litept``) on an engine build; it needs
    no data but the two inputs. :meth:`onnx_attributes` is the stage
    configuration that plugin is created with.
    """

    def __init__(
        self,
        num_stages: int,
        stride: Sequence[int],
        enc_conv: Sequence[bool],
        enc_attn: Sequence[bool],
        dec_conv: Sequence[bool],
        dec_attn: Sequence[bool],
        enc_patch_size: Sequence[int],
        order: Sequence[str],
        order_rows: Sequence[int],
        shuffle_orders: bool,
        max_points: Sequence[int] | None = None,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.stride = stride
        self.enc_conv = enc_conv
        self.enc_attn = enc_attn
        self.dec_conv = dec_conv
        self.dec_attn = dec_attn
        self.enc_patch_size = enc_patch_size
        self.order = order
        self.order_rows = order_rows
        self.shuffle_orders = shuffle_orders
        self.max_points = list(max_points) if max_points else [0] * (num_stages - 1)
        assert len(self.max_points) == num_stages - 1

    @property
    def names(self) -> list[str]:
        """Layout tensors in the order ``forward`` produces them."""
        names = ["stem_neighbors"]
        for s in range(self.num_stages):
            if s > 0:
                names += [f"pool{s}", f"cluster{s}", f"stage{s}_coord"]
            if self.enc_conv[s] or self.dec_conv[s]:
                names.append(f"stage{s}_neighbors")
            if self.enc_attn[s] or self.dec_attn[s]:
                names += [f"stage{s}_order", f"stage{s}_inverse", f"stage{s}_mask"]
        return names

    def onnx_attributes(self) -> dict[str, int | list[int]]:
        """The stage configuration, as attributes of the node calling this
        function in a hierarchical export: what the TensorRT ``PointLayout``
        plugin is created with (integers only, ONNX node attributes).
        ``orders`` are ``z``, ``z-trans``, ``hilbert``, ``hilbert-trans`` as 0
        to 3; ``conv``/``attn`` tell which stages have a neighbour table and
        patch layout, ``order_rows`` how many serialization orders each uses,
        ``max_points`` the clusters a pooling stage holds at most on an
        engine (0: no bound).
        """
        stride = (
            [self.stride] * (self.num_stages - 1)
            if isinstance(self.stride, int)
            else list(self.stride)
        )
        codes = {"z": 0, "z-trans": 1, "hilbert": 2, "hilbert-trans": 3}
        return {
            "num_stages": self.num_stages,
            "strides": stride,
            "conv": [
                int(self.enc_conv[s] or self.dec_conv[s])
                for s in range(self.num_stages)
            ],
            "attn": [
                int(self.enc_attn[s] or self.dec_attn[s])
                for s in range(self.num_stages)
            ],
            "patch_sizes": [int(p) for p in self.enc_patch_size],
            "order_rows": [int(r) for r in self.order_rows],
            "orders": [codes[o] for o in self.order],
            "max_points": [int(s) for s in self.max_points],
        }

    @torch.no_grad()
    def forward(
        self, grid_coord: Tensor, offset: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Args:
        grid_coord: ``(N, 3)`` integer voxel coordinates, one row per voxel,
            non-negative and at most ``2 ** MAX_DEPTH - 2`` on every axis.
        offset: ``(B,)`` end index of every cloud (a single cloud if None).
        """
        coord = grid_coord.long()
        batch = (
            torch.zeros_like(coord[:, 0]) if offset is None else offset2batch(offset)
        )
        layout: dict[str, Tensor] = {"stem_neighbors": _neighbors(coord, batch, 5)}
        for s in range(self.num_stages):
            if s > 0:
                coord, batch, cluster, pool = _pool(coord, batch, self.stride[s - 1])
                layout[f"pool{s}"], layout[f"cluster{s}"] = pool, cluster
                # the members of a cluster share this coordinate: the pooled
                # coordinate is the first member's, divided by the stride
                layout[f"stage{s}_coord"] = coord
            if self.enc_conv[s] or self.dec_conv[s]:
                layout[f"stage{s}_neighbors"] = _neighbors(coord, batch, 3)
            if self.enc_attn[s] or self.dec_attn[s]:
                (
                    layout[f"stage{s}_order"],
                    layout[f"stage{s}_inverse"],
                    layout[f"stage{s}_mask"],
                ) = _patch_layout(
                    coord,
                    batch,
                    self.enc_patch_size[s],
                    self.order[: self.order_rows[s]],
                    self.shuffle_orders,
                )
        return layout


class LitePT(nn.Module):
    """LitePT point cloud backbone: U-shaped encoder of sparse conv and attention.

    ``forward`` takes the point cloud and returns it with its features replaced,
    like the reference; ``plan``, a :class:`PointLayout`, computes the layout
    it needs on the way. See there for what the layout holds.

    Args: the hyper-parameters of the reference implementation.
        ``attn_drop``, ``proj_drop`` and ``drop_path`` are accepted for config
        compatibility; they only matter in training. ``max_points`` bounds the
        clusters of every pooling stage on a TensorRT engine.
    """

    def __init__(
        self,
        in_channels=4,
        max_points: Sequence[int] | None = None,
        order=ORDERS,
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enc_mode=False,
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else list(order)
        self.stride = stride
        self.enc_conv = enc_conv
        self.enc_attn = enc_attn
        self.enc_patch_size = enc_patch_size
        self.enc_mode = enc_mode
        self.shuffle_orders = shuffle_orders

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.enc_mode or self.num_stages == len(dec_depths) + 1
        assert self.enc_mode or self.num_stages == len(dec_channels) + 1
        assert self.enc_mode or self.num_stages == len(dec_num_head) + 1
        assert self.enc_mode or self.num_stages == len(dec_patch_size) + 1

        # norm layers
        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm

        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        self.enc = nn.Sequential()
        for s in range(self.num_stages):
            stage = OrderedDict[str, nn.Module]()
            if s > 0:
                stage["down"] = GridPooling(
                    enc_channels[s - 1],
                    enc_channels[s],
                    stride=stride[s - 1],
                    norm_layer=bn_layer,
                    act_layer=act_layer,
                )
            for i in range(enc_depths[s]):
                stage[f"block{i}"] = Block(
                    channels=enc_channels[s],
                    num_heads=enc_num_head[s],
                    patch_size=enc_patch_size[s],
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=ln_layer,
                    act_layer=act_layer,
                    pre_norm=pre_norm,
                    order_index=i % len(self.order),
                    enable_conv=enc_conv[s],
                    enable_attn=enc_attn[s],
                    rope_freq=enc_rope_freq[s],
                )
            self.enc.add_module(f"enc{s}", nn.Sequential(stage))

        # decoder
        self.out_channels = enc_channels[-1] if enc_mode else dec_channels[0]
        self.dec = nn.Sequential()
        # a decoder stage is indexed like the encoder stage it upsamples to; a
        # trailing entry keeps ``dec_*[s]`` valid for every encoder stage
        self._dec_depths = (
            (0,) * self.num_stages if enc_mode else tuple(dec_depths) + (0,)
        )
        self.dec_conv = (
            (False,) * self.num_stages if enc_mode else tuple(dec_conv) + (False,)
        )
        self.dec_attn = (
            (False,) * self.num_stages if enc_mode else tuple(dec_attn) + (False,)
        )
        if not enc_mode:
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                stage = OrderedDict[str, nn.Module]()
                stage["up"] = GridUnpooling(
                    dec_channels[s + 1],
                    enc_channels[s],
                    dec_channels[s],
                    norm_layer=bn_layer,
                    act_layer=act_layer,
                )
                for i in range(dec_depths[s]):
                    assert not dec_attn[s] or dec_patch_size[s] == enc_patch_size[s]
                    stage[f"block{i}"] = Block(
                        channels=dec_channels[s],
                        num_heads=dec_num_head[s],
                        patch_size=dec_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        enable_conv=dec_conv[s],
                        enable_attn=dec_attn[s],
                        rope_freq=dec_rope_freq[s],
                    )
                self.dec.add_module(f"dec{s}", nn.Sequential(stage))

        rows = []
        for s in range(self.num_stages):
            used = [
                min(depths[s], len(self.order))
                for depths, enabled in (
                    (enc_depths, enc_attn),
                    (self._dec_depths, self.dec_attn),
                )
                if enabled[s]
            ]
            rows.append(max(used, default=0))
        self.plan = PointLayout(
            num_stages=self.num_stages,
            stride=stride,
            enc_conv=enc_conv,
            enc_attn=enc_attn,
            dec_conv=self.dec_conv,
            dec_attn=self.dec_attn,
            enc_patch_size=enc_patch_size,
            order=self.order,
            order_rows=rows,
            shuffle_orders=shuffle_orders,
            max_points=max_points,
        )

    @property
    def layout_names(self) -> list[str]:
        """Layout tensors in the order ``plan`` produces them."""
        return self.plan.names

    def forward(self, data_dict: Mapping[str, Tensor]) -> Point:
        """Args:
            data_dict: the packed point cloud, as the reference data pipeline
                collects it: ``feat`` ``(N, in_channels)``; ``grid_coord``
                ``(N, 3)``, or ``coord`` + ``grid_size`` to derive it; and
                ``offset`` ``(B,)`` or ``batch`` ``(N)`` (a single cloud if
                neither is given).

        Returns:
            the point with ``feat`` replaced by ``(N, out_channels)`` features,
            of the coarsest level when ``enc_mode``.
        """
        point = data_dict if isinstance(data_dict, Point) else Point(data_dict)
        if "grid_coord" not in point:
            assert {"grid_size", "coord"}.issubset(point)
            point = Point(point)
            point["grid_coord"] = torch.div(
                point.coord - point.coord.min(0)[0],
                point.grid_size,
                rounding_mode="trunc",
            ).int()
        coord = point["grid_coord"]
        if not _tracing():
            # the reference asserts the same bound (it takes the depth of the
            # serialization cube from ``bit_length(max + 1)``); a traced graph
            # cannot check it
            assert 0 <= int(coord.amin()) and int(coord.amax()) < 2**MAX_DEPTH - 1, (
                "grid_coord must be non-negative and at most 2 ** 16 - 2 on every axis"
            )
        offset = point.get("offset")
        layout = self.plan(coord, offset)
        feat, coord = self._network(point["feat"], coord, layout)
        if self.enc_mode:
            # the cloud index of the coarsest level, for the returned point
            if offset is None:  # a single cloud
                batch = torch.zeros(
                    coord.shape[0], dtype=torch.long, device=coord.device
                )
            else:
                batch = offset2batch(offset)
                for s in range(1, self.num_stages):
                    batch = batch[layout[f"pool{s}"][0]]
            return Point(feat=feat, grid_coord=coord, batch=batch)
        point = Point(point)
        point["feat"] = feat
        return point

    def _network(
        self, feat: Tensor, coord: Tensor, layout: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        """The weights: ``(feat, grid_coord)`` of the finest level in, of the
        coarsest out."""
        feat = self.embedding(feat, layout["stem_neighbors"])
        skips: list[tuple[Tensor, Tensor, Tensor]] = []
        for s, stage in enumerate(self.enc.children()):
            down = getattr(stage, "down", None)
            if down is not None:
                skips.append((feat, coord, layout[f"cluster{s}"]))
                feat = down(feat, layout[f"pool{s}"])
                coord = layout[f"stage{s}_coord"]
            feat = self._blocks(stage, feat, coord, layout, s)

        # dec<s> upsamples onto the skip of encoder stage s
        if not self.enc_mode:
            for stage, s in zip(
                self.dec.children(), reversed(range(self.num_stages - 1)), strict=True
            ):
                skip, coord, cluster = skips.pop()
                feat = getattr(stage, "up")(skip, feat, cluster)
                feat = self._blocks(stage, feat, coord, layout, s)
        return feat, coord

    def _blocks(
        self,
        stage: nn.Module,
        feat: Tensor,
        coord: Tensor,
        layout: Mapping[str, Tensor],
        s: int,
    ) -> Tensor:
        for block in stage.children():
            if isinstance(block, Block):
                feat = block(
                    feat,
                    coord,
                    layout.get(f"stage{s}_neighbors"),
                    layout.get(f"stage{s}_order"),
                    layout.get(f"stage{s}_inverse"),
                    layout.get(f"stage{s}_mask"),
                )
        return feat


class LitePTSegmentor(nn.Module):
    """LitePT with the linear semantic segmentation head (``DefaultSegmentorV2``)."""

    def __init__(self, num_classes: int, backbone_out_channels: int, backbone: LitePT):
        super().__init__()
        self.backbone = backbone
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )

    def forward(
        self, input_dict: Mapping[str, Tensor], return_point: bool = False
    ) -> dict[str, Tensor | Point]:
        """Returns ``seg_logits`` ``(N, num_classes)``, and the ``point`` if asked."""
        point = self.backbone(input_dict)
        out: dict[str, Tensor | Point] = {"seg_logits": self.seg_head(point["feat"])}
        if return_point:
            out["point"] = point
        return out


VARIANTS = {
    "small": dict(
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
    ),
    "base": dict(
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(54, 108, 216, 432, 576),
        enc_num_head=(3, 6, 12, 24, 32),
        dec_channels=(72, 108, 216, 432),
        dec_num_head=(4, 6, 12, 24),
    ),
    "large": dict(
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(72, 144, 288, 576, 864),
        enc_num_head=(4, 8, 16, 32, 48),
        dec_channels=(72, 144, 288, 576),
        dec_num_head=(4, 8, 16, 32),
    ),
}


def build_litept(variant: str = "small", in_channels: int = 4, **config) -> LitePT:
    """Build LitePT with the hyper-parameters of the reference configs."""
    return LitePT(in_channels=in_channels, **VARIANTS[variant], **config)


def grid_sample(
    coord: Tensor, grid_size: float, features: Sequence[Tensor] = ()
) -> tuple[Tensor, Tensor, Tensor]:
    """Voxelise a point cloud the way the reference ``GridSample`` does.

    One point per voxel is kept -- the first one, where the reference picks a
    random one -- with ``feat`` the concatenation of its coordinates and
    ``features``, and ``grid_coord`` its voxel shifted to start at zero.

    Args:
        coord: ``(N, 3)`` point coordinates.
        grid_size: voxel edge length, in the unit of ``coord``.
        features: additional ``(N, ...)`` per-point features such as intensity.

    Returns:
        ``(feat, grid_coord, index)``: the kept points are ``index`` into ``coord``.
    """
    voxel = torch.div(coord.double(), grid_size, rounding_mode="floor")
    voxel = (voxel - voxel.amin(0)).long()
    key = _ravel(voxel, torch.zeros_like(voxel[:, 0]), voxel.amax(0) + 1)
    key, order = torch.sort(key, stable=True)
    index = order[torch.cat([key.new_ones(1, dtype=torch.bool), key[1:] != key[:-1]])]
    feat = torch.cat([coord, *features], dim=1)[index].float()
    return feat, voxel[index], index
