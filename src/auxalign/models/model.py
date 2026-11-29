"""`AuxAlignModel` — one shared trunk, one main head, zero or more aux heads.

The interface (`forward_main`, `forward_aux`, `embed`, `trunk_params`, `named_trunk_params`,
`head_params`) is deliberately the same contract focalign's models expose, so the gradient probes
port unchanged. Two things it adds:

* **`forward_aux` may be called for a task with no head at all.** Tier-D objectives (prediction
  variance, augmentation consistency, feature-statistic matching) have no aux head — they read the
  main head's output or the trunk embedding directly. `needs_head=False` is a first-class case, not
  a special case, because half the interesting search space lives there.
* **The trunk is the alignment basis.** Every cosine in this repo is taken w.r.t. `trunk_params` and
  nothing else. Heads are excluded because a head only ever sees its own task's gradient, so
  including them would inflate the cosine with a term that cannot transfer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .graph import GraphBatch
from .trunks import DEFAULT_CAPACITY, GRAPH_ENCODERS, build_branch, build_trunk


class AuxAlignModel(nn.Module):
    """Shared trunk + main regression head + a head per aux task that needs one."""

    def __init__(
        self,
        trunk: nn.Module,
        encoder: str,
        aux_heads: dict[str, nn.Module] | None = None,
        main_head: nn.Module | None = None,
    ):
        super().__init__()
        self.trunk = trunk
        self.encoder = encoder
        self.hidden = int(trunk.hidden)
        # `main_head` is accepted rather than always built here so the caller can construct it
        # BEFORE any auxiliary head. Built here, it drew from the RNG after every aux head had
        # drawn, so its initialization moved with the length of the auxiliary task list -- and since
        # the trunk is trained by backprop through it, two configs listing different aux tasks
        # trained different trunks at the same seed. See `build_model` and test_init_independence.
        self.main_head = nn.Linear(self.hidden, 1) if main_head is None else main_head
        self.aux_heads = nn.ModuleDict(aux_heads or {})

    # ------------------------------------------------------------- forward --
    def embed(self, inp) -> torch.Tensor:
        """Pooled trunk representation, shape (B, hidden)."""
        return self.trunk(inp)

    def forward_main(self, inp) -> torch.Tensor:
        """Main-task prediction in standardized units, shape (B,)."""
        return self.main_head(self.embed(inp)).squeeze(-1)

    def forward_main_from_embed(self, z: torch.Tensor) -> torch.Tensor:
        """Main head applied to an already-computed embedding — saves a trunk pass when both the
        main prediction and an aux prediction are needed from the same input."""
        return self.main_head(z).squeeze(-1)

    def forward_aux(self, inp, name: str) -> torch.Tensor:
        """Aux-head output for `name`. Raises if that task declared no head."""
        if name not in self.aux_heads:
            raise KeyError(
                f"aux task {name!r} has no head on this model. Tier-D objectives are headless — "
                "call the task's loss() with the model instead of forward_aux()."
            )
        return self.aux_heads[name](self.embed(inp))

    def forward_aux_from_embed(self, z: torch.Tensor, name: str) -> torch.Tensor:
        return self.aux_heads[name](z)

    def atom_embeddings(self, batch: GraphBatch) -> torch.Tensor:
        """Per-atom trunk states — atom-level aux tasks only, so graph encoders only."""
        if self.encoder not in GRAPH_ENCODERS:
            raise TypeError(f"encoder {self.encoder!r} has no atom-level states")
        return self.trunk.atom_embeddings(batch)

    # ----------------------------------------------------------- parameters --
    @property
    def trunk_params(self) -> list[nn.Parameter]:
        """The alignment basis: every cosine in this repo is taken w.r.t. exactly these."""
        return list(self.trunk.parameters())

    @property
    def named_trunk_params(self) -> list[tuple[str, nn.Parameter]]:
        return list(self.trunk.named_parameters())

    @property
    def n_trunk_params(self) -> int:
        """Total trunk parameter count.

        Recorded on every alignment record: two gradients in a million dimensions are near-orthogonal
        by construction, so a cosine is not comparable across widths without it (focalign §5b).
        """
        return sum(p.numel() for p in self.trunk_params)

    def head_params(self, name: str | None = None) -> list[nn.Parameter]:
        """Parameters of the main head (``name=None``) or of one aux head.

        Returns ``[]`` for a headless Tier-D task — that is the correct answer, not an error, and an
        optimizer must never be handed an empty parameter group built from it.
        """
        if name is None:
            return list(self.main_head.parameters())
        if name not in self.aux_heads:
            return []
        return list(self.aux_heads[name].parameters())


def build_model(
    encoder: str,
    aux_tasks=(),
    *,
    in_dim: int | None = None,
    hidden: int | None = None,
    depth: int | None = None,
    dropout: float | None = None,
    branch_depth: int = 0,
    seed: int | None = None,
    pool: str | None = None,
) -> AuxAlignModel:
    """Build a model for one encoder and a collection of `AuxTask`s.

    Heads come from the tasks themselves (``task.create_head(hidden)``), so the task stays the single
    source of truth for its head shape, its loss and its targets — MolTTT's dual-instantiation
    footgun (dataset, loss and adapter drifting to different hyperparameters) is closed by
    construction.

    ``depth`` is the number of SHARED trunk blocks and ``branch_depth`` the number of task-private
    blocks in front of each readout — Sun et al.'s ``kappa`` and ``K - kappa``. Total depth is their
    sum, so ``(depth=4, branch_depth=0)`` and ``(depth=1, branch_depth=3)`` are the same layers
    partitioned differently. There is deliberately no separate ``n_shared`` argument: ``depth``
    already means exactly "how much is shared", and a second name for one quantity is a footgun.

    ``branch_depth=0`` is the pre-branch architecture **bitwise** — same modules, same RNG draws,
    so every checksum and every golden value from before this argument existed still reproduces.
    """
    if seed is not None:
        torch.manual_seed(seed)
    trunk = build_trunk(
        encoder, in_dim=in_dim, hidden=hidden, depth=depth, dropout=dropout, pool=pool
    )
    # The main head is built HERE, immediately after the trunk and before any auxiliary head, so
    # that the pair the main task is actually trained with -- trunk plus main head -- depends only
    # on (encoder, capacity, seed). Building it after the aux heads made its initialization a
    # function of how many auxiliary tasks the config happened to list, which propagated through
    # training into the trunk itself. The ordering is structural rather than a re-seed so that
    # adding another module here cannot quietly reintroduce it.
    branch_dropout = DEFAULT_CAPACITY[encoder]["dropout"] if dropout is None else float(dropout)
    main_head = build_branch(int(trunk.hidden), 1, branch_depth, branch_dropout)
    heads: dict[str, nn.Module] = {}
    for task in aux_tasks:
        head = task.create_head(
            int(trunk.hidden), branch_depth=branch_depth, dropout=branch_dropout
        )
        if head is not None:
            heads[task.name] = head
    return AuxAlignModel(trunk, encoder, heads, main_head=main_head)
