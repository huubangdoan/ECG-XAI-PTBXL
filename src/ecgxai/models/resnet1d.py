"""One-dimensional residual network for multi-label ECG classification."""

from collections.abc import Sequence

from torch import Tensor, nn


class BasicBlock(nn.Module):
    """Two temporal convolutions with a projected shortcut when downsampling."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        """Build the residual branch and its stride-matched shortcut."""
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = nn.Identity() if stride == 1 and in_channels == out_channels else nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """Add the two branches before applying the output activation."""
        return self.relu(self.branch(x) + self.shortcut(x))


class ResNet1D(nn.Module):
    """Encode each ECG with four residual stages and produce independent class logits."""

    def __init__(
        self, in_channels: int, num_classes: int, base_filters: int, kernel_size: int,
        stride: int, dropout: float, blocks_per_stage: Sequence[int],
    ) -> None:
        """Downsample time and double the channel width at each new stage."""
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size, stride, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(base_filters), nn.ReLU(), nn.MaxPool1d(3, 2, 1),
        )
        stages = []
        channels = base_filters
        for index, count in enumerate(blocks_per_stage):
            width = base_filters * 2**index
            blocks = [BasicBlock(channels, width, 2 if index else 1)]
            blocks.extend(BasicBlock(width, width, 1) for _ in range(1, count))
            stages.append(nn.Sequential(*blocks))
            channels = width
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(1), nn.Dropout(dropout), nn.Linear(channels, num_classes))

    def forward(self, x: Tensor) -> Tensor:
        """Map a batch of lead-by-time signals to logits."""
        return self.head(self.stages(self.stem(x)))
