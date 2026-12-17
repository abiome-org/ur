"""ur: branching research DAG, cgroup-escaped fair-share compute pool, anti-spiral telemetry, and universal transcript linking."""

from __future__ import annotations

from .api import (
    ApplyResult,
    Checkout,
    Node,
    Project,
    Run,
    Workspace,
    current_checkout,
    current_workspace,
    init,
    open_project as open,
)
from .diagnostics import Alert, HealthReport
from .frontier import FrontierEntry, FrontierReport, Inversion
from .gc import GcReport
from .util import UrError

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "Alert",
    "ApplyResult",
    "Checkout",
    "FrontierEntry",
    "FrontierReport",
    "GcReport",
    "HealthReport",
    "Inversion",
    "Node",
    "Project",
    "Run",
    "UrError",
    "Workspace",
    "current_checkout",
    "current_workspace",
    "init",
    "open",
]
