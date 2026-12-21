"""Wake your camera AI only when something changes inside a fixed zone."""
from .core import CameraGate, ChangeScorer, Gate, Zone

__version__ = "0.1.0"
__all__ = ["CameraGate", "ChangeScorer", "Gate", "Zone"]
