"""DentaQuality — image quality assessment via PIL+numpy rules."""
from .assessor import assess_quality, QualityResult

__all__ = ["assess_quality", "QualityResult"]
