"""CUDA expression generator."""

import logging
import warnings

from ffcx.ir.representation import ExpressionIR
from ffcx.options import Options

logger = logging.getLogger("ffcx-backends")


def generator(ir: ExpressionIR, options: Options) -> tuple[str, str]:
    """Generate UFCx code for an expression."""
    warnings.warn("Not implemented.", stacklevel=2)
    return ("", "")
