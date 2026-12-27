"""Parser and triage errors."""


class ParseError(ValueError):
    """Raised when nvidia-smi text cannot be parsed."""
