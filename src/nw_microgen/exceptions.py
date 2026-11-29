class MicrogenError(RuntimeError):
    """Base error for generation and export failures."""


class ConfigurationError(MicrogenError):
    """Raised when a project specification is internally inconsistent."""


class ExportError(MicrogenError):
    """Raised when an output cannot be serialized."""
