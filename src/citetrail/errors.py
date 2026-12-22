"""Request errors shared by the routes. The argument is a fixed field name, never user text."""


class Invalid(Exception):
    """The request breaks the contract."""


class Unsupported(Invalid):
    """A field that would narrow the result and that this provider does not support (422)."""
