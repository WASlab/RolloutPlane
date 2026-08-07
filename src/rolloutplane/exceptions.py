class RolloutPlaneError(Exception):
    """Base RolloutPlane exception."""


class ConflictError(RolloutPlaneError):
    """The request conflicts with immutable or active state."""


class NotFoundError(RolloutPlaneError):
    """A requested object does not exist."""


class InvalidLeaseError(RolloutPlaneError):
    """A lease is absent, expired, released, or mismatched."""

