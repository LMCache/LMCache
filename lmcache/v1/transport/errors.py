# SPDX-License-Identifier: Apache-2.0
"""Request failure and handler rejection contracts shared by transports."""


class InvalidRequestError(ValueError):
    """A validated request was refused without changing handler state."""


class MPServerUnavailableError(TimeoutError, ConnectionError):
    """The server went away before it answered a request.

    It subclasses ``TimeoutError`` so callers catching ``TimeoutError`` also
    handle server disconnects.

    Args:
        code: The gRPC status code name, such as ``"UNAVAILABLE"``.
        details: The status message.
    """

    def __init__(self, code: str, details: str) -> None:
        super().__init__(f"LMCache server unavailable ({code}): {details}")
        self.code = code
        self.details = details

    def __reduce__(self) -> tuple[type, tuple[str, str]]:
        return type(self), (self.code, self.details)


class MPRequestError(RuntimeError):
    """A request failed locally or on the server.

    Args:
        code: The failure's code, such as ``"INTERNAL"`` or ``"CLIENT_CLOSED"``.
        details: The reason for the failure.
    """

    def __init__(self, code: str, details: str) -> None:
        super().__init__(f"LMCache request failed ({code}): {details}")
        self.code = code
        self.details = details

    def __reduce__(self) -> tuple[type, tuple[str, str]]:
        return type(self), (self.code, self.details)


# Request failures include client shutdown, server errors and timeouts.
REQUEST_FAILURES = (TimeoutError, MPRequestError)
