# SPDX-License-Identifier: Apache-2.0
"""
Interface for storage controllers

Storage controllers are separate modules/threads that sees the L1 Manager
and can operate on it.
"""

# Standard
from abc import ABC, abstractmethod

# First Party
from lmcache.v1.common.frozen_interface import frozen_interface


@frozen_interface
class StorageControllerInterface(ABC):
    @abstractmethod
    def start(self) -> None:
        """
        Start the storage controller.
        This function should be implemented by subclasses to start
        any necessary threads or processes.
        """
        pass

    @abstractmethod
    def stop(self) -> None:
        """
        Stop the storage controller.
        This function should be implemented by subclasses to stop
        any running threads or processes.
        """
        pass

    @abstractmethod
    def report_status(self) -> dict:
        """
        Return a status dict for this controller.

        Must include at least ``is_healthy: bool``.
        """
        pass
