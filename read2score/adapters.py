"""Public snapshots and private grading live on opposite sides of this interface."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .profile import TaskSpec


class AgentAdapter(ABC):
    @abstractmethod
    def run(self, task_id: str) -> Any:
        """Run a candidate in a fresh environment and return its submitted artifact."""


class BenchmarkAdapter(ABC):
    @abstractmethod
    def snapshots(self) -> Iterable[TaskSpec]:
        """Yield public inputs in stable order. Never expose private verifier data."""

    @abstractmethod
    def grade(self, task_id: str, artifact: Any) -> int:
        """Apply the official verifier and return binary success."""


@dataclass
class CallbackAgent(AgentAdapter):
    run_one: Callable[[str], Any]

    def run(self, task_id: str) -> Any:
        return self.run_one(task_id)


@dataclass
class CallbackBenchmark(BenchmarkAdapter):
    public_inputs: Callable[[], Iterable[TaskSpec]]
    verify: Callable[[str, Any], int]

    def snapshots(self) -> Iterable[TaskSpec]:
        return self.public_inputs()

    def grade(self, task_id: str, artifact: Any) -> int:
        return self.verify(task_id, artifact)
