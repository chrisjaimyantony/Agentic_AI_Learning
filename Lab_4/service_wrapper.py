from semantic_kernel import Kernel
from semantic_kernel.functions import KernelArguments

from plugins.performance import PerformancePlugin


class PerformanceService:
    steps = ("validate", "score", "report")

    def __init__(self):
        self.kernel = Kernel()
        self.kernel.add_plugin(PerformancePlugin(), plugin_name="Performance")

    async def run_step(self, step: str, data: str) -> str:
        if step not in self.steps:
            raise ValueError(f"Unknown step: {step}")
        try:
            result = await self.kernel.invoke(
                plugin_name="Performance",
                function_name=step,
                arguments=KernelArguments(data=data),
            )
        except Exception as exc:
            cause = exc
            while cause.__cause__ is not None:
                cause = cause.__cause__
            raise ValueError(f"{step} failed: {cause}") from exc
        if result is None or not isinstance(result.value, str):
            raise ValueError(f"{step} returned no text.")
        return result.value

    async def run_chain(self, data: str) -> dict[str, str]:
        outputs = {}
        for step in self.steps:
            data = await self.run_step(step, data)
            outputs[step] = data
        return outputs
