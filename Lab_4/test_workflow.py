from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from service_wrapper import PerformanceService

DATA = Path(__file__).parent / "data"


class WorkflowTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = PerformanceService()

    async def test_main_class(self):
        result = await self.service.run_chain((DATA / "marks.csv").read_text())
        self.assertEqual(list(result), ["validate", "score", "report"])
        self.assertIn("S04,32,39,40,37.0,Needs support", result["score"])
        self.assertIn("math: 56.00", result["report"])
        self.assertIn("Distinction: 3", result["report"])

    async def test_boundaries_and_manual_steps(self):
        data = (DATA / "boundaries.csv").read_text()
        automated = await self.service.run_chain(data)
        for step in ("validate", "score", "report"):
            data = await self.service.run_step(step, data)
            self.assertEqual(data, automated[step])
        for row in ("40.0,On track", "75.0,Distinction", "39.67,Needs support"):
            self.assertIn(row, automated["score"])

    async def test_rejects_invalid_data(self):
        header = "student,math,science,english\n"
        for data in ("", header, "student,math\nA,20", header+"A,,50,60",
                     header+"extra,A,30,50,60", header+"A,no,50,60", header+"A,101,50,60", header+"A,0.5,50,60",
                     header+" ,30,50,60", header+"A,30,50,60\n A ,40,50,60"):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "validate failed"):
                await self.service.run_chain(data)
