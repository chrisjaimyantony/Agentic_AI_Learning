from io import StringIO

import pandas as pd
from semantic_kernel.functions import kernel_function

SUBJECTS = ["math", "science", "english"]
BANDS = ["Needs support", "On track", "Distinction"]


class PerformancePlugin:
    @kernel_function(description="Validate student IDs and whole marks, then return clean CSV.")
    def validate(self, data: str) -> str:
        frame = pd.read_csv(StringIO(data), dtype=str, keep_default_na=False)
        required = ["student", *SUBJECTS]
        if not isinstance(frame.index, pd.RangeIndex):
            raise ValueError("A record has more values than the header.")
        if set(frame.columns) != set(required):
            raise ValueError("Expected columns: student, math, science, english.")
        if frame.empty:
            raise ValueError("The dataset needs at least one student.")
        frame["student"] = frame["student"].str.strip()
        if frame.student.eq("").any() or frame.student.duplicated().any():
            raise ValueError("Student IDs must be present and unique.")
        for name in SUBJECTS:
            values = pd.to_numeric(frame[name], errors="coerce")
            if not (values.between(0, 100) & values.mod(1).eq(0)).all():
                raise ValueError(f"{name} must contain whole marks from 0 to 100.")
            frame[name] = values.astype(int)
        return frame[required].to_csv(index=False)

    @kernel_function(description="Calculate each student's average and performance band.")
    def score(self, data: str) -> str:
        frame = pd.read_csv(StringIO(data), dtype={"student": str}, keep_default_na=False)
        means = frame[SUBJECTS].mean(axis=1)
        frame["average"] = means.round(2)
        frame["band"] = pd.cut(means, [0, 40, 75, 101], right=False, labels=BANDS)
        return frame.to_csv(index=False)

    @kernel_function(description="Summarize a scored class using band counts and subject means.")
    def report(self, data: str) -> str:
        frame = pd.read_csv(StringIO(data), keep_default_na=False)
        lines = [f"Students: {len(frame)}", "Subject averages:"]
        lines.extend(f"  {name}: {frame[name].mean():.2f}" for name in SUBJECTS)
        lines.append("Performance bands:")
        lines.extend(f"  {band}: {frame.band.eq(band).sum()}" for band in BANDS)
        return "\n".join(lines)
