import os
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Class Marks API", version="1.0")
DATA = Path(__file__).parent / "data" / "marks.csv"
SUBJECTS = ["math", "science", "english"]
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


class Cutoff(BaseModel):
    subject: Literal["math", "science", "english"] = "math"
    cutoff: int = Field(default=40, ge=0, le=100, strict=True)


class Match(BaseModel):
    student: str
    mark: int


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Explore the class marks at /docs."}


@app.get("/summary", summary="Calculate the mean mark for each subject")
def summary() -> dict[str, float]:
    marks = pd.read_csv(DATA)
    return marks[SUBJECTS].mean().round(2).to_dict()


@app.post("/below-cutoff", summary="Find students scoring below a subject cutoff")
def below_cutoff(query: Cutoff) -> list[Match]:
    marks = pd.read_csv(DATA)
    rows = marks.loc[marks[query.subject] < query.cutoff, ["student", query.subject]]
    return [Match(student=student, mark=mark) for student, mark in rows.itertuples(index=False, name=None)]


@app.get("/insight", summary="Explain the subject averages using NVIDIA Nemotron")
def insight() -> dict[str, str]:
    key = os.getenv("NVIDIA_API_KEY")
    if not key:
        raise HTTPException(503, "Set NVIDIA_API_KEY to enable the AI insight.")
    averages = summary()
    try:
        response = httpx.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": (
                    f"These are class averages out of 100: {averages}. "
                    "Compare the subjects in two short sentences. Use only these numbers."
                )}],
                "max_tokens": 1024,
            },
            timeout=45,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]["content"]
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Empty model response")
    except httpx.TimeoutException:
        raise HTTPException(504, "NVIDIA timed out. Try again later.")
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(502, "NVIDIA insight unavailable. Check your key or try again later.")
    return {"model": MODEL, "insight": message.strip()}
