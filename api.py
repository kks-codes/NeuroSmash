import glob
import os
import re

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

DATA = "data"
app = FastAPI(title="NeuroSmash API")


def check_clip(clip: str):
    if not re.fullmatch(r"[A-Za-z0-9_]+", clip):
        raise HTTPException(400, "bad clip name")


def read_csv(path: str):
    if not os.path.exists(path):
        raise HTTPException(404, f"{os.path.basename(path)} not found")
    df = pd.read_csv(path)
    # NaN is not valid JSON, so turn it into null
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@app.get("/clips")
def list_clips():
    files = glob.glob(f"{DATA}/*_angles.csv") + glob.glob(f"{DATA}/*_hit_windows.csv")
    names = {os.path.basename(f).split("_")[0] for f in files}
    return sorted(names)


@app.get("/clips/{clip}/hits")
def hits(clip: str):
    check_clip(clip)
    return read_csv(f"{DATA}/{clip}_hit_windows.csv")


@app.get("/clips/{clip}/angles")
def angles(clip: str):
    check_clip(clip)
    path = f"{DATA}/{clip}_angles.csv"
    if not os.path.exists(path):
        path = f"{DATA}/{clip}_near_angles.csv"
    return read_csv(path)


@app.get("/clips/{clip}/contacts")
def contacts(clip: str):
    check_clip(clip)
    return read_csv(f"{DATA}/{clip}_contacts.csv")


@app.get("/clips/{clip}/flags")
def flags(clip: str):
    check_clip(clip)
    path = f"{DATA}/{clip}_flags.json"
    if not os.path.exists(path):
        raise HTTPException(404, "no flags for this clip")
    import json
    with open(path) as f:
        return json.load(f)


@app.get("/clips/{clip}/images")
def images(clip: str):
    check_clip(clip)
    return sorted(os.path.basename(p) for p in glob.glob(f"{DATA}/{clip}_*.png"))


@app.get("/images/{filename}")
def image(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9_.]+\.png", filename):
        raise HTTPException(400, "bad filename")
    path = f"{DATA}/{filename}"
    if not os.path.exists(path):
        raise HTTPException(404, "not found")
    return FileResponse(path)