# NeuroSmash

Single-camera badminton smash analysis. From an ordinary side-on video it finds the smashes, measures joint angles at contact, and flags swings that differ from the player's own usual pattern.

**Live demo:** https://neurosmash.streamlit.app
**API:** https://neurosmash.onrender.com/docs

The demo API runs on a free server, so the first load can take up to a minute while it wakes up.

## What it does

- Detects smash contacts from wrist speed (MediaPipe pose), with no ball needed.
- Computes elbow, shoulder and knee angles on the hitting side (`--hand left/right`).
- Takes a 5-frame window around each contact and compares every hit to the median of the player's **other** hits.
- Flags a hit when a value is more than 15 degrees away from that baseline.
- Tests ball tracking with TrackNetV3 on broadcast footage and fuses it with pose.

## What it does not do

- The flags show **inconsistency, not good or bad technique**.

## Validation (own clip, checked by eye)

Clip: `myclip1`, 30 fps, side-on, one player, about 12 smashes hit.

| Result | Count |
|---|---|
| Hits detected | 12 |
| Real contacts | 10 |
| Not a smash | 1 |
| Backswing, not contact | 1 |

I removed the two false detections by hand before computing flags. 

Of the 10 contacts, 4 were flagged: hits 188, 365 and 425 on elbow angle, and hits 188, 365 and 634 on shoulder angle. The shoulder angle is the coarsest of the three measures.

## Other clips

| Clip | Source | Result |
|---|---|---|
| smash1 | [YouTube training drill](https://youtu.be/Px5XUqcvyXc) | 3 hits found by pose, all checked by eye. TrackNet failed because many shuttles are on court. |
| rally9 | [Broadcast footage (YouTube)](https://youtu.be/aE3hO657qH8) | TrackNet worked after I removed a false lock on a line judge's cap. 3 contacts found, only 1 with reliable arm data. |
| clip1 | Own net-shot clip | Pose-based detection gave 5 false hits (the racket is held forward). Kept as a known failure case. |

## Pipeline

```
extract_pose.py -> compute_angles.py -> pose_hits.py -> hit_sheets.py (check by eye)
-> make_windows.py -> flags.py -> api.py (FastAPI) -> app.py (Streamlit)
```

Ball tracking: [TrackNetV3](https://github.com/qaz812345/TrackNetV3), run separately. Its outputs are in `data/ball/`, and `draw_ball.py`, `draw_ball_clean.py`, `fuse.py` and `hits.py` use them.

## Run it on your own clip

Needs Python 3.11 and a side-on clip with one player and one shuttle at a time. 60 fps is better than 30.

```bash
python -m venv venv && source venv/bin/activate
pip install mediapipe opencv-python pandas numpy
mkdir -p data/raw_videos        
python extract_pose.py myclip   
python compute_angles.py myclip --hand right
python pose_hits.py myclip
python hit_sheets.py myclip     
python make_windows.py myclip --exclude <false hit frames>
python flags.py data/myclip_hit_windows.csv
```

To view it locally, use two terminals:

```bash
python -m uvicorn api:app --reload
python -m streamlit run app.py
```

## Limitations

- One player, one camera angle, 10 hits in the main clip. This is a proof of concept, not a validated tool.
- The main clip is 30 fps, so a 5-frame window covers about 0.17 s and contact can be 1-2 frames off.
- Hit detection needs a human check. 2 of 12 detections were wrong.
- Ball tracking was only reliable on broadcast footage with one shuttle in play.
- Shoulder angle is the elbow-shoulder-hip angle from MediaPipe, not true shoulder rotation.
- Single-frame angles are noisy, so the pipeline uses windows.

## Credits

Pose: MediaPipe. Ball tracking: [TrackNetV3](https://github.com/qaz812345/TrackNetV3). smash1 and rally9 are third-party videos used for testing only; the videos are not included in this repo.

## Project by

Karen Shreya -- BCA Data Science Honours, SRM Institute of Science and Technology