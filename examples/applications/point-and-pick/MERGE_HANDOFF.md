# Merge handoff: `dev` → next merge (2026-11-29)

For the teammate doing the next merge into `jednhk/rua` `dev`. Also read
`INTEGRATION_HANDOFF.md` (GUI internals) and `DEMO_HANDOFF.md` (demo, hardware and Mac setup).

## Where the branches stand

| Branch | Head | State vs `dev` |
|---|---|---|
| `dev` | `e4c0558` | **Integration branch: everything below is in it** except Shawn's peer branch |
| `main` | `658d81f` | 16 commits behind `dev` (voice command PR #1); fully contained in `dev` |
| `nhien` | `5608d44` | GUI, gestures, pointing ray, typechecks: fully contained in `dev` |
| `mintie/point-and-pick-demo` | `396555e` | Typed demo (`demo.py`, `fast_pick.py`): fully contained in `dev` |
| `shawn/dev/peer_communication` | `b289421` | **1 commit not in `dev`: the next merge** (multi-robot peer coordination) |

## What landed on `dev` since `nhien` (so you know what not to undo)

- `ed81745`: merge of the demo branch: side / angled picks solved at the grasp point,
  grasps from the calibrated first sighting, overhead-iPhone `calibrate` (ChArUco homography)
  and drop-on-hand, name matching by meaning, fixed LiveKit room + saved 7-day phone link,
  smooth 50 Hz breathing. `demo.py` keeps nhien's typing refactors (`fp.tool_of`,
  `fp.require_template`, None checks, typed fields).
- `85cca4c`: `sop/start_station.sh` macOS branch: without a cargo build it runs the published
  wheel (`uvx --from hebbian-rua==0.1.11 rua serve`) with `~/.config/rua/so101-arm-configs` and
  the private profile copy. Lets the GUI's **Start Real** work on the MacBook. The Linux
  release-build path is unchanged.
- `a7aface`: `skills/arm.py` `same_thing()`: a one-word request matches on that word ("fox" ↔
  "orange fox plush"). Before, two shared words were required, so a survey that saw the object
  still reported "not found" and the GUI fell back to slow SDK control.
- `ff920fd`: `skills/survey.py` `find_located()`: after turning to the surveyed angle, look by
  the survey's label, then by the user's words.
- `e4c0558`: `DEMO_HANDOFF.md`: local files a fresh checkout needs (see below).

## The next merge: `origin/shawn/dev/peer_communication`

Dry run on `dev` @ `e4c0558` (`git merge --no-commit origin/shawn/dev/peer_communication`):

| File | Result |
|---|---|
| `point_and_pick/gui_runtime.py` | **CONFLICT, 8 regions** |
| `point_and_pick/gui_static/index.html` | **CONFLICT, 3 regions** |
| `gui.py`, `point_and_pick/gui_server.py`, `shared_context.py`, `skills/router.py`, `sim/*` | merge cleanly |
| `peer_link.py`, `peer_setup.py`, `skills/peer.py`, `sim/start_two_sims.sh`, `sim/table_scene_arm_{a,b}.xml`, `tests/test_peer_coordination.py` | new files, no conflict |

How to resolve: **keep both sides**. Each conflict is a feature from each branch in the same
spot. Don't pick one side wholesale.

- `gui_runtime.py`: keep `dev`'s direct `:8781` USB media resolution, LiveKit phone invite +
  hot-attach, camera-only lease fallback, `WaveHi` / `PointAtItem` / `GiveToHand`, idle breath and
  the 2D pointing ray `_scene_first`, **alongside** Shawn's `PeerRegistry`,
  `PeerInspect` / `PeerCommand` and `execute_peer_command`.
- `index.html`: keep `dev`'s `#phone-modal` and the **Wave Hi / Gestures / Breath / Voice**
  controls **alongside** Shawn's **Setup / Pairing** tab, peer tiles and **STOP ALL**.
- Check `gui.py` still takes `--phone` together with `--robot-name`, `--peer`, `--peer-token`,
  `--allow-remote-ui`, and that `gui_server.py` still has `POST /api/phone-invite` and the
  `X-Frame-Seq` 204 camera polling beside `/api/setup`, `/api/peers*` and token-checked `/api/peer/*`.
  These merge cleanly, but verify.

Suggested steps:

```sh
git switch dev && git pull
git switch -c merge/peer-into-dev
git merge --no-ff origin/shawn/dev/peer_communication
# resolve gui_runtime.py and index.html (keep both sides), then run the checks below
git push origin merge/peer-into-dev:dev     # or open a PR into dev
```

## Checks to run before pushing (all pass on `dev` @ `e4c0558`)

```sh
uv sync --project examples/python            # first time only (~3 min)
uvx ruff@0.17.6 check .                      # repo, pinned version
uvx ruff@0.17.6 format --check examples/applications/point-and-pick
(cd examples/applications/point-and-pick && uvx ty@0.0.107 check)   # pinned ty
PYTHONPATH=examples/applications/point-and-pick uv run --project examples/python --with pytest \
  pytest examples/applications/point-and-pick/tests/ -q            # 60 tests on dev (+ Shawn's peer tests)
```

The **root** `ty check` shows 79 `import-not-found` diagnostics on a machine without a root
`.venv`, the same on unmodified `dev`. That's environmental, not a regression; run it where
the root project environment is synced.

## Never commit

`calibration/` (exception: `calibration/wrist_camera.json` for arm 5B7B008348 is committed on purpose,
user decision; keep it in sync if you recalibrate), `models/`, `runs/`, `.env`, `robots/so101/` (fetched assets),
`calibration/phone_invite.json` (holds a LiveKit token), or local arm profiles
(`~/.config/rua/...`). All except the profiles are git-ignored; check `git status` anyway.

## Known open issues (not merge blockers)

1. **SDK fallback vs the station version**: the GUI's direct-SDK fallback calls `preview_pose`
   with `max_joint_speed`, which station 0.1.11 rejects (`unknown field max_joint_speed`), so the
   fallback can't work against the wheel the MacBook runs. The `a7aface`/`ff920fd` fixes make it
   much less likely to be reached.
2. **The GUI leaves torque on when it stops** (so the arm doesn't drop). The next station start
   then fails preflight ("All SO-101 motors must start with torque off") until torque is
   released with the arm supported (`rua disable --config <arm config json>`).
3. **Fresh checkouts need local files** before the GUI or demo runs: SO-101 model files in
   `robots/so101/` (copy from `~/.config/rua/station-*/robots/so101/`; checksums in
   `robots/so101-assets.toml`), `calibration/wrist_camera.json`, and the hand model (auto-downloaded).
   See `DEMO_HANDOFF.md`.
4. Wall grip on the tape and side picks are new on hardware; the overhead-iPhone handover needs
   `calibrate` after every phone move.
