# Arm configuration for SO-101 5B7B008348 (user decision: committed, 2026-11-29)

Copies of the arm registry entry the station reads, so a teammate can run this exact
arm without recalibrating. They only match **this physical arm**: `calibration.json`
holds the servo homing offsets written to its motors by `so101 setup`.

| File | What |
|---|---|
| `5B7B008348/setup.toml` | Joint signs and offsets. `wrist_flex` offset is -0.0126 rad: the 2026-11-29 recalibration set +0.4506 (gripper ~26 deg off vertical); restoring the earlier value made jaws-down straight (user-checked). |
| `5B7B008348/calibration.json` | LeRobot-format servo calibration (homing offsets, ranges) matching the motors' EEPROM. |
| `5B7B008348/cameras.toml` | Wrist camera selector (`0c45:1915:SN0001`). |

## Install on a station machine

```sh
mkdir -p ~/.config/rua/so101-arm-configs/arms/5B7B008348
cp arm_config/5B7B008348/* ~/.config/rua/so101-arm-configs/arms/5B7B008348/
```

Then start the station with `--so101-config-directory ~/.config/rua/so101-arm-configs`
(`demo.sh` and the macOS branch of `sop/start_station.sh` do).

## Station setting this arm needs: enable drift 0.08 rad

The wrist flex sags ~3.7 deg under the gripper and camera during the 0.25 s enable
hold (its servo P gain is 16), which is over the bundled 0.05 rad limit, so enable always
fails with "Moved during enable". Run the station from a copy of the bundled profiles with
that one value raised:

```sh
S=$(dirname "$(find ~/.cache/uv -path '*share/hebbian-rua/profiles/so101-common.toml' | head -1)")/..
mkdir -p ~/.config/rua/station-5B7B008348 && cp -R "$S/profiles" "$S/robots" ~/.config/rua/station-5B7B008348/
sed -i '' 's/^enable_drift_limit_radians = 0.05$/enable_drift_limit_radians = 0.08/' \
  ~/.config/rua/station-5B7B008348/profiles/so101-common.toml
# then: rua serve --profile-directory ~/.config/rua/station-5B7B008348/profiles ...
```

(On Linux drop the `''` after `sed -i`.) The surface, collision, effort and watchdog checks are
unchanged.

## Not here: `gripper.toml`

The Linux box had `arms/5B7B008348/gripper.toml` with `force_fraction = 0.12` (12 % of rated
torque for closing and holding, up from the default 10 %). It was never copied to the MacBook,
so it isn't committed. To restore it, put `force_fraction = 0.12` in that file and restart the
station.
