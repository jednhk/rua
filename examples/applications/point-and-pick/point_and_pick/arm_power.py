"""Power the arm on for a run, and always offer to power it off afterwards.

A powered arm holds its pose until someone turns torque off. The scripts call
`offer_release` from a `finally` block, so the arm is never left holding
silently after an error, a safety trip or Ctrl-C.
"""

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode


async def power_on(station: StationClient, arm: str) -> None:
    if (await station.arm(arm).state()).mode != ArmMode.holding:
        enabled = await station.arm(arm).enable()  # holds the present pose
        if not enabled.completed:
            raise SystemExit(
                f"Could not enable the arm: {enabled.outcome} {enabled.detail}"
            )


async def offer_release(station: StationClient, arm: str) -> None:
    state = await station.arm(arm).state()
    if state.mode == ArmMode.disabled:
        return
    if state.active_trip:
        print(f"The station stopped the arm: {state.active_trip}")
    print("The arm is still powered and holding its pose.")
    # No lease is held any more, so blocking on the terminal is harmless.
    try:
        answer = input(  # noqa: ASYNC250
            "Support the arm, then press Enter to turn torque off "
            "(or type k to keep it holding): "
        )
    except EOFError:  # no one at the terminal to support it: keep holding
        print("\nNo answer: the arm keeps holding.")
        return
    if answer.strip().lower() != "k":
        result = await station.arm(arm).disable()
        print(f"Torque off: {result.outcome}")


async def require_camera(station: StationClient, name: str) -> None:
    """Quit with a clear message if the station has no camera `name`.

    A lease that requires a camera the station doesn't have is granted, but
    every move is then refused as "camera unavailable": a shell left with the
    simulator's POINT_AND_PICK_CAMERA=sim_wrist looked like a broken camera."""
    names = await station.camera_names()
    if name not in names:
        raise SystemExit(
            f"The station has no camera {name!r} (it has {names}). "
            "Is POINT_AND_PICK_CAMERA left over from the simulator? "
            "unset POINT_AND_PICK_CAMERA POINT_AND_PICK_CALIBRATION"
        )
