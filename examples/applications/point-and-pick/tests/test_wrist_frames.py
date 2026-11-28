import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
from point_and_pick.camera_intrinsics import CameraIntrinsics
from point_and_pick.object_finder import (
    FinderAnswer,
    FoundObject,
    ObjectFinder,
    encode_jpeg,
)
from point_and_pick.scene_camera import SceneCamera, SceneSource
from point_and_pick.skills import arm, grasp
from point_and_pick.station_frames import PosedFrame, ToolPose, decode_jpeg
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.station_client import Lease


class WristFrameTests(unittest.IsolatedAsyncioTestCase):
    def context(self) -> arm.ArmContext:
        calibration = WristCameraCalibration(
            camera="wrist",
            intrinsics=CameraIntrinsics(
                image_width=1280,
                image_height=720,
                camera_matrix=np.array([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]]),
                distortion=np.zeros(5),
            ),
            tool_from_camera=np.eye(4),
        )
        return arm.ArmContext(
            cast(StationClient, None),
            cast(Lease, None),
            "arm",
            "wrist",
            calibration,
            cast(arm.ObjectFinder, None),
        )

    async def test_resolution_switch_preserves_calibrated_pixel_rays(self) -> None:
        ctx = self.context()
        for width, height in ((1280, 720), (960, 540), (640, 360)):
            with self.subTest(width=width, height=height):
                image = np.zeros((height, width, 3), dtype=np.uint8)
                image[height // 3 : height // 2, width // 4 : width // 2] = 255
                source = PosedFrame(
                    image,
                    encode_jpeg(image),
                    (0.0,) * 5,
                    ToolPose((0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0)),
                    123.0,
                )
                with patch.object(arm, "grab_posed_frame", return_value=source):
                    frame = await ctx.wrist_frame()
                self.assertEqual(frame.image_bgr.shape[:2], (720, 1280))
                self.assertEqual(decode_jpeg(frame.jpeg).shape[:2], (720, 1280))
                rows, columns = np.where(frame.image_bgr[:, :, 0] > 127)
                pixel = (float(columns.mean()), float(rows.mean()))
                _, direction = ctx.calibration.pixel_ray_in_world(frame.tool, pixel)
                expected = np.array([-160.5 / 800, -60.5 / 800, 1.0])
                expected /= np.linalg.norm(expected)
                np.testing.assert_allclose(direction, expected, atol=0.001)
                self.assertEqual(frame.captured_unix_s, 123.0)
                self.assertEqual(frame.tool, source.tool)

    async def test_rotated_stream_is_refused_before_geometry(self) -> None:
        ctx = self.context()
        image = np.zeros((960, 540, 3), dtype=np.uint8)
        source = PosedFrame(
            image,
            encode_jpeg(image),
            (0.0,) * 5,
            ToolPose((0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0)),
            123.0,
        )
        with (
            patch.object(arm, "grab_posed_frame", return_value=source),
            self.assertRaisesRegex(ValueError, "different shape"),
        ):
            await ctx.wrist_frame()

    async def test_wrist_acquisition_permanently_stops_phone_item_prompts(self) -> None:
        ctx = self.context()
        phone = np.zeros((720, 1280, 3), dtype=np.uint8)
        wrist = phone.copy()
        prompts: list[str] = []
        visible = True

        async def find_named(image_bgr: np.ndarray, description: str) -> FinderAnswer:
            prompts.append("phone" if image_bgr is phone else "wrist")
            return FinderAnswer(
                FoundObject("red tape roll", (320, 240, 450, 340)) if visible else None,
                "not visible" if not visible else "",
                0.0,
                "",
            )

        ctx.finder = cast(ObjectFinder, SimpleNamespace(find_named=find_named))
        ctx.scene = SceneSource(
            SceneCamera("phone_scene", ctx.calibration), lambda: phone
        )
        before = await arm.find_in_scene(ctx, "red tape roll")
        self.assertIsInstance(before, arm.SceneSighting)
        source = PosedFrame(
            wrist,
            encode_jpeg(wrist),
            (0.0,) * 5,
            ToolPose((0.0, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0)),
            123.0,
        )
        target = arm.Target(label="red tape roll")
        with patch.object(arm, "grab_posed_frame", return_value=source):
            found = await arm.locate(ctx, target)
            self.assertIsInstance(found, arm.Located)
            self.assertIn("red tape roll", ctx.wrist_acquired)
            self.assertIs(grasp._recent_sighting(ctx, target, [0.0] * 5), found)
            self.assertIsInstance(await arm.find_in_scene(ctx, "red tape roll"), str)
            visible = False
            self.assertIsInstance(await arm.locate(ctx, target), str)
            self.assertIsInstance(await arm.find_in_scene(ctx, "red tape roll"), str)
            # A different object may still be searched for with the phone.
            visible = True
            self.assertIsInstance(
                await arm.find_in_scene(ctx, "blue block"), arm.SceneSighting
            )
        self.assertEqual(prompts, ["phone", "wrist", "wrist", "phone"])


if __name__ == "__main__":
    unittest.main()
