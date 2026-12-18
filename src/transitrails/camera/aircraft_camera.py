from copy import deepcopy
from arguslib.camera.undistorted_camera import UndistortedProjection, UndistortedCamera
from arguslib.camera.calibration import unit
from arguslib.instruments.instruments import Position
from arguslib.misc import geo
from arguslib.misc.geo import ft_to_km
import numpy as np


class CroppedRotatedCameraIntrinsics(UndistortedProjection):
    def __init__(
        self,
        focal_length,
        principal_point,
        uv_para,
        px_py_base,
        pad_px=55,
        neg_x_extension_px=400,
    ):
        super().__init__(focal_length, principal_point)
        self.uv_para = np.array(uv_para)
        self.px_py_base = np.array(px_py_base)
        self.pad_px = pad_px
        self.neg_x_extension_px = neg_x_extension_px

        self.origin_px_base = (
            px_py_base
            - self.uv_para * (pad_px + neg_x_extension_px)
            - np.array([-self.uv_para[1], self.uv_para[0]]) * pad_px
        )

    def view_to_image(self, v_view, normed=False):
        v_base = super().view_to_image(v_view, normed)
        u = v_base[..., 0] - self.origin_px_base[0]
        v = v_base[..., 1] - self.origin_px_base[1]

        ang = np.arctan2(self.uv_para[1], self.uv_para[0])
        cos_ang = np.cos(ang)
        sin_ang = np.sin(ang)
        u_rot = u * cos_ang + v * sin_ang
        v_rot = -u * sin_ang + v * cos_ang

        return np.stack([u_rot, v_rot], axis=-1)

    def image_to_view(self, p_image, norm: bool = False):
        ang = np.arctan2(self.uv_para[1], self.uv_para[0])
        cos_ang = np.cos(-ang)
        sin_ang = np.sin(-ang)
        u_rot = p_image[..., 0] * cos_ang + p_image[..., 1] * sin_ang
        v_rot = -p_image[..., 0] * sin_ang + p_image[..., 1] * cos_ang
        u_base = u_rot + self.origin_px_base[0]
        v_base = v_rot + self.origin_px_base[1]
        p_image = np.stack([u_base, v_base], axis=-1)
        x = (p_image[..., 0] - self.principal_point[0]) / self.focal_length
        y = (p_image[..., 1] - self.principal_point[1]) / self.focal_length
        z = np.ones_like(x)
        vec = np.stack([x, y, z], axis=-1)
        return vec / np.linalg.norm(vec, axis=-1, keepdims=True) if norm else vec

    @classmethod
    def from_existing_intrinsics(
        cls,
        base_intrinsics: UndistortedProjection,
        uv_para,
        px_py_base,
        pad_px=55,
        neg_x_extension_px=400,
    ):
        return cls(
            focal_length=base_intrinsics.focal_length,
            principal_point=base_intrinsics.principal_point,
            uv_para=uv_para,
            px_py_base=px_py_base,
            pad_px=pad_px,
            neg_x_extension_px=neg_x_extension_px,
        )


def get_air_heading(fleet, icao, time):
    """Bearing of the aircraft's motion through the air: from its position at
    the last 15 s slot, advected by the fleet's winds, to where it is now.

    This is the geometry the old `AircraftPos.get_heading(advection_winds=
    "aircraft")` used; it needs the fleet loaded with the aircraft winds."""
    fl = fleet.flightlocs
    i = fleet.get_ids().index(icao)
    daysec = time.hour * 3600 + time.minute * 60 + time.second
    slot = daysec // fleet.time_resolution
    age_s = daysec - slot * fleet.time_resolution
    if age_s == 0:
        # On a slot boundary the current position *is* that slot, so step back one.
        slot -= 1
        age_s = fleet.time_resolution

    def at_slot(var):
        return float(np.ma.filled(fl.data[var][i, slot], np.nan))

    lon_then, lat_then = geo.xy_offset_to_ll(
        at_slot("lon"),
        at_slot("lat"),
        at_slot("wind_u") * age_s / 1000,
        at_slot("wind_v") * age_s / 1000,
    )
    lon_now, lat_now, _ = fleet.interpolate_position(icao, time)
    return geo.calculate_bearing(lat_then, lon_then, lat_now, lon_now)


def get_aircraft_camera(
    time, aircraft_interface, icao, pad_px=55, neg_x_extension_px=400, strip_camera=None
):
    """Camera whose image is the strip cut along the aircraft's advected track.

    Building the camera from config takes ~2 s; pass a camera from a previous call
    as `strip_camera` to reuse it (its intrinsics are replaced in place)."""
    base_camera = aircraft_interface.camera

    # Get the aircraft position and orientation in the image
    lon, lat, alt_geom = aircraft_interface.fleet.interpolate_position(icao, time)
    pos = Position(lon, lat, ft_to_km(alt_geom))
    heading = get_air_heading(aircraft_interface.fleet, icao, time)
    upstream = pos.ead_to_lla(0, heading, 1.0)
    px_x, px_y = base_camera.target_pix(pos)
    px_x_upstream, px_y_upstream = base_camera.target_pix(upstream)
    uv_para = unit(np.array([px_x_upstream - px_x, px_y_upstream - px_y]))

    alt_intrinsic = CroppedRotatedCameraIntrinsics.from_existing_intrinsics(
        base_camera.intrinsic,
        uv_para,
        np.array([px_x, px_y]),
        pad_px=pad_px,
        neg_x_extension_px=neg_x_extension_px,
    )

    # cam_acft = deepcopy(base_camera)
    # deepcopy doesn't work. but
    cam_acft = strip_camera if strip_camera is not None else UndistortedCamera.from_config(**base_camera.attrs)
    cam_acft.intrinsic = alt_intrinsic
    return cam_acft
