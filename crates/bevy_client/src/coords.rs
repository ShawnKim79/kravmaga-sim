//! Spatial coordinate, orientation, and FOV conversions between `game_core` 2D space
//! and Bevy right-handed 3D world space (`+Y` up).
//!
//! ## Handedness Convention
//! In `game_core`:
//! - `look_angle_deg = 0°` points along `+X`.
//! - Positive angles (`+90°`, `Direction::Left`, `AudioSector::Left`) point toward `+Y`.
//! - Negative angles (`-90°`, `Direction::Right`, `AudioSector::Right`) point toward `-Y`.
//!
//! In Bevy right-handed 3D (`+Y` up), when facing `+X`, `Right = Forward × Up = (0, 0, +1)` (`+Z`)
//! and `Left = (0, 0, -1)` (`-Z`). Mapping `game_core (x, y)` -> `Bevy (x, height_y, -y)` is an
//! exact isometric bijection that preserves distances and keeps Left/Right head turns, slips,
//! and blind-spot sectors aligned with the 1st-person screen.

use std::f32::consts::FRAC_PI_2;

use bevy::math::{Quat, Vec3};
use bevy::transform::components::Transform;
use game_core::fov::FOV_HALF_ANGLE_DEG;
use game_core::state::Vec2 as SimVec2;

/// Standard 1st-person player eye height in meters (`y = 1.65m`).
pub const PLAYER_EYE_HEIGHT_M: f32 = 1.65;

/// Total horizontal FOV in degrees (`±55° = 110°`).
pub const PLAYER_HORIZONTAL_FOV_DEG: f32 = FOV_HALF_ANGLE_DEG * 2.0;

/// Default aspect ratio (`16:9`) used before or without a window resize event.
pub const DEFAULT_ASPECT_RATIO: f32 = 16.0 / 9.0;

/// Slight downward combat gaze pitch (radians) in 1st-person view so both full-height
/// opponents and near-field dojo range rings remain comfortably framed.
pub const FIRST_PERSON_GAZE_PITCH_RAD: f32 = -0.16;

/// Converts a 2D `game_core::state::Vec2` coordinate (meters) into Bevy 3D space at `height_y`.
#[inline]
pub fn sim_to_world_3d(pos: SimVec2, height_y: f32) -> Vec3 {
    Vec3::new(pos.x, height_y, -pos.y)
}

/// Projects a Bevy 3D world position back onto the 2D `game_core::state::Vec2` ground plane.
#[inline]
pub fn world_3d_to_sim(pos: Vec3) -> SimVec2 {
    SimVec2::new(pos.x, -pos.z)
}

/// Unit horizontal forward direction in Bevy 3D space for `look_angle_deg` (`0°` = `+X`, `+90°` = `-Z`).
#[inline]
pub fn forward_dir_from_look_deg(look_angle_deg: f32) -> Vec3 {
    let rad = look_angle_deg.to_radians();
    Vec3::new(rad.cos(), 0.0, -rad.sin()).normalize_or_zero()
}

/// Computes the Bevy yaw rotation `Quat` whose local `-Z` forward axis points along `look_angle_deg`.
#[inline]
pub fn look_quat_from_angle_deg(look_angle_deg: f32) -> Quat {
    // At yaw = -FRAC_PI_2, Bevy's local -Z rotates to +X (look_angle_deg = 0°).
    // Increasing look_angle_deg (+Left) rotates +counter-clockwise around +Y toward -Z.
    Quat::from_rotation_y(look_angle_deg.to_radians() - FRAC_PI_2)
}

/// Computes a horizontal yaw `Quat` at `from` facing `toward` in `game_core` coordinates.
/// Falls back to `0°` (`+X`) if the two positions coincide.
#[inline]
pub fn facing_quat_from_sim(from: SimVec2, toward: SimVec2) -> Quat {
    if from.distance(toward) <= 1e-5 {
        look_quat_from_angle_deg(0.0)
    } else {
        look_quat_from_angle_deg(from.angle_to_deg(toward))
    }
}

/// Computes the vertical FOV (radians) required by `PerspectiveProjection::fov` so that
/// the horizontal FOV equals `horizontal_fov_deg` at `aspect_ratio = width / height`.
///
/// Formula: `vfov = 2 * atan(tan(hfov / 2) / aspect_ratio)`.
#[inline]
pub fn vertical_fov_from_horizontal_deg(horizontal_fov_deg: f32, aspect_ratio: f32) -> f32 {
    let safe_aspect = if aspect_ratio.is_finite() && aspect_ratio > 0.05 {
        aspect_ratio
    } else {
        DEFAULT_ASPECT_RATIO
    };
    let half_h_rad = (horizontal_fov_deg * 0.5).to_radians();
    2.0 * (half_h_rad.tan() / safe_aspect).atan()
}

/// Builds the 1st-person `Camera3d` transform at `y = 1.65m` aligned with `look_angle_deg`.
pub fn first_person_camera_transform(player_pos: SimVec2, look_angle_deg: f32) -> Transform {
    let eye = sim_to_world_3d(player_pos, PLAYER_EYE_HEIGHT_M);
    let yaw = look_quat_from_angle_deg(look_angle_deg);
    let pitch = Quat::from_rotation_x(FIRST_PERSON_GAZE_PITCH_RAD);
    Transform {
        translation: eye,
        rotation: yaw * pitch,
        scale: Vec3::ONE,
    }
}

/// Builds a tight over-the-shoulder 3rd-person tactical camera transform behind the player.
pub fn third_person_camera_transform(player_pos: SimVec2, look_angle_deg: f32) -> Transform {
    let forward = forward_dir_from_look_deg(look_angle_deg);
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let cam_pos = sim_to_world_3d(player_pos, 1.95) - forward * 1.7 + right * 0.28;
    let look_target = sim_to_world_3d(player_pos, 1.25) + forward * 1.6;
    Transform::from_translation(cam_pos).looking_at(look_target, Vec3::Y)
}

/// Builds a high-angle top-down 3D replay camera centered on `focus_pos`.
pub fn replay_topdown_camera_transform(focus_pos: SimVec2) -> Transform {
    let center = sim_to_world_3d(focus_pos, 0.0);
    // Slight offset on +Z so looking_at has a non-collinear up vector and clean 3D depth cues.
    let cam_pos = center + Vec3::new(0.0, 9.2, 2.6);
    Transform::from_translation(cam_pos).looking_at(center + Vec3::Y * 0.6, Vec3::NEG_Z)
}

/// Builds an angled 3rd-person stadium/orbit 3D replay camera centered on `focus_pos`.
pub fn replay_orbit_camera_transform(focus_pos: SimVec2, orbit_angle_rad: f32) -> Transform {
    let center = sim_to_world_3d(focus_pos, 0.85);
    let radius = 5.8;
    let offset = Vec3::new(
        orbit_angle_rad.cos() * radius,
        3.9,
        orbit_angle_rad.sin() * radius,
    );
    Transform::from_translation(center + offset).looking_at(center, Vec3::Y)
}

/// Builds a user-controlled free 3D replay camera transform from world `position`,
/// horizontal `yaw_rad`, and vertical `pitch_rad`.
pub fn replay_free_camera_transform(position: Vec3, yaw_rad: f32, pitch_rad: f32) -> Transform {
    let clamped_pitch = pitch_rad.clamp(-1.45, 1.45);
    let rotation = Quat::from_rotation_y(yaw_rad) * Quat::from_rotation_x(clamped_pitch);
    Transform {
        translation: position,
        rotation,
        scale: Vec3::ONE,
    }
}

/// Extracts `(yaw_rad, pitch_rad)` in `YXZ` Euler order from a camera `Transform`.
pub fn extract_yaw_pitch_from_transform(tf: &Transform) -> (f32, f32) {
    let (yaw, pitch, _roll) = tf.rotation.to_euler(bevy::math::EulerRot::YXZ);
    (yaw, pitch.clamp(-1.45, 1.45))
}
