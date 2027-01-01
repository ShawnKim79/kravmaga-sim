//! Virtua Fighter 1 (1993) style flat-shaded, multi-segment articulated humanoid models
//! and deterministic `EnemyState` -> color & pose mapping with smooth interpolation.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, FRAC_PI_8, PI, TAU};

use bevy::color::Color;
use bevy::math::{EulerRot, Quat};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use game_core::state::{
    CombatStyle, Enemy, EnemyProfile, EnemyRole, EnemyState, EnemyWeapon, EntityId,
    HitReactionKind, PlayerState, SkillTier,
};

/// Base world-Y height (meters) of the pelvis pivot when standing with `hip_offset_y = 0.0`.
pub const PELVIS_BASE_HEIGHT_M: f32 = 0.87;

pub const UPPER_ARM_LEN_M: f32 = 0.26;
pub const FOREARM_LEN_M: f32 = 0.24;
pub const FIST_TIP_OFFSET_Y: f32 = -FOREARM_LEN_M - 0.035;
pub const THIGH_LEN_M: f32 = 0.40;
pub const SHIN_LEN_M: f32 = 0.39;
pub const FOOT_HALF_HEIGHT_M: f32 = 0.040;
pub const FOOT_SOLE_OFFSET_Y: f32 = -0.070;

pub const HIP_PIVOT_X: f32 = 0.105;
pub const HIP_PIVOT_Y: f32 = -0.03;
pub const WAIST_PIVOT_Y: f32 = 0.11;
pub const HEAD_PIVOT_Y: f32 = 0.45;
pub const SHOULDER_PIVOT_X: f32 = 0.235;
pub const SHOULDER_PIVOT_Y: f32 = 0.40;

/// Core torso cylinder parameters in `EnemyTorsoJoint` local space `(center_y_min, center_y_max, z_offset, core_radius_m)`.
pub const TORSO_CORE_Y_MIN_M: f32 = 0.02;
pub const TORSO_CORE_Y_MAX_M: f32 = 0.44;
pub const TORSO_CORE_Z_OFFSET_M: f32 = -0.01;
pub const TORSO_CORE_RADIUS_M: f32 = 0.105;

/// Head collision sphere parameters in `EnemyHeadJoint` local space.
pub const HEAD_SPHERE_CENTER_LOCAL: Vec3 = Vec3::new(0.0, 0.195, -0.012);
pub const HEAD_SPHERE_RADIUS_M: f32 = 0.105;

/// Validates that an [`EnemyPoseSpec`] obeys human anatomical joint Range-of-Motion (ROM) limits.
///
/// Enforces:
/// - All angles and offsets are finite.
/// - Elbows (`left_elbow_pitch_rad`, `right_elbow_pitch_rad`): `[-0.05, 2.50]` rad (no backward hyperextension).
/// - Knees (`left_knee_pitch_rad`, `right_knee_pitch_rad`): `[-2.50, 0.05]` rad (no bird-knee forward hyperextension).
/// - Waist `(pitch, yaw, roll)` and head `(pitch, yaw, roll)` within realistic human spinal/cervical ranges.
/// - Hips `(pitch, yaw, roll)` within realistic martial-arts kick/lunge ranges.
/// - Shoulders `(pitch, yaw, roll)` and pelvis offsets/orientations within realistic standing or downed ranges.
pub fn validate_pose_biomechanics(
    name: &str,
    pose: &EnemyPoseSpec,
    is_downed: bool,
) -> Result<(), String> {
    let check_finite = |label: &str, v: f32| -> Result<(), String> {
        if !v.is_finite() {
            Err(format!("{name}: {label} is non-finite ({v})"))
        } else {
            Ok(())
        }
    };
    let check_range = |label: &str, v: f32, min: f32, max: f32| -> Result<(), String> {
        check_finite(label, v)?;
        if v < min || v > max {
            Err(format!(
                "{name}: {label} = {v:.3} rad/m out of anatomical ROM [{min:.3}, {max:.3}]"
            ))
        } else {
            Ok(())
        }
    };

    // Pelvis / whole-body posture bounds
    if is_downed {
        check_range("hip_offset_y (downed)", pose.hip_offset_y, -0.85, 0.25)?;
        check_range("lunge_offset_z (downed)", pose.lunge_offset_z, -0.85, 0.85)?;
        check_range("torso_pitch_rad (downed)", pose.torso_pitch_rad, -1.80, 1.80)?;
        check_range(
            "torso_yaw_rad (downed)",
            pose.torso_yaw_rad,
            -std::f32::consts::PI,
            std::f32::consts::PI,
        )?;
        check_range("torso_roll_rad (downed)", pose.torso_roll_rad, -1.60, 1.60)?;
    } else {
        check_range("hip_offset_y (standing)", pose.hip_offset_y, -0.45, 0.25)?;
        check_range("lunge_offset_z (standing)", pose.lunge_offset_z, -0.65, 0.65)?;
        check_range("torso_pitch_rad (standing)", pose.torso_pitch_rad, -0.75, 0.65)?;
        check_range("torso_yaw_rad (standing)", pose.torso_yaw_rad, -1.60, 1.60)?;
        check_range("torso_roll_rad (standing)", pose.torso_roll_rad, -0.60, 0.60)?;
    }

    // Waist (thoracolumbar spine relative to pelvis)
    check_range("waist_pitch", pose.waist_euler[0], -0.65, 0.45)?;
    check_range("waist_yaw", pose.waist_euler[1], -0.85, 0.85)?;
    check_range("waist_roll", pose.waist_euler[2], -0.45, 0.45)?;

    // Head (cervical spine relative to upper torso)
    check_range("head_pitch", pose.head_euler[0], -0.75, 0.75)?;
    check_range("head_yaw", pose.head_euler[1], -1.25, 1.25)?;
    check_range("head_roll", pose.head_euler[2], -0.55, 0.55)?;

    // Shoulders
    for (side, arm) in [("left", pose.left_arm_euler), ("right", pose.right_arm_euler)] {
        check_range(&format!("{side}_arm_pitch"), arm[0], -1.05, 3.15)?;
        check_range(&format!("{side}_arm_yaw"), arm[1], -1.60, 1.60)?;
        check_range(&format!("{side}_arm_roll"), arm[2], -2.60, 2.60)?;
    }

    // Elbows: flexion only (no backward hyperextension)
    check_range("left_elbow_pitch_rad", pose.left_elbow_pitch_rad, -0.05, 2.50)?;
    check_range("right_elbow_pitch_rad", pose.right_elbow_pitch_rad, -0.05, 2.50)?;

    // Hips: martial-arts kick/lunge range (roll abduction outward vs limited adduction inward)
    check_range("left_hip_pitch", pose.left_hip_euler[0], -0.85, 2.10)?;
    check_range("left_hip_yaw", pose.left_hip_euler[1], -0.85, 0.85)?;
    check_range("left_hip_roll", pose.left_hip_euler[2], -1.35, 0.45)?;

    check_range("right_hip_pitch", pose.right_hip_euler[0], -0.85, 2.10)?;
    check_range("right_hip_yaw", pose.right_hip_euler[1], -0.85, 0.85)?;
    check_range("right_hip_roll", pose.right_hip_euler[2], -0.45, 1.35)?;

    // Knees: backward flexion only (no bird-knee forward hyperextension)
    check_range("left_knee_pitch_rad", pose.left_knee_pitch_rad, -2.50, 0.05)?;
    check_range("right_knee_pitch_rad", pose.right_knee_pitch_rad, -2.50, 0.05)?;

    Ok(())
}

/// Measured world-space kinematic metrics from Bevy `GlobalTransform` forward kinematics on a VF1 rig.
#[derive(Debug, Clone, Copy)]
pub struct RigKinematicsMetrics {
    pub lowest_foot_y: f32,
    pub left_ankle_y: f32,
    pub right_ankle_y: f32,
    pub left_fist_world: Vec3,
    pub right_fist_world: Vec3,
    pub min_torso_clearance_m: f32,
    pub min_head_clearance_m: f32,
}

/// Evaluates world-space foot grounding and fist-to-torso/head self-clipping from real Bevy
/// `GlobalTransform` matrices computed for a spawned VF1 rig.
#[allow(clippy::too_many_arguments)]
pub fn validate_rig_global_transforms(
    name: &str,
    torso_gtf: &GlobalTransform,
    head_gtf: &GlobalTransform,
    left_elbow_gtf: &GlobalTransform,
    right_elbow_gtf: &GlobalTransform,
    left_knee_gtf: &GlobalTransform,
    right_knee_gtf: &GlobalTransform,
    check_grounding: bool,
) -> Result<RigKinematicsMetrics, String> {
    let left_ankle_world = left_knee_gtf.transform_point(Vec3::new(0.0, -SHIN_LEN_M, 0.0));
    let right_ankle_world = right_knee_gtf.transform_point(Vec3::new(0.0, -SHIN_LEN_M, 0.0));
    let lowest_foot_y = left_ankle_world.y.min(right_ankle_world.y) + FOOT_SOLE_OFFSET_Y;

    if check_grounding && !(lowest_foot_y >= -0.055 && lowest_foot_y <= 0.14) {
        return Err(format!(
            "{name}: standing foot grounding violation: lowest_foot_y={lowest_foot_y:.4}m \
             (left_ankle_y={:.4}m, right_ankle_y={:.4}m), expected [-0.055, 0.14]m",
            left_ankle_world.y, right_ankle_world.y
        ));
    }

    let left_fist_world = left_elbow_gtf.transform_point(Vec3::new(0.0, FIST_TIP_OFFSET_Y, 0.0));
    let right_fist_world = right_elbow_gtf.transform_point(Vec3::new(0.0, FIST_TIP_OFFSET_Y, 0.0));
    let fist_separation = (left_fist_world - right_fist_world).length();
    if fist_separation < 0.08 {
        return Err(format!(
            "{name}: left and right fists collide/overlap: separation={fist_separation:.3}m < 0.080m"
        ));
    }

    let torso_inv = torso_gtf.affine().inverse();
    let head_inv = head_gtf.affine().inverse();

    let mut min_torso_clearance_m = f32::INFINITY;
    let mut min_head_clearance_m = f32::INFINITY;

    for (side, fist_world) in [("left", left_fist_world), ("right", right_fist_world)] {
        let p_torso = torso_inv.transform_point3(fist_world);
        let dx = p_torso.x;
        let dz = p_torso.z - TORSO_CORE_Z_OFFSET_M;
        let radial = (dx * dx + dz * dz).sqrt();
        let dy_outside = if p_torso.y < TORSO_CORE_Y_MIN_M {
            TORSO_CORE_Y_MIN_M - p_torso.y
        } else if p_torso.y > TORSO_CORE_Y_MAX_M {
            p_torso.y - TORSO_CORE_Y_MAX_M
        } else {
            0.0
        };
        let torso_clearance = if dy_outside > 0.0 {
            let dr = (radial - TORSO_CORE_RADIUS_M).max(0.0);
            (dr * dr + dy_outside * dy_outside).sqrt()
        } else {
            radial - TORSO_CORE_RADIUS_M
        };
        min_torso_clearance_m = min_torso_clearance_m.min(torso_clearance);

        if p_torso.y >= TORSO_CORE_Y_MIN_M
            && p_torso.y <= TORSO_CORE_Y_MAX_M
            && radial < TORSO_CORE_RADIUS_M
        {
            return Err(format!(
                "{name}: {side} fist penetrates torso core cylinder: \
                 local=({:.3}, {:.3}, {:.3}), radial={radial:.3}m < core_r={TORSO_CORE_RADIUS_M:.3}m",
                p_torso.x, p_torso.y, p_torso.z
            ));
        }

        let p_head = head_inv.transform_point3(fist_world);
        let head_dist = (p_head - HEAD_SPHERE_CENTER_LOCAL).length();
        let head_clearance = head_dist - HEAD_SPHERE_RADIUS_M;
        min_head_clearance_m = min_head_clearance_m.min(head_clearance);

        if head_dist < HEAD_SPHERE_RADIUS_M {
            return Err(format!(
                "{name}: {side} fist penetrates head sphere: \
                 local=({:.3}, {:.3}, {:.3}), dist={head_dist:.3}m < head_r={HEAD_SPHERE_RADIUS_M:.3}m",
                p_head.x, p_head.y, p_head.z
            ));
        }
    }

    Ok(RigKinematicsMetrics {
        lowest_foot_y,
        left_ankle_y: left_ankle_world.y,
        right_ankle_y: right_ankle_world.y,
        left_fist_world,
        right_fist_world,
        min_torso_clearance_m,
        min_head_clearance_m,
    })
}

/// Target joint angles and offsets for an articulated humanoid rig.
///
/// Rotation sign conventions (relative to local `-Z` forward toward the opponent, `+Y` up):
/// - `torso_pitch_rad < 0.0`: leans forward toward the opponent (`-Z`).
/// - `torso_pitch_rad > 0.0`: leans/falls backward (`+Z`).
/// - `arm_pitch_rad = 0.0`: upper arm hangs straight down (`-Y`); `+1.57`: reaches straight forward (`-Z`).
/// - `elbow_pitch_rad >= 0.0`: bends forearm forward/upward (`+X` rotation on `-Y` forearm).
/// - `hip_euler[0] > 0.0`: swings thigh forward (`-Z`); `< 0.0`: extends thigh backward (`+Z`).
/// - `knee_pitch_rad <= 0.0`: bends shin backward (`-X` rotation on `-Y` shin).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyPoseSpec {
    /// Vertical offset (meters) applied to the pelvis pivot (`PELVIS_BASE_HEIGHT_M + hip_offset_y`).
    pub hip_offset_y: f32,
    /// Forward/backward offset along local `Z` (`negative` = lunging forward toward opponent).
    pub lunge_offset_z: f32,
    /// Pelvis/whole-body pitch around local `+X` (radians).
    pub torso_pitch_rad: f32,
    /// Pelvis/whole-body yaw twist around local `+Y` (radians).
    pub torso_yaw_rad: f32,
    /// Pelvis/whole-body roll tilt around local `+Z` (radians).
    pub torso_roll_rad: f32,
    /// Upper torso / waist Euler `(pitch_x, yaw_y, roll_z)` relative to pelvis (radians).
    pub waist_euler: [f32; 3],
    /// Head/neck Euler `(pitch_x, yaw_y, roll_z)` relative to upper torso (radians).
    pub head_euler: [f32; 3],
    /// Left shoulder Euler `(pitch_x, yaw_y, roll_z)` in radians.
    pub left_arm_euler: [f32; 3],
    /// Right shoulder Euler `(pitch_x, yaw_y, roll_z)` in radians.
    pub right_arm_euler: [f32; 3],
    /// Left elbow flexion pitch around `+X` in radians (`>= 0.0` folds forearm upward/forward).
    pub left_elbow_pitch_rad: f32,
    /// Right elbow flexion pitch around `+X` in radians (`>= 0.0` folds forearm upward/forward).
    pub right_elbow_pitch_rad: f32,
    /// Left hip Euler `(pitch_x, yaw_y, roll_z)` relative to pelvis in radians.
    pub left_hip_euler: [f32; 3],
    /// Right hip Euler `(pitch_x, yaw_y, roll_z)` relative to pelvis in radians.
    pub right_hip_euler: [f32; 3],
    /// Left knee flexion pitch around `+X` in radians (`<= 0.0` bends shin backward).
    pub left_knee_pitch_rad: f32,
    /// Right knee flexion pitch around `+X` in radians (`<= 0.0` bends shin backward).
    pub right_knee_pitch_rad: f32,
}

impl EnemyPoseSpec {
    /// Linearly interpolates all joint angles and offsets by `t` in `[0.0, 1.0]`.
    pub fn lerp(self, target: Self, t: f32) -> Self {
        let a = t.clamp(0.0, 1.0);
        let lerp_f = |x: f32, y: f32| x + (y - x) * a;
        let lerp_arr = |u: [f32; 3], v: [f32; 3]| {
            [
                lerp_f(u[0], v[0]),
                lerp_f(u[1], v[1]),
                lerp_f(u[2], v[2]),
            ]
        };
        Self {
            hip_offset_y: lerp_f(self.hip_offset_y, target.hip_offset_y),
            lunge_offset_z: lerp_f(self.lunge_offset_z, target.lunge_offset_z),
            torso_pitch_rad: lerp_f(self.torso_pitch_rad, target.torso_pitch_rad),
            torso_yaw_rad: lerp_f(self.torso_yaw_rad, target.torso_yaw_rad),
            torso_roll_rad: lerp_f(self.torso_roll_rad, target.torso_roll_rad),
            waist_euler: lerp_arr(self.waist_euler, target.waist_euler),
            head_euler: lerp_arr(self.head_euler, target.head_euler),
            left_arm_euler: lerp_arr(self.left_arm_euler, target.left_arm_euler),
            right_arm_euler: lerp_arr(self.right_arm_euler, target.right_arm_euler),
            left_elbow_pitch_rad: lerp_f(self.left_elbow_pitch_rad, target.left_elbow_pitch_rad),
            right_elbow_pitch_rad: lerp_f(self.right_elbow_pitch_rad, target.right_elbow_pitch_rad),
            left_hip_euler: lerp_arr(self.left_hip_euler, target.left_hip_euler),
            right_hip_euler: lerp_arr(self.right_hip_euler, target.right_hip_euler),
            left_knee_pitch_rad: lerp_f(self.left_knee_pitch_rad, target.left_knee_pitch_rad),
            right_knee_pitch_rad: lerp_f(self.right_knee_pitch_rad, target.right_knee_pitch_rad),
        }
    }

    #[inline]
    fn quat_from_pitch_yaw_roll(e: [f32; 3]) -> Quat {
        Quat::from_euler(EulerRot::YXZ, e[1], e[0], e[2])
    }

    pub fn pivot_translation(&self) -> Vec3 {
        Vec3::new(0.0, PELVIS_BASE_HEIGHT_M + self.hip_offset_y, self.lunge_offset_z)
    }

    pub fn pivot_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll([
            self.torso_pitch_rad,
            self.torso_yaw_rad,
            self.torso_roll_rad,
        ])
    }

    pub fn waist_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.waist_euler)
    }

    pub fn head_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.head_euler)
    }

    pub fn left_arm_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.left_arm_euler)
    }

    pub fn right_arm_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.right_arm_euler)
    }

    pub fn left_elbow_rotation(&self) -> Quat {
        Quat::from_rotation_x(self.left_elbow_pitch_rad)
    }

    pub fn right_elbow_rotation(&self) -> Quat {
        Quat::from_rotation_x(self.right_elbow_pitch_rad)
    }

    pub fn left_hip_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.left_hip_euler)
    }

    pub fn right_hip_rotation(&self) -> Quat {
        Self::quat_from_pitch_yaw_roll(self.right_hip_euler)
    }

    pub fn left_knee_rotation(&self) -> Quat {
        Quat::from_rotation_x(self.left_knee_pitch_rad)
    }

    pub fn right_knee_rotation(&self) -> Quat {
        Quat::from_rotation_x(self.right_knee_pitch_rad)
    }

    #[inline]
    fn compute_ankle_pitch_rad(torso_pitch: f32, hip_pitch: f32, knee_pitch: f32) -> f32 {
        // Downed poses: keep ankles relaxed rather than twisting vertically into the mat
        if torso_pitch.abs() > 0.95 {
            return 0.0;
        }
        // High kicking leg: neutral/slight dorsiflexion so boot sole/instep aligns with kick arc
        if hip_pitch > 0.95 && knee_pitch > -0.60 {
            return 0.15;
        }
        // Standing/planted leg: counter-rotate sagittal shin pitch within human ankle ROM so boot sole stays level
        let shin_pitch = torso_pitch + hip_pitch + knee_pitch;
        (-shin_pitch).clamp(-0.68, 0.68)
    }

    pub fn left_ankle_rotation(&self) -> Quat {
        Quat::from_rotation_x(Self::compute_ankle_pitch_rad(
            self.torso_pitch_rad,
            self.left_hip_euler[0],
            self.left_knee_pitch_rad,
        ))
    }

    pub fn right_ankle_rotation(&self) -> Quat {
        Quat::from_rotation_x(Self::compute_ankle_pitch_rad(
            self.torso_pitch_rad,
            self.right_hip_euler[0],
            self.right_knee_pitch_rad,
        ))
    }
}

/// Complete visual specification (canonical label, sRGB color, linear emissive glow, and 3D pose)
/// for a given [`EnemyState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyVisualSpec {
    pub state_code: &'static str,
    pub base_srgb: [f32; 3],
    pub emissive_linear: [f32; 3],
    pub pose: EnemyPoseSpec,
}

impl EnemyVisualSpec {
    pub fn base_color(&self) -> Color {
        Color::srgb(self.base_srgb[0], self.base_srgb[1], self.base_srgb[2])
    }
}

/// Maps any [`EnemyState`] variant to its distinct 3D color, emissive highlight, and articulated pose.
pub fn pose_and_style_for_enemy_state(state: &EnemyState) -> EnemyVisualSpec {
    pose_and_style_for_state_label(enemy_state_pose_code(state))
}

/// Maps an [`EnemyState`] and [`EnemyProfile`] (`CombatStyle`, `SkillTier`, `EnemyWeapon`)
/// to its articulated 3D pose while preserving canonical state colors and labels.
pub fn pose_and_style_for_enemy_profile_state(
    state: &EnemyState,
    profile: EnemyProfile,
) -> EnemyVisualSpec {
    pose_and_style_for_profile_state_label(enemy_state_pose_code(state), profile)
}

fn enemy_state_pose_code(state: &EnemyState) -> &'static str {
    match state {
        EnemyState::Stalk => "STALK",
        EnemyState::Advance { .. } => "ADVANCE",
        EnemyState::Guard { .. } => "GUARD",
        EnemyState::Telegraph { .. } => "TELEGRAPH",
        EnemyState::Strike { .. } => "STRIKE",
        EnemyState::Grapple { .. } => "GRAPPLE",
        EnemyState::Recover { .. } => "RECOVER",
        EnemyState::Stagger { reaction, .. } => match reaction {
            HitReactionKind::SnapBack => "STAGGER_SNAP_BACK",
            HitReactionKind::DoubleOver => "STAGGER_DOUBLE_OVER",
            HitReactionKind::GroinClutch => "STAGGER_GROIN_CLUTCH",
            HitReactionKind::Knockback => "STAGGER_KNOCKBACK",
            HitReactionKind::GuardFlinch => "STAGGER_GUARD_FLINCH",
        },
        EnemyState::Knockdown { .. } => "KNOCKDOWN",
        EnemyState::Blocked => "BLOCKED",
        EnemyState::Neutralized => "NEUTRALIZED",
    }
}

/// Maps a canonical state label and [`EnemyProfile`] (used by both live and 3D replay)
/// to a style-, skill-, and weapon-differentiated VF1 pose while keeping canonical state colors.
pub fn pose_and_style_for_profile_state_label(
    label: &str,
    profile: EnemyProfile,
) -> EnemyVisualSpec {
    let mut spec = pose_and_style_for_state_label(label);
    if !matches!(
        spec.state_code,
        "STALK" | "ADVANCE" | "GUARD" | "TELEGRAPH" | "STRIKE" | "GRAPPLE" | "RECOVER"
    ) {
        return spec;
    }

    let style_pose = style_pose_for_state_label(spec.state_code, profile.style)
        .unwrap_or(spec.pose);
    let armed_pose = if profile.weapon.is_armed() {
        weapon_pose_for_state_label(spec.state_code, profile.weapon).unwrap_or(style_pose)
    } else {
        style_pose
    };
    let ready_ref = if profile.weapon.is_armed() {
        weapon_pose_for_state_label("STALK", profile.weapon).unwrap_or(armed_pose)
    } else {
        style_pose_for_state_label("STALK", profile.style).unwrap_or(armed_pose)
    };
    spec.pose = apply_skill_tier_modulation(
        armed_pose,
        ready_ref,
        spec.state_code,
        profile.skill,
        profile.weapon,
    );
    spec
}

/// Returns a distinct, biomechanically validated standing pose for each [`CombatStyle`].
fn style_pose_for_state_label(state_code: &str, style: CombatStyle) -> Option<EnemyPoseSpec> {
    match style {
        CombatStyle::Thug => match state_code {
            // Loose, squared-off street brawler stance: lower wide fists, slightly raised chin
            "STALK" => Some(EnemyPoseSpec {
                hip_offset_y: 0.0,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.04,
                torso_yaw_rad: 0.18,
                torso_roll_rad: 0.02,
                waist_euler: [-0.02, 0.10, 0.02],
                head_euler: [0.06, -0.26, -0.02],
                left_arm_euler: [0.74, -0.18, 0.20],
                right_arm_euler: [0.64, 0.20, -0.20],
                left_elbow_pitch_rad: 1.24,
                right_elbow_pitch_rad: 1.36,
                left_hip_euler: [0.46, -0.14, -0.10],
                right_hip_euler: [-0.24, 0.16, 0.12],
                left_knee_pitch_rad: -0.64,
                right_knee_pitch_rad: -0.34,
            }),
            // Sloppy, wide-elbowed street guard (still clearly elevated above Stalk)
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.01,
                lunge_offset_z: 0.05,
                torso_pitch_rad: -0.04,
                torso_yaw_rad: 0.06,
                torso_roll_rad: -0.04,
                waist_euler: [-0.04, 0.04, -0.02],
                head_euler: [0.10, -0.08, 0.03],
                left_arm_euler: [1.48, -0.16, 0.24],
                right_arm_euler: [1.34, 0.18, -0.24],
                left_elbow_pitch_rad: 1.38,
                right_elbow_pitch_rad: 1.46,
                left_hip_euler: [0.46, -0.10, -0.12],
                right_hip_euler: [-0.10, 0.10, 0.12],
                left_knee_pitch_rad: -0.66,
                right_knee_pitch_rad: -0.50,
            }),
            _ => None,
        },
        CombatStyle::Boxer => match state_code {
            // Strongly bladed boxing stance: chin tucked behind lead shoulder, tight high rear hand
            "STALK" => Some(EnemyPoseSpec {
                hip_offset_y: -0.02,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.12,
                torso_yaw_rad: 0.44,
                torso_roll_rad: -0.04,
                waist_euler: [-0.08, 0.20, -0.02],
                head_euler: [-0.14, -0.56, 0.06],
                left_arm_euler: [1.26, -0.24, 0.22],
                right_arm_euler: [1.54, 0.36, -0.30],
                left_elbow_pitch_rad: 1.48,
                right_elbow_pitch_rad: 1.88,
                left_hip_euler: [0.46, -0.18, -0.10],
                right_hip_euler: [-0.24, 0.18, 0.12],
                left_knee_pitch_rad: -0.62,
                right_knee_pitch_rad: -0.44,
            }),
            "ADVANCE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: -0.10,
                torso_pitch_rad: -0.18,
                torso_yaw_rad: 0.38,
                torso_roll_rad: -0.03,
                waist_euler: [-0.08, 0.16, -0.02],
                head_euler: [-0.10, -0.48, 0.04],
                left_arm_euler: [1.34, -0.26, 0.24],
                right_arm_euler: [1.56, 0.36, -0.30],
                left_elbow_pitch_rad: 1.54,
                right_elbow_pitch_rad: 1.86,
                left_hip_euler: [0.64, -0.14, -0.10],
                right_hip_euler: [-0.18, 0.14, 0.10],
                left_knee_pitch_rad: -0.78,
                right_knee_pitch_rad: -0.44,
            }),
            // Ultra-tight Peek-a-Boo / High Boxing Shell: elbows tucked over ribs, fists tight by cheekbones, chin buried
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.20,
                torso_yaw_rad: 0.36,
                torso_roll_rad: -0.04,
                waist_euler: [-0.12, 0.16, -0.02],
                head_euler: [-0.14, -0.46, 0.04],
                left_arm_euler: [1.22, -0.28, 0.18],
                right_arm_euler: [1.26, 0.30, -0.18],
                left_elbow_pitch_rad: 2.02,
                right_elbow_pitch_rad: 2.06,
                left_hip_euler: [0.58, -0.16, -0.10],
                right_hip_euler: [-0.14, 0.16, 0.10],
                left_knee_pitch_rad: -0.82,
                right_knee_pitch_rad: -0.66,
            }),
            // Compact boxing slip-and-load counter coil (minimal tell, tight rear fist)
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: 0.02,
                torso_pitch_rad: -0.08,
                torso_yaw_rad: -0.24,
                torso_roll_rad: 0.12,
                waist_euler: [-0.04, -0.20, 0.08],
                head_euler: [0.06, 0.40, -0.14],
                left_arm_euler: [1.46, -0.28, 0.24],
                right_arm_euler: [1.02, 0.40, -0.32],
                left_elbow_pitch_rad: 1.46,
                right_elbow_pitch_rad: 1.84,
                left_hip_euler: [0.54, -0.14, -0.10],
                right_hip_euler: [-0.26, 0.16, 0.12],
                left_knee_pitch_rad: -0.74,
                right_knee_pitch_rad: -0.76,
            }),
            // Crisp straight boxing cross: sharp hip/shoulder snap, lead fist glued to cheek
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: -0.30,
                torso_pitch_rad: -0.20,
                torso_yaw_rad: 0.56,
                torso_roll_rad: 0.08,
                waist_euler: [-0.08, 0.46, 0.06],
                head_euler: [0.16, -0.84, -0.08],
                left_arm_euler: [1.66, -0.36, 0.30],
                right_arm_euler: [1.82, -0.16, -0.20],
                left_elbow_pitch_rad: 1.86,
                right_elbow_pitch_rad: 0.08,
                left_hip_euler: [0.84, -0.18, -0.10],
                right_hip_euler: [-0.26, 0.16, 0.10],
                left_knee_pitch_rad: -0.84,
                right_knee_pitch_rad: -0.26,
            }),
            "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.03,
                lunge_offset_z: -0.04,
                torso_pitch_rad: -0.12,
                torso_yaw_rad: 0.34,
                torso_roll_rad: 0.0,
                waist_euler: [-0.06, 0.16, 0.0],
                head_euler: [-0.08, -0.44, 0.0],
                left_arm_euler: [1.34, -0.26, 0.24],
                right_arm_euler: [1.46, 0.34, -0.28],
                left_elbow_pitch_rad: 1.56,
                right_elbow_pitch_rad: 1.78,
                left_hip_euler: [0.52, -0.14, -0.10],
                right_hip_euler: [-0.20, 0.14, 0.10],
                left_knee_pitch_rad: -0.70,
                right_knee_pitch_rad: -0.48,
            }),
            _ => None,
        },
        CombatStyle::Kickboxer => match state_code {
            // Tall upright Muay Thai / kickboxing stance with high long-guard hands
            "STALK" => Some(EnemyPoseSpec {
                hip_offset_y: 0.02,
                lunge_offset_z: 0.0,
                torso_pitch_rad: 0.02,
                torso_yaw_rad: 0.16,
                torso_roll_rad: 0.0,
                waist_euler: [0.02, 0.08, 0.0],
                head_euler: [-0.04, -0.22, 0.0],
                left_arm_euler: [1.56, -0.22, 0.18],
                right_arm_euler: [1.46, 0.24, -0.20],
                left_elbow_pitch_rad: 1.18,
                right_elbow_pitch_rad: 1.38,
                left_hip_euler: [0.32, -0.12, -0.08],
                right_hip_euler: [-0.12, 0.12, 0.08],
                left_knee_pitch_rad: -0.36,
                right_knee_pitch_rad: -0.22,
            }),
            "ADVANCE" => Some(EnemyPoseSpec {
                hip_offset_y: 0.01,
                lunge_offset_z: -0.10,
                torso_pitch_rad: -0.04,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.02, 0.06, 0.0],
                head_euler: [0.04, -0.18, 0.0],
                left_arm_euler: [1.58, -0.22, 0.18],
                right_arm_euler: [1.48, 0.24, -0.20],
                left_elbow_pitch_rad: 1.24,
                right_elbow_pitch_rad: 1.42,
                left_hip_euler: [0.48, -0.10, -0.08],
                right_hip_euler: [-0.14, 0.12, 0.08],
                left_knee_pitch_rad: -0.54,
                right_knee_pitch_rad: -0.26,
            }),
            // Muay Thai Shin-Check Guard: lead knee raised high & angled outward to check kicks while rear leg stays firmly planted
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: 0.02,
                lunge_offset_z: 0.02,
                torso_pitch_rad: 0.04,
                torso_yaw_rad: 0.16,
                torso_roll_rad: 0.06,
                waist_euler: [0.02, 0.08, 0.04],
                head_euler: [-0.06, -0.20, -0.06],
                left_arm_euler: [1.62, -0.22, 0.18],
                right_arm_euler: [1.56, 0.26, -0.22],
                left_elbow_pitch_rad: 1.28,
                right_elbow_pitch_rad: 1.54,
                left_hip_euler: [1.46, -0.26, -0.44],
                right_hip_euler: [-0.08, 0.10, 0.06],
                left_knee_pitch_rad: -1.64,
                right_knee_pitch_rad: -0.16,
            }),
            // Coiled kick chamber: rear right knee lifted high before whipping kick
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: 0.01,
                lunge_offset_z: 0.02,
                torso_pitch_rad: 0.18,
                torso_yaw_rad: -0.22,
                torso_roll_rad: -0.10,
                waist_euler: [0.10, -0.14, -0.06],
                head_euler: [-0.22, 0.32, 0.08],
                left_arm_euler: [1.54, -0.28, 0.24],
                right_arm_euler: [1.10, 0.32, -0.22],
                left_elbow_pitch_rad: 1.44,
                right_elbow_pitch_rad: 1.32,
                left_hip_euler: [-0.14, -0.08, -0.06],
                right_hip_euler: [1.46, 0.10, 0.24],
                left_knee_pitch_rad: -0.18,
                right_knee_pitch_rad: -1.68,
            }),
            // Explosive Muay Thai roundhouse / mid-high kick with right-arm counter-swing
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: 0.0,
                lunge_offset_z: -0.20,
                torso_pitch_rad: 0.28,
                torso_yaw_rad: -0.36,
                torso_roll_rad: -0.22,
                waist_euler: [0.18, -0.22, -0.12],
                head_euler: [-0.34, 0.48, 0.18],
                left_arm_euler: [1.42, -0.30, 0.26],
                right_arm_euler: [0.18, 0.42, 0.62],
                left_elbow_pitch_rad: 1.56,
                right_elbow_pitch_rad: 0.34,
                left_hip_euler: [-0.22, -0.14, -0.08],
                right_hip_euler: [1.58, 0.14, 0.38],
                left_knee_pitch_rad: -0.16,
                right_knee_pitch_rad: -0.18,
            }),
            "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: 0.01,
                lunge_offset_z: -0.03,
                torso_pitch_rad: -0.02,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                waist_euler: [0.0, 0.08, 0.0],
                head_euler: [0.0, -0.20, 0.0],
                left_arm_euler: [1.44, -0.22, 0.18],
                right_arm_euler: [1.34, 0.24, -0.20],
                left_elbow_pitch_rad: 1.24,
                right_elbow_pitch_rad: 1.40,
                left_hip_euler: [0.34, -0.10, -0.08],
                right_hip_euler: [-0.14, 0.12, 0.08],
                left_knee_pitch_rad: -0.44,
                right_knee_pitch_rad: -0.26,
            }),
            _ => None,
        },
        CombatStyle::Grappler => match state_code {
            // Deep wrestling/judo level-change crouch with forward collar-tie hunting hands
            "STALK" => Some(EnemyPoseSpec {
                hip_offset_y: -0.13,
                lunge_offset_z: -0.04,
                torso_pitch_rad: -0.34,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.14, 0.08, 0.0],
                head_euler: [0.36, -0.18, 0.0],
                left_arm_euler: [1.14, -0.28, -0.10],
                right_arm_euler: [1.06, 0.28, 0.10],
                left_elbow_pitch_rad: 0.96,
                right_elbow_pitch_rad: 1.02,
                left_hip_euler: [0.98, -0.14, -0.14],
                right_hip_euler: [0.64, 0.16, 0.16],
                left_knee_pitch_rad: -1.16,
                right_knee_pitch_rad: -1.04,
            }),
            "ADVANCE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.15,
                lunge_offset_z: -0.14,
                torso_pitch_rad: -0.38,
                torso_yaw_rad: 0.10,
                torso_roll_rad: 0.0,
                waist_euler: [-0.14, 0.06, 0.0],
                head_euler: [0.38, -0.14, 0.0],
                left_arm_euler: [1.22, -0.30, -0.14],
                right_arm_euler: [1.16, 0.30, 0.14],
                left_elbow_pitch_rad: 0.88,
                right_elbow_pitch_rad: 0.92,
                left_hip_euler: [1.08, -0.14, -0.14],
                right_hip_euler: [0.62, 0.16, 0.16],
                left_knee_pitch_rad: -1.24,
                right_knee_pitch_rad: -1.04,
            }),
            // Low sprawl-ready / tight-elbow pummeling defense denying underhooks
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.15,
                lunge_offset_z: 0.08,
                torso_pitch_rad: -0.38,
                torso_yaw_rad: 0.04,
                torso_roll_rad: 0.0,
                waist_euler: [-0.12, 0.02, 0.0],
                head_euler: [0.38, -0.04, 0.0],
                left_arm_euler: [1.32, -0.24, 0.18],
                right_arm_euler: [1.32, 0.24, -0.18],
                left_elbow_pitch_rad: 1.48,
                right_elbow_pitch_rad: 1.48,
                left_hip_euler: [1.06, -0.14, -0.16],
                right_hip_euler: [0.72, 0.16, 0.18],
                left_knee_pitch_rad: -1.24,
                right_knee_pitch_rad: -1.12,
            }),
            // Deep level-change shoot coil loaded to wrap legs/hips
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.18,
                lunge_offset_z: -0.08,
                torso_pitch_rad: -0.42,
                torso_yaw_rad: -0.10,
                torso_roll_rad: 0.0,
                waist_euler: [-0.16, -0.06, 0.0],
                head_euler: [0.44, 0.14, 0.0],
                left_arm_euler: [0.96, -0.40, -0.36],
                right_arm_euler: [0.92, 0.40, 0.36],
                left_elbow_pitch_rad: 0.84,
                right_elbow_pitch_rad: 0.88,
                left_hip_euler: [1.14, -0.14, -0.16],
                right_hip_euler: [0.80, 0.16, 0.18],
                left_knee_pitch_rad: -1.32,
                right_knee_pitch_rad: -1.22,
            }),
            // Explosive double-leg / clinch drive lunge
            "STRIKE" | "GRAPPLE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.15,
                lunge_offset_z: -0.34,
                torso_pitch_rad: -0.40,
                torso_yaw_rad: 0.18,
                torso_roll_rad: 0.04,
                waist_euler: [-0.14, 0.14, 0.02],
                head_euler: [0.42, -0.26, -0.04],
                left_arm_euler: [1.56, -0.34, -0.22],
                right_arm_euler: [1.62, 0.34, 0.22],
                left_elbow_pitch_rad: 0.68,
                right_elbow_pitch_rad: 0.62,
                left_hip_euler: [1.12, -0.14, -0.14],
                right_hip_euler: [0.68, 0.14, 0.14],
                left_knee_pitch_rad: -1.24,
                right_knee_pitch_rad: -1.04,
            }),
            "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.12,
                lunge_offset_z: -0.02,
                torso_pitch_rad: -0.30,
                torso_yaw_rad: 0.10,
                torso_roll_rad: 0.0,
                waist_euler: [-0.12, 0.06, 0.0],
                head_euler: [0.30, -0.14, 0.0],
                left_arm_euler: [1.10, -0.26, -0.06],
                right_arm_euler: [1.04, 0.26, 0.06],
                left_elbow_pitch_rad: 1.08,
                right_elbow_pitch_rad: 1.12,
                left_hip_euler: [0.94, -0.14, -0.14],
                right_hip_euler: [0.60, 0.16, 0.16],
                left_knee_pitch_rad: -1.12,
                right_knee_pitch_rad: -1.00,
            }),
            _ => None,
        },
        CombatStyle::Mixed => match state_code {
            // Balanced MMA orthodox stance: athletic mid-low base, probing lead hand, tight rear hand
            "STALK" => Some(EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.16,
                torso_yaw_rad: 0.28,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, 0.14, 0.0],
                head_euler: [0.16, -0.36, 0.0],
                left_arm_euler: [1.34, -0.20, 0.16],
                right_arm_euler: [1.36, 0.30, -0.24],
                left_elbow_pitch_rad: 1.18,
                right_elbow_pitch_rad: 1.66,
                left_hip_euler: [0.62, -0.14, -0.12],
                right_hip_euler: [-0.12, 0.14, 0.12],
                left_knee_pitch_rad: -0.82,
                right_knee_pitch_rad: -0.56,
            }),
            "ADVANCE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.07,
                lunge_offset_z: -0.12,
                torso_pitch_rad: -0.22,
                torso_yaw_rad: 0.24,
                torso_roll_rad: 0.0,
                waist_euler: [-0.10, 0.12, 0.0],
                head_euler: [0.22, -0.30, 0.0],
                left_arm_euler: [1.42, -0.22, 0.18],
                right_arm_euler: [1.42, 0.32, -0.26],
                left_elbow_pitch_rad: 1.24,
                right_elbow_pitch_rad: 1.68,
                left_hip_euler: [0.76, -0.14, -0.12],
                right_hip_euler: [-0.14, 0.14, 0.12],
                left_knee_pitch_rad: -0.92,
                right_knee_pitch_rad: -0.52,
            }),
            // Hybrid MMA guard: extended lead distance-management frame + tight rear jaw guard + sprawl-ready hips
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.07,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.18,
                torso_yaw_rad: 0.28,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, 0.12, 0.0],
                head_euler: [0.16, -0.34, 0.0],
                left_arm_euler: [1.38, -0.18, 0.14],
                right_arm_euler: [1.28, 0.28, -0.22],
                left_elbow_pitch_rad: 0.98,
                right_elbow_pitch_rad: 1.92,
                left_hip_euler: [0.68, -0.14, -0.12],
                right_hip_euler: [-0.08, 0.14, 0.12],
                left_knee_pitch_rad: -0.88,
                right_knee_pitch_rad: -0.66,
            }),
            // Compact athletic MMA feint/overhand load
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.07,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.12,
                torso_yaw_rad: -0.30,
                torso_roll_rad: -0.06,
                waist_euler: [-0.04, -0.22, -0.04],
                head_euler: [0.12, 0.44, 0.06],
                left_arm_euler: [1.46, -0.24, 0.20],
                right_arm_euler: [0.76, 0.38, -0.26],
                left_elbow_pitch_rad: 1.26,
                right_elbow_pitch_rad: 1.62,
                left_hip_euler: [0.60, -0.12, -0.12],
                right_hip_euler: [-0.20, 0.14, 0.12],
                left_knee_pitch_rad: -0.80,
                right_knee_pitch_rad: -0.74,
            }),
            // Dynamic MMA stepping horizontal elbow / heavy stepping strike
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.08,
                lunge_offset_z: -0.32,
                torso_pitch_rad: -0.26,
                torso_yaw_rad: 0.50,
                torso_roll_rad: 0.08,
                waist_euler: [-0.12, 0.42, 0.06],
                head_euler: [0.26, -0.76, -0.08],
                left_arm_euler: [1.54, -0.34, 0.28],
                right_arm_euler: [1.60, 0.10, 1.32],
                left_elbow_pitch_rad: 1.72,
                right_elbow_pitch_rad: 1.56,
                left_hip_euler: [0.92, -0.16, -0.12],
                right_hip_euler: [-0.16, 0.14, 0.10],
                left_knee_pitch_rad: -0.96,
                right_knee_pitch_rad: -0.30,
            }),
            "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: -0.04,
                torso_pitch_rad: -0.16,
                torso_yaw_rad: 0.24,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, 0.12, 0.0],
                head_euler: [0.16, -0.32, 0.0],
                left_arm_euler: [1.30, -0.22, 0.18],
                right_arm_euler: [1.28, 0.30, -0.24],
                left_elbow_pitch_rad: 1.24,
                right_elbow_pitch_rad: 1.58,
                left_hip_euler: [0.60, -0.12, -0.10],
                right_hip_euler: [-0.14, 0.12, 0.10],
                left_knee_pitch_rad: -0.80,
                right_knee_pitch_rad: -0.54,
            }),
            _ => None,
        },
    }
}

/// Returns weapon-specific stances, telegraphs, and strikes for armed enemies (`Blunt`, `Bladed`, `Firearm`).
fn weapon_pose_for_state_label(state_code: &str, weapon: EnemyWeapon) -> Option<EnemyPoseSpec> {
    match weapon {
        EnemyWeapon::Unarmed => None,
        EnemyWeapon::Blunt => match state_code {
            // Ready bat/pipe hold poised upright near right shoulder
            "STALK" | "ADVANCE" | "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.03,
                lunge_offset_z: if state_code == "ADVANCE" { -0.10 } else { 0.0 },
                torso_pitch_rad: -0.10,
                torso_yaw_rad: -0.22,
                torso_roll_rad: -0.02,
                waist_euler: [-0.04, -0.14, -0.02],
                head_euler: [0.12, 0.32, 0.02],
                left_arm_euler: [1.14, -0.24, 0.18],
                right_arm_euler: [1.28, -0.26, -0.30],
                left_elbow_pitch_rad: 1.12,
                right_elbow_pitch_rad: 1.54,
                left_hip_euler: [0.54, -0.12, -0.10],
                right_hip_euler: [-0.24, 0.14, 0.10],
                left_knee_pitch_rad: -0.72,
                right_knee_pitch_rad: -0.46,
            }),
            // Upright diagonal bat guard across right flank
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.12,
                torso_yaw_rad: -0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.06, -0.08, 0.0],
                head_euler: [0.14, 0.20, 0.0],
                left_arm_euler: [1.56, -0.34, 0.26],
                right_arm_euler: [1.52, -0.18, -0.26],
                left_elbow_pitch_rad: 1.44,
                right_elbow_pitch_rad: 1.42,
                left_hip_euler: [0.54, -0.12, -0.10],
                right_hip_euler: [-0.18, 0.14, 0.10],
                left_knee_pitch_rad: -0.76,
                right_knee_pitch_rad: -0.56,
            }),
            // Over-the-shoulder heavy backswing telegraph
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.10,
                torso_pitch_rad: 0.16,
                torso_yaw_rad: -0.52,
                torso_roll_rad: -0.10,
                waist_euler: [0.08, -0.36, -0.06],
                head_euler: [-0.18, 0.78, 0.08],
                left_arm_euler: [1.28, -0.28, 0.16],
                right_arm_euler: [2.24, -0.32, -0.52],
                left_elbow_pitch_rad: 0.88,
                right_elbow_pitch_rad: 1.28,
                left_hip_euler: [0.32, -0.10, -0.10],
                right_hip_euler: [-0.28, 0.18, 0.12],
                left_knee_pitch_rad: -0.46,
                right_knee_pitch_rad: -0.78,
            }),
            // Diagonal / horizontal power follow-through swing sweeping across centerline
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.07,
                lunge_offset_z: -0.32,
                torso_pitch_rad: -0.28,
                torso_yaw_rad: 0.56,
                torso_roll_rad: 0.10,
                waist_euler: [-0.12, 0.48, 0.08],
                head_euler: [0.28, -0.86, -0.08],
                left_arm_euler: [0.92, -0.10, -0.46],
                right_arm_euler: [1.50, 0.14, -0.78],
                left_elbow_pitch_rad: 1.32,
                right_elbow_pitch_rad: 0.24,
                left_hip_euler: [0.92, -0.16, -0.10],
                right_hip_euler: [-0.20, 0.14, 0.10],
                left_knee_pitch_rad: -0.94,
                right_knee_pitch_rad: -0.26,
            }),
            _ => None,
        },
        EnemyWeapon::Bladed => match state_code {
            // Forward combat-knife ready stance (lead checking hand + mid-chambered knife hand)
            "STALK" | "ADVANCE" | "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: if state_code == "ADVANCE" { -0.12 } else { 0.0 },
                torso_pitch_rad: -0.16,
                torso_yaw_rad: -0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.06, -0.10, 0.0],
                head_euler: [0.18, 0.22, 0.0],
                left_arm_euler: [1.34, -0.24, 0.16],
                right_arm_euler: [0.96, 0.22, -0.18],
                left_elbow_pitch_rad: 0.96,
                right_elbow_pitch_rad: 1.38,
                left_hip_euler: [0.60, -0.12, -0.10],
                right_hip_euler: [-0.20, 0.14, 0.10],
                left_knee_pitch_rad: -0.80,
                right_knee_pitch_rad: -0.52,
            }),
            // Forward knife guard protecting centerline with lead check hand
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: 0.02,
                torso_pitch_rad: -0.18,
                torso_yaw_rad: -0.12,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, -0.08, 0.0],
                head_euler: [0.18, 0.18, 0.0],
                left_arm_euler: [1.62, -0.32, 0.26],
                right_arm_euler: [1.24, 0.26, -0.22],
                left_elbow_pitch_rad: 1.32,
                right_elbow_pitch_rad: 1.54,
                left_hip_euler: [0.62, -0.12, -0.10],
                right_hip_euler: [-0.16, 0.14, 0.10],
                left_knee_pitch_rad: -0.84,
                right_knee_pitch_rad: -0.58,
            }),
            // Knife thrust / diagonal slash chamber coiled at right hip/ribcage
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: 0.06,
                torso_pitch_rad: -0.08,
                torso_yaw_rad: -0.44,
                torso_roll_rad: -0.06,
                waist_euler: [-0.04, -0.32, -0.04],
                head_euler: [0.10, 0.68, 0.06],
                left_arm_euler: [1.44, -0.24, 0.14],
                right_arm_euler: [0.22, 0.36, 0.22],
                left_elbow_pitch_rad: 0.66,
                right_elbow_pitch_rad: 1.62,
                left_hip_euler: [0.54, -0.12, -0.10],
                right_hip_euler: [-0.28, 0.16, 0.12],
                left_knee_pitch_rad: -0.72,
                right_knee_pitch_rad: -0.78,
            }),
            // Explosive forward knife thrust / diagonal slash lunge
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.08,
                lunge_offset_z: -0.36,
                torso_pitch_rad: -0.34,
                torso_yaw_rad: 0.48,
                torso_roll_rad: 0.08,
                waist_euler: [-0.14, 0.42, 0.06],
                head_euler: [0.34, -0.76, -0.06],
                left_arm_euler: [1.22, -0.36, 0.24],
                right_arm_euler: [1.62, -0.18, -0.24],
                left_elbow_pitch_rad: 1.56,
                right_elbow_pitch_rad: 0.12,
                left_hip_euler: [0.98, -0.16, -0.10],
                right_hip_euler: [-0.22, 0.14, 0.10],
                left_knee_pitch_rad: -0.98,
                right_knee_pitch_rad: -0.24,
            }),
            _ => None,
        },
        EnemyWeapon::Firearm => match state_code {
            // Low-ready tactical handgun stance (both hands forward at chest level)
            "STALK" | "ADVANCE" | "RECOVER" => Some(EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: if state_code == "ADVANCE" { -0.08 } else { 0.0 },
                torso_pitch_rad: -0.08,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.04, 0.08, 0.0],
                head_euler: [0.10, -0.18, 0.0],
                left_arm_euler: [1.14, -0.34, -0.06],
                right_arm_euler: [1.18, 0.22, 0.04],
                left_elbow_pitch_rad: 0.56,
                right_elbow_pitch_rad: 0.42,
                left_hip_euler: [0.46, -0.12, -0.10],
                right_hip_euler: [-0.18, 0.12, 0.10],
                left_knee_pitch_rad: -0.64,
                right_knee_pitch_rad: -0.44,
            }),
            // Two-handed aiming guard (sights up on threat, left support hand beside grip)
            "GUARD" => Some(EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.02,
                torso_pitch_rad: -0.08,
                torso_yaw_rad: 0.10,
                torso_roll_rad: 0.0,
                waist_euler: [-0.04, 0.06, 0.0],
                head_euler: [0.10, -0.14, 0.04],
                left_arm_euler: [1.46, -0.38, -0.06],
                right_arm_euler: [1.50, 0.24, 0.04],
                left_elbow_pitch_rad: 0.28,
                right_elbow_pitch_rad: 0.14,
                left_hip_euler: [0.46, -0.12, -0.10],
                right_hip_euler: [-0.18, 0.12, 0.10],
                left_knee_pitch_rad: -0.64,
                right_knee_pitch_rad: -0.44,
            }),
            // Locked-in two-handed aiming telegraph just before trigger break
            "TELEGRAPH" => Some(EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: -0.02,
                torso_pitch_rad: -0.12,
                torso_yaw_rad: 0.10,
                torso_roll_rad: 0.0,
                waist_euler: [-0.06, 0.06, 0.0],
                head_euler: [0.14, -0.14, 0.05],
                left_arm_euler: [1.54, -0.38, -0.06],
                right_arm_euler: [1.58, 0.24, 0.04],
                left_elbow_pitch_rad: 0.24,
                right_elbow_pitch_rad: 0.10,
                left_hip_euler: [0.50, -0.12, -0.10],
                right_hip_euler: [-0.20, 0.12, 0.10],
                left_knee_pitch_rad: -0.68,
                right_knee_pitch_rad: -0.46,
            }),
            // Firing recoil: upward muzzle flip + crisp upper-torso kickback with both hands staying on grip
            "STRIKE" => Some(EnemyPoseSpec {
                hip_offset_y: -0.03,
                lunge_offset_z: 0.06,
                torso_pitch_rad: 0.08,
                torso_yaw_rad: 0.10,
                torso_roll_rad: -0.02,
                waist_euler: [0.10, 0.04, 0.0],
                head_euler: [-0.08, -0.12, 0.02],
                left_arm_euler: [1.86, -0.38, -0.08],
                right_arm_euler: [1.90, 0.24, 0.06],
                left_elbow_pitch_rad: 0.34,
                right_elbow_pitch_rad: 0.24,
                left_hip_euler: [0.42, -0.12, -0.10],
                right_hip_euler: [-0.22, 0.12, 0.10],
                left_knee_pitch_rad: -0.62,
                right_knee_pitch_rad: -0.48,
            }),
            _ => None,
        },
    }
}

/// Applies [`SkillTier`] discipline, chin-tuck, guard compactness, and telegraph economy
/// without violating anatomical ROM, grounding, or two-handed weapon clearances.
fn apply_skill_tier_modulation(
    pose: EnemyPoseSpec,
    ready_ref: EnemyPoseSpec,
    state_code: &str,
    skill: SkillTier,
    weapon: EnemyWeapon,
) -> EnemyPoseSpec {
    let mut out = pose;
    let is_firearm = matches!(weapon, EnemyWeapon::Firearm);
    match skill {
        SkillTier::Novice => return pose,
        SkillTier::Untrained => {
            // Exposed chin, slightly looser/wider guard, more telegraphed wind-up
            out.head_euler[0] += 0.06;
            if matches!(state_code, "STALK" | "ADVANCE" | "GUARD" | "RECOVER") && !is_firearm {
                out.left_arm_euler[0] -= 0.10;
                out.right_arm_euler[0] -= 0.10;
                out.left_elbow_pitch_rad -= 0.12;
                out.right_elbow_pitch_rad -= 0.12;
            }
            if state_code == "TELEGRAPH" {
                out.torso_pitch_rad += 0.06;
                out.lunge_offset_z += 0.04;
            }
        }
        SkillTier::Trained => {
            // Crisp chin tuck, tighter guard elevation, cleaner athletic base
            out.head_euler[0] -= 0.05;
            out.hip_offset_y -= 0.012;
            out.left_knee_pitch_rad -= 0.05;
            out.right_knee_pitch_rad -= 0.05;
            if matches!(state_code, "STALK" | "ADVANCE" | "GUARD" | "RECOVER") && !is_firearm {
                out.left_arm_euler[0] += 0.06;
                out.right_arm_euler[0] += 0.06;
                out.left_elbow_pitch_rad += 0.06;
                out.right_elbow_pitch_rad += 0.06;
            }
            if state_code == "TELEGRAPH" && !is_firearm {
                out = out.lerp(ready_ref, 0.12);
            }
        }
        SkillTier::Veteran => {
            // Razor-tight poise, tucked chin, low athletic stance, minimal telegraph tell
            out.head_euler[0] -= 0.08;
            out.hip_offset_y -= 0.020;
            out.left_knee_pitch_rad -= 0.08;
            out.right_knee_pitch_rad -= 0.08;
            if matches!(state_code, "STALK" | "ADVANCE" | "GUARD" | "RECOVER") && !is_firearm {
                out.left_arm_euler[0] += 0.10;
                out.right_arm_euler[0] += 0.10;
                out.left_elbow_pitch_rad += 0.10;
                out.right_elbow_pitch_rad += 0.10;
            }
            if state_code == "TELEGRAPH" && !is_firearm {
                out = out.lerp(ready_ref, 0.22);
            }
        }
    }
    clamp_standing_pose_rom(out)
}

/// Authentic Krav Maga Passive / Semi-Passive Ready Stance ("The Fence"):
/// non-aggressive upright 50:50 stance with softly unlocked knees, square shoulders,
/// relaxed elbows by the ribs, and open hands held forward at chest height — ready for
/// immediate 360° defense, palm heel, or groin kick without telegraphing a boxer's fighting pose.
pub fn player_guard_pose() -> EnemyPoseSpec {
    EnemyPoseSpec {
        hip_offset_y: 0.01,
        lunge_offset_z: 0.0,
        torso_pitch_rad: -0.02,
        torso_yaw_rad: 0.08,
        torso_roll_rad: 0.0,
        waist_euler: [-0.02, 0.04, 0.0],
        head_euler: [0.02, -0.10, 0.0],
        left_arm_euler: [0.34, -0.10, -0.04],
        right_arm_euler: [0.30, 0.10, 0.04],
        left_elbow_pitch_rad: 1.62,
        right_elbow_pitch_rad: 1.58,
        left_hip_euler: [0.18, -0.06, -0.09],
        right_hip_euler: [-0.06, 0.08, 0.09],
        left_knee_pitch_rad: -0.26,
        right_knee_pitch_rad: -0.20,
    }
}

/// Maps a canonical `PlayerState` label (live or replay) to its articulated VF1 humanoid pose.
pub fn player_pose_for_state_label(label: &str) -> EnemyPoseSpec {
    match label {
        "OBSERVE" | "TARGET_SELECT" => player_guard_pose(),
        "APPROACH" => pose_and_style_for_state_label("ADVANCE").pose,
        "STRIKE" => EnemyPoseSpec {
            hip_offset_y: -0.02,
            lunge_offset_z: -0.32,
            // High (face/chin) target: upright spine, right hand driven high to face level
            torso_pitch_rad: -0.14,
            torso_yaw_rad: 0.46,
            torso_roll_rad: 0.06,
            waist_euler: [-0.04, 0.44, 0.06],
            head_euler: [0.16, -0.74, -0.06],
            left_arm_euler: [1.46, -0.36, 0.28],
            right_arm_euler: [2.04, -0.14, -0.18],
            left_elbow_pitch_rad: 1.65,
            right_elbow_pitch_rad: 0.08,
            left_hip_euler: [0.76, -0.16, -0.08],
            right_hip_euler: [-0.22, 0.14, 0.08],
            left_knee_pitch_rad: -0.74,
            right_knee_pitch_rad: -0.18,
        },
        "STRIKE_MID" | "STRIKE_MID_CLOSE" => EnemyPoseSpec {
            hip_offset_y: -0.08,
            lunge_offset_z: -0.34,
            // Mid (solar plexus) target: forward drive, right hand aimed squarely at chest/abdomen
            torso_pitch_rad: -0.34,
            torso_yaw_rad: 0.46,
            torso_roll_rad: 0.08,
            waist_euler: [-0.14, 0.44, 0.08],
            head_euler: [0.34, -0.74, -0.08],
            left_arm_euler: [1.42, -0.36, 0.28],
            right_arm_euler: [1.46, -0.18, -0.22],
            left_elbow_pitch_rad: 1.62,
            right_elbow_pitch_rad: 0.14,
            left_hip_euler: [0.96, -0.18, -0.10],
            right_hip_euler: [-0.16, 0.14, 0.08],
            left_knee_pitch_rad: -0.96,
            right_knee_pitch_rad: -0.22,
        },
        "STRIKE_LOW" | "STRIKE_LOW_CLOSE" => EnemyPoseSpec {
            hip_offset_y: -0.17,
            lunge_offset_z: -0.30,
            // Low (groin/lower-abdomen) hand strike: deep knee-bent crouch lowering center of gravity
            torso_pitch_rad: -0.32,
            torso_yaw_rad: 0.40,
            torso_roll_rad: 0.06,
            waist_euler: [-0.14, 0.36, 0.05],
            head_euler: [0.34, -0.66, -0.05],
            left_arm_euler: [1.34, -0.34, 0.28],
            right_arm_euler: [1.06, -0.14, -0.16],
            left_elbow_pitch_rad: 1.64,
            right_elbow_pitch_rad: 0.14,
            left_hip_euler: [1.14, -0.16, -0.10],
            right_hip_euler: [0.64, 0.14, 0.08],
            left_knee_pitch_rad: -1.32,
            right_knee_pitch_rad: -1.16,
        },
        "STRIKE_CLOSE" => player_pose_for_state_label("STRIKE"),
        "STRIKE_UPPERCUT" => EnemyPoseSpec {
            hip_offset_y: -0.04,
            lunge_offset_z: -0.26,
            // Close-range Right Uppercut: grounded stance, upper arm pitched forward-below-horizontal,
            // elbow ~87 deg driving forearm UP and FORWARD into opponent chin height (~1.52m)
            torso_pitch_rad: 0.04,
            torso_yaw_rad: 0.42,
            torso_roll_rad: -0.08,
            waist_euler: [0.04, 0.36, -0.06],
            head_euler: [-0.08, -0.68, 0.06],
            left_arm_euler: [1.42, -0.34, 0.28],
            right_arm_euler: [1.26, -0.22, -0.18],
            left_elbow_pitch_rad: 1.62,
            right_elbow_pitch_rad: 1.52,
            left_hip_euler: [0.56, -0.14, -0.08],
            right_hip_euler: [-0.14, 0.14, 0.08],
            left_knee_pitch_rad: -0.76,
            right_knee_pitch_rad: -0.42,
        },
        "STRIKE_PALM_HEEL" => pose_and_style_for_state_label("STRIKE_PALM_HEEL").pose,
        "STRIKE_PUSH_KICK" => pose_and_style_for_state_label("STRIKE_PUSH_KICK").pose,
        "STRIKE_GROIN_KICK" => pose_and_style_for_state_label("STRIKE_GROIN_KICK").pose,
        "STRIKE_ELBOW" => pose_and_style_for_state_label("STRIKE_ELBOW").pose,
        "STRIKE_HAMMER_FIST" => pose_and_style_for_state_label("STRIKE_HAMMER_FIST").pose,
        "FEINT" => EnemyPoseSpec {
            hip_offset_y: -0.03,
            lunge_offset_z: -0.10,
            torso_pitch_rad: -0.16,
            torso_yaw_rad: -0.18,
            torso_roll_rad: -0.04,
            waist_euler: [-0.06, -0.16, -0.02],
            head_euler: [0.16, 0.30, 0.02],
            left_arm_euler: [1.38, -0.18, 0.16],
            right_arm_euler: [0.98, 0.30, -0.24],
            left_elbow_pitch_rad: 0.72,
            right_elbow_pitch_rad: 1.54,
            left_hip_euler: [0.62, -0.12, -0.08],
            right_hip_euler: [-0.22, 0.14, 0.08],
            left_knee_pitch_rad: -0.78,
            right_knee_pitch_rad: -0.34,
        },
        "GRAPPLE" => pose_and_style_for_state_label("GRAPPLE").pose,
        "DISARM" => EnemyPoseSpec {
            // Krav Maga 2-on-1 wrist control & weapon-line redirection: step off centerline,
            // lead left hand traps/redirects weapon arm outward, right hand strips/controls grip
            hip_offset_y: -0.07,
            lunge_offset_z: -0.26,
            torso_pitch_rad: -0.22,
            torso_yaw_rad: -0.28,
            torso_roll_rad: -0.06,
            waist_euler: [-0.08, -0.20, -0.04],
            head_euler: [0.22, 0.42, 0.06],
            left_arm_euler: [1.56, -0.22, 0.14],
            right_arm_euler: [1.46, 0.24, -0.14],
            left_elbow_pitch_rad: 0.48,
            right_elbow_pitch_rad: 0.68,
            left_hip_euler: [0.76, -0.14, -0.12],
            right_hip_euler: [-0.18, 0.14, 0.12],
            left_knee_pitch_rad: -0.88,
            right_knee_pitch_rad: -0.44,
        },
        "GUARD_COUNTER" => pose_and_style_for_state_label("GUARD").pose,
        "PARRY_SLIP" | "PARRY_SLIP_LEFT" => EnemyPoseSpec {
            hip_offset_y: -0.05,
            lunge_offset_z: -0.04,
            torso_pitch_rad: -0.12,
            torso_yaw_rad: -0.26,
            torso_roll_rad: -0.14,
            waist_euler: [-0.06, -0.18, -0.08],
            head_euler: [0.16, 0.40, 0.16],
            // Lead left hand extends forward to deflect; right hand stays tight by opposite cheek (no fist collision)
            left_arm_euler: [1.52, -0.14, 0.26],
            right_arm_euler: [1.32, 0.36, -0.28],
            left_elbow_pitch_rad: 0.88,
            right_elbow_pitch_rad: 1.64,
            left_hip_euler: [0.58, -0.12, -0.14],
            right_hip_euler: [-0.18, 0.14, 0.16],
            left_knee_pitch_rad: -0.80,
            right_knee_pitch_rad: -0.46,
        },
        "PARRY_SLIP_RIGHT" => EnemyPoseSpec {
            hip_offset_y: -0.05,
            lunge_offset_z: -0.04,
            torso_pitch_rad: -0.12,
            torso_yaw_rad: 0.26,
            torso_roll_rad: 0.14,
            waist_euler: [-0.06, 0.18, 0.08],
            head_euler: [0.16, -0.40, -0.16],
            // Right hand extends forward to deflect; left hand stays tight by opposite cheek
            left_arm_euler: [1.32, -0.36, 0.28],
            right_arm_euler: [1.52, 0.14, -0.26],
            left_elbow_pitch_rad: 1.64,
            right_elbow_pitch_rad: 0.88,
            left_hip_euler: [0.56, -0.12, -0.14],
            right_hip_euler: [-0.18, 0.14, 0.16],
            left_knee_pitch_rad: -0.78,
            right_knee_pitch_rad: -0.48,
        },
        "RECOVERY" => pose_and_style_for_state_label("RECOVER").pose,
        "STAGGER" => EnemyPoseSpec {
            // Compact Krav Maga rocked-guard recoil (separated guard hands, no fist collision)
            hip_offset_y: -0.04,
            lunge_offset_z: 0.12,
            torso_pitch_rad: 0.20,
            torso_yaw_rad: -0.18,
            torso_roll_rad: 0.10,
            waist_euler: [0.08, -0.12, 0.06],
            head_euler: [0.18, 0.16, -0.08],
            left_arm_euler: [1.12, -0.20, 0.16],
            right_arm_euler: [1.04, 0.22, -0.16],
            left_elbow_pitch_rad: 1.28,
            right_elbow_pitch_rad: 1.32,
            left_hip_euler: [0.36, -0.12, -0.10],
            right_hip_euler: [-0.22, 0.14, 0.10],
            left_knee_pitch_rad: -0.76,
            right_knee_pitch_rad: -0.62,
        },
        "TURN_HEAD" | "TURN_HEAD_LEFT" => EnemyPoseSpec {
            hip_offset_y: 0.01,
            lunge_offset_z: 0.0,
            torso_pitch_rad: -0.02,
            torso_yaw_rad: 0.24,
            torso_roll_rad: 0.0,
            waist_euler: [-0.02, 0.22, 0.0],
            head_euler: [0.02, 0.62, 0.0],
            left_arm_euler: [0.34, -0.10, -0.04],
            right_arm_euler: [0.30, 0.10, 0.04],
            left_elbow_pitch_rad: 1.62,
            right_elbow_pitch_rad: 1.58,
            left_hip_euler: [0.18, -0.06, -0.09],
            right_hip_euler: [-0.06, 0.08, 0.09],
            left_knee_pitch_rad: -0.26,
            right_knee_pitch_rad: -0.20,
        },
        "TURN_HEAD_RIGHT" => EnemyPoseSpec {
            hip_offset_y: 0.01,
            lunge_offset_z: 0.0,
            torso_pitch_rad: -0.02,
            torso_yaw_rad: -0.20,
            torso_roll_rad: 0.0,
            waist_euler: [-0.02, -0.18, 0.0],
            head_euler: [0.02, -0.62, 0.0],
            left_arm_euler: [0.34, -0.10, -0.04],
            right_arm_euler: [0.30, 0.10, 0.04],
            left_elbow_pitch_rad: 1.62,
            right_elbow_pitch_rad: 1.58,
            left_hip_euler: [0.18, -0.06, -0.09],
            right_hip_euler: [-0.06, 0.08, 0.09],
            left_knee_pitch_rad: -0.26,
            right_knee_pitch_rad: -0.20,
        },
        "TURN_HEAD_BACK" => EnemyPoseSpec {
            hip_offset_y: 0.01,
            lunge_offset_z: 0.0,
            torso_pitch_rad: -0.02,
            torso_yaw_rad: 0.36,
            torso_roll_rad: 0.0,
            waist_euler: [-0.02, 0.30, 0.0],
            head_euler: [0.02, 0.78, 0.0],
            left_arm_euler: [0.34, -0.10, -0.04],
            right_arm_euler: [0.30, 0.10, 0.04],
            left_elbow_pitch_rad: 1.62,
            right_elbow_pitch_rad: 1.58,
            left_hip_euler: [0.18, -0.06, -0.09],
            right_hip_euler: [-0.06, 0.08, 0.09],
            left_knee_pitch_rad: -0.26,
            right_knee_pitch_rad: -0.20,
        },
        "INTERCEPT_REACT" => EnemyPoseSpec {
            hip_offset_y: -0.06,
            lunge_offset_z: 0.06,
            torso_pitch_rad: -0.14,
            torso_yaw_rad: -0.34,
            torso_roll_rad: 0.06,
            waist_euler: [-0.08, -0.24, 0.04],
            head_euler: [0.16, 0.52, -0.06],
            left_arm_euler: [1.62, -0.38, 0.34],
            right_arm_euler: [1.58, 0.42, -0.34],
            left_elbow_pitch_rad: 1.46,
            right_elbow_pitch_rad: 1.50,
            left_hip_euler: [0.56, -0.12, -0.12],
            right_hip_euler: [-0.12, 0.14, 0.12],
            left_knee_pitch_rad: -0.86,
            right_knee_pitch_rad: -0.58,
        },
        _ => player_guard_pose(),
    }
}

/// Maps a canonical state label (as stored in `ReplayFrame` snapshots and combat logs)
/// to its 3D color and articulated VF1 humanoid pose.
pub fn pose_and_style_for_state_label(label: &str) -> EnemyVisualSpec {
    match label {
        "STALK" => EnemyVisualSpec {
            state_code: "STALK",
            base_srgb: [0.42, 0.56, 0.74],
            emissive_linear: [0.02, 0.04, 0.08],
            pose: EnemyPoseSpec {
                hip_offset_y: 0.0,
                lunge_offset_z: 0.0,
                torso_pitch_rad: -0.06,
                torso_yaw_rad: 0.24,
                torso_roll_rad: 0.0,
                waist_euler: [-0.04, 0.14, 0.0],
                head_euler: [0.08, -0.36, 0.0],
                left_arm_euler: [0.88, -0.22, 0.20],
                right_arm_euler: [0.76, 0.26, -0.22],
                left_elbow_pitch_rad: 1.38,
                right_elbow_pitch_rad: 1.52,
                left_hip_euler: [0.48, -0.14, -0.08],
                right_hip_euler: [-0.26, 0.16, 0.10],
                left_knee_pitch_rad: -0.68,
                right_knee_pitch_rad: -0.34,
            },
        },
        "ADVANCE" => EnemyVisualSpec {
            state_code: "ADVANCE",
            base_srgb: [0.94, 0.58, 0.16],
            emissive_linear: [0.18, 0.07, 0.01],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.02,
                lunge_offset_z: -0.12,
                torso_pitch_rad: -0.22,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, 0.08, 0.0],
                head_euler: [0.24, -0.20, 0.0],
                left_arm_euler: [1.15, -0.22, 0.20],
                right_arm_euler: [0.95, 0.22, -0.20],
                left_elbow_pitch_rad: 1.40,
                right_elbow_pitch_rad: 1.50,
                left_hip_euler: [0.68, -0.10, -0.08],
                right_hip_euler: [-0.14, 0.12, 0.08],
                left_knee_pitch_rad: -0.78,
                right_knee_pitch_rad: -0.36,
            },
        },
        "GUARD" => EnemyVisualSpec {
            state_code: "GUARD",
            base_srgb: [0.16, 0.78, 0.96],
            emissive_linear: [0.02, 0.18, 0.28],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.01,
                lunge_offset_z: 0.04,
                torso_pitch_rad: -0.10,
                torso_yaw_rad: 0.0,
                torso_roll_rad: 0.0,
                waist_euler: [-0.08, 0.0, 0.0],
                head_euler: [0.16, 0.0, 0.0],
                // Tight Krav Maga high shell guard: upper arms raised high, elbows folded over temples/brow
                left_arm_euler: [1.85, -0.44, 0.36],
                right_arm_euler: [1.85, 0.44, -0.36],
                left_elbow_pitch_rad: 1.52,
                right_elbow_pitch_rad: 1.52,
                left_hip_euler: [0.46, -0.08, -0.10],
                right_hip_euler: [-0.10, 0.08, 0.10],
                left_knee_pitch_rad: -0.68,
                right_knee_pitch_rad: -0.52,
            },
        },
        "TELEGRAPH" => EnemyVisualSpec {
            state_code: "TELEGRAPH",
            base_srgb: [1.00, 0.80, 0.10],
            emissive_linear: [0.55, 0.34, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.02,
                lunge_offset_z: 0.10,
                // Exaggerated wind-up: coiled back onto rear bent knee with rear arm cocked outside torso
                torso_pitch_rad: 0.28,
                torso_yaw_rad: -0.46,
                torso_roll_rad: -0.08,
                waist_euler: [0.10, -0.30, -0.06],
                head_euler: [-0.30, 0.68, 0.08],
                left_arm_euler: [1.35, -0.28, 0.14],
                right_arm_euler: [-0.48, 0.38, 0.38],
                left_elbow_pitch_rad: 0.55,
                right_elbow_pitch_rad: 1.48,
                left_hip_euler: [0.18, 0.12, -0.10],
                right_hip_euler: [-0.30, 0.16, 0.12],
                left_knee_pitch_rad: -0.32,
                right_knee_pitch_rad: -0.78,
            },
        },
        "STRIKE" => EnemyVisualSpec {
            state_code: "STRIKE",
            base_srgb: [0.96, 0.16, 0.18],
            emissive_linear: [0.75, 0.05, 0.06],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: -0.34,
                // Explosive VF1 lunge: front knee bent, torso twisted, right arm flared slightly outward for 3rd-person readability
                torso_pitch_rad: -0.34,
                torso_yaw_rad: 0.48,
                torso_roll_rad: 0.08,
                waist_euler: [-0.14, 0.46, 0.08],
                head_euler: [0.36, -0.76, -0.08],
                left_arm_euler: [1.45, -0.38, 0.30],
                right_arm_euler: [1.76, -0.22, -0.26],
                left_elbow_pitch_rad: 1.65,
                right_elbow_pitch_rad: 0.10,
                left_hip_euler: [0.96, -0.18, -0.10],
                right_hip_euler: [-0.16, 0.14, 0.08],
                left_knee_pitch_rad: -0.92,
                right_knee_pitch_rad: -0.18,
            },
        },
        "STRIKE_PALM_HEEL" => EnemyVisualSpec {
            state_code: "STRIKE_PALM_HEEL",
            base_srgb: [0.98, 0.28, 0.24],
            emissive_linear: [0.65, 0.10, 0.06],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: -0.32,
                // Linear Krav Maga palm-heel strike: deep step-in, shoulder extension angled slightly right of torso silhouette
                torso_pitch_rad: -0.28,
                torso_yaw_rad: 0.46,
                torso_roll_rad: 0.06,
                waist_euler: [-0.12, 0.44, 0.06],
                head_euler: [0.28, -0.72, -0.06],
                left_arm_euler: [1.48, -0.36, 0.28],
                right_arm_euler: [1.82, -0.24, -0.28],
                left_elbow_pitch_rad: 1.68,
                right_elbow_pitch_rad: 0.10,
                left_hip_euler: [0.86, -0.14, -0.10],
                right_hip_euler: [-0.22, 0.14, 0.10],
                left_knee_pitch_rad: -0.86,
                right_knee_pitch_rad: -0.22,
            },
        },
        "STRIKE_PUSH_KICK" => EnemyVisualSpec {
            state_code: "STRIKE_PUSH_KICK",
            base_srgb: [1.00, 0.44, 0.12],
            emissive_linear: [0.65, 0.20, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.01,
                lunge_offset_z: -0.24,
                // Front push kick (Teep): balanced ~26 deg counter-lean, planted support hip within
                // anatomical extension ROM (-15 deg), driving boot sole into chest height (~0.94m)
                torso_pitch_rad: 0.36,
                torso_yaw_rad: -0.16,
                torso_roll_rad: -0.06,
                waist_euler: [0.26, -0.12, -0.04],
                head_euler: [-0.42, 0.24, 0.06],
                left_arm_euler: [1.14, -0.26, 0.24],
                right_arm_euler: [0.16, 0.44, 0.56],
                left_elbow_pitch_rad: 1.44,
                right_elbow_pitch_rad: 0.36,
                left_hip_euler: [-0.32, -0.06, -0.06],
                right_hip_euler: [1.68, 0.06, 0.06],
                left_knee_pitch_rad: -0.14,
                right_knee_pitch_rad: -0.16,
            },
        },
        "STRIKE_GROIN_KICK" => EnemyVisualSpec {
            state_code: "STRIKE_GROIN_KICK",
            base_srgb: [0.96, 0.20, 0.56],
            emissive_linear: [0.62, 0.06, 0.28],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.01,
                lunge_offset_z: -0.18,
                // Straight upward-snapping Krav Maga groin kick (per docs/pose_and_motion_modeling.md):
                // hip thrust forward, compact upright torso, kicking leg driving dead-center into groin height.
                torso_pitch_rad: 0.10,
                torso_yaw_rad: -0.10,
                torso_roll_rad: -0.05,
                waist_euler: [-0.04, 0.08, 0.0],
                head_euler: [-0.14, 0.06, 0.0],
                left_arm_euler: [1.38, -0.26, 0.22],
                right_arm_euler: [1.32, 0.24, -0.22],
                left_elbow_pitch_rad: 1.62,
                right_elbow_pitch_rad: 1.56,
                left_hip_euler: [0.12, 0.0, -0.05],
                right_hip_euler: [1.34, -0.02, -0.02],
                left_knee_pitch_rad: -0.22,
                right_knee_pitch_rad: -0.14,
            },
        },
        "STRIKE_ELBOW" => EnemyVisualSpec {
            state_code: "STRIKE_ELBOW",
            base_srgb: [0.92, 0.12, 0.22],
            emissive_linear: [0.80, 0.04, 0.10],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.07,
                lunge_offset_z: -0.32,
                // Close-range horizontal elbow slash: elbow leads forward at shoulder height with forearm folded horizontally across chest
                torso_pitch_rad: -0.24,
                torso_yaw_rad: 0.48,
                torso_roll_rad: 0.08,
                waist_euler: [-0.10, 0.44, 0.06],
                head_euler: [0.24, -0.78, -0.06],
                left_arm_euler: [1.44, -0.36, 0.30],
                right_arm_euler: [1.55, 0.18, 1.56],
                left_elbow_pitch_rad: 1.68,
                right_elbow_pitch_rad: 1.88,
                left_hip_euler: [0.82, -0.14, -0.10],
                right_hip_euler: [-0.22, 0.14, 0.10],
                left_knee_pitch_rad: -0.92,
                right_knee_pitch_rad: -0.30,
            },
        },
        "STRIKE_HAMMER_FIST" => EnemyVisualSpec {
            state_code: "STRIKE_HAMMER_FIST",
            base_srgb: [0.98, 0.18, 0.34],
            emissive_linear: [0.76, 0.06, 0.14],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.08,
                lunge_offset_z: -0.32,
                // Downward Krav Maga hammer-fist smash to the exposed nape/occiput of a doubled-over opponent
                torso_pitch_rad: -0.32,
                torso_yaw_rad: 0.42,
                torso_roll_rad: 0.08,
                waist_euler: [-0.18, 0.38, 0.08],
                head_euler: [0.32, -0.68, -0.08],
                left_arm_euler: [1.42, -0.34, 0.28],
                right_arm_euler: [1.18, -0.20, -0.16],
                left_elbow_pitch_rad: 1.66,
                right_elbow_pitch_rad: 0.36,
                left_hip_euler: [0.92, -0.14, -0.10],
                right_hip_euler: [-0.16, 0.14, 0.10],
                left_knee_pitch_rad: -0.94,
                right_knee_pitch_rad: -0.24,
            },
        },
        "GRAPPLE" => EnemyVisualSpec {
            state_code: "GRAPPLE",
            base_srgb: [0.88, 0.24, 0.78],
            emissive_linear: [0.42, 0.05, 0.36],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.11,
                lunge_offset_z: -0.20,
                // Low clinch shoot with deep bent knees and wide hooking arms
                torso_pitch_rad: -0.40,
                torso_yaw_rad: 0.0,
                torso_roll_rad: 0.0,
                waist_euler: [-0.12, 0.0, 0.0],
                head_euler: [0.35, 0.0, 0.0],
                left_arm_euler: [1.45, -0.42, -0.22],
                right_arm_euler: [1.45, 0.42, 0.22],
                left_elbow_pitch_rad: 0.95,
                right_elbow_pitch_rad: 0.95,
                left_hip_euler: [1.08, -0.12, -0.14],
                right_hip_euler: [0.80, 0.12, 0.14],
                left_knee_pitch_rad: -1.18,
                right_knee_pitch_rad: -1.10,
            },
        },
        "RECOVER" => EnemyVisualSpec {
            state_code: "RECOVER",
            base_srgb: [0.64, 0.68, 0.36],
            emissive_linear: [0.05, 0.06, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.02,
                lunge_offset_z: -0.05,
                torso_pitch_rad: -0.14,
                torso_yaw_rad: 0.16,
                torso_roll_rad: 0.04,
                waist_euler: [-0.06, 0.08, 0.02],
                head_euler: [0.14, -0.22, -0.04],
                // Retracting mid-guard instead of dropping arms limp to the hips
                left_arm_euler: [0.82, -0.22, 0.20],
                right_arm_euler: [0.74, 0.24, -0.20],
                left_elbow_pitch_rad: 1.26,
                right_elbow_pitch_rad: 1.32,
                left_hip_euler: [0.54, -0.10, -0.08],
                right_hip_euler: [-0.16, 0.12, 0.08],
                left_knee_pitch_rad: -0.72,
                right_knee_pitch_rad: -0.44,
            },
        },
        "STAGGER" | "STAGGER_SNAP_BACK" => EnemyVisualSpec {
            state_code: "STAGGER_SNAP_BACK",
            base_srgb: [0.76, 0.34, 0.98],
            emissive_linear: [0.30, 0.08, 0.48],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.03,
                lunge_offset_z: 0.16,
                // Hit-stunned backward reel: head & torso snapped back, broken guard with bent elbows
                torso_pitch_rad: 0.38,
                torso_yaw_rad: -0.20,
                torso_roll_rad: 0.18,
                waist_euler: [0.14, -0.14, 0.10],
                head_euler: [0.34, 0.18, -0.12],
                left_arm_euler: [0.78, -0.44, -0.46],
                right_arm_euler: [0.70, 0.46, 0.48],
                left_elbow_pitch_rad: 0.92,
                right_elbow_pitch_rad: 0.86,
                left_hip_euler: [0.16, -0.12, -0.12],
                right_hip_euler: [-0.24, 0.14, 0.12],
                left_knee_pitch_rad: -0.86,
                right_knee_pitch_rad: -0.74,
            },
        },
        "STAGGER_DOUBLE_OVER" => EnemyVisualSpec {
            state_code: "STAGGER_DOUBLE_OVER",
            base_srgb: [0.84, 0.32, 0.88],
            emissive_linear: [0.30, 0.08, 0.40],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.05,
                lunge_offset_z: 0.06,
                // Mid hit: hunched forward with both hands drawn inward clutching abdomen/solar plexus
                torso_pitch_rad: -0.34,
                torso_yaw_rad: 0.08,
                torso_roll_rad: -0.05,
                waist_euler: [-0.30, 0.06, -0.03],
                head_euler: [-0.18, -0.08, 0.04],
                left_arm_euler: [0.92, -0.32, 0.24],
                right_arm_euler: [0.94, 0.32, -0.24],
                left_elbow_pitch_rad: 1.52,
                right_elbow_pitch_rad: 1.56,
                left_hip_euler: [0.72, -0.08, -0.08],
                right_hip_euler: [0.36, 0.08, 0.08],
                left_knee_pitch_rad: -0.78,
                right_knee_pitch_rad: -0.72,
            },
        },
        "STAGGER_GROIN_CLUTCH" => EnemyVisualSpec {
            state_code: "STAGGER_GROIN_CLUTCH",
            base_srgb: [0.92, 0.26, 0.72],
            emissive_linear: [0.34, 0.06, 0.32],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.13,
                lunge_offset_z: 0.0,
                // Groin-kick hit reaction: victim folds DEEPLY FORWARD (never snapping backward),
                // clutching groin while exposing the back of the head & nape to a downward Hammer Fist
                torso_pitch_rad: -0.48,
                torso_yaw_rad: -0.06,
                torso_roll_rad: 0.04,
                waist_euler: [-0.46, -0.04, 0.03],
                head_euler: [-0.36, 0.06, -0.04],
                left_arm_euler: [0.64, -0.24, 0.18],
                right_arm_euler: [0.68, 0.24, -0.18],
                left_elbow_pitch_rad: 0.90,
                right_elbow_pitch_rad: 0.94,
                left_hip_euler: [1.08, -0.10, -0.08],
                right_hip_euler: [0.92, 0.10, 0.08],
                left_knee_pitch_rad: -1.24,
                right_knee_pitch_rad: -1.16,
            },
        },
        "STAGGER_KNOCKBACK" => EnemyVisualSpec {
            state_code: "STAGGER_KNOCKBACK",
            base_srgb: [0.68, 0.44, 0.98],
            emissive_linear: [0.24, 0.12, 0.46],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.34,
                // Pushed/slipped backward off-balance
                torso_pitch_rad: 0.26,
                torso_yaw_rad: 0.32,
                torso_roll_rad: -0.16,
                waist_euler: [0.10, 0.20, -0.08],
                head_euler: [0.16, -0.24, 0.10],
                left_arm_euler: [0.70, -0.44, -0.62],
                right_arm_euler: [0.32, 0.48, 0.68],
                left_elbow_pitch_rad: 0.55,
                right_elbow_pitch_rad: 0.72,
                left_hip_euler: [0.48, -0.12, -0.08],
                right_hip_euler: [-0.34, 0.14, 0.10],
                left_knee_pitch_rad: -0.64,
                right_knee_pitch_rad: -0.54,
            },
        },
        "STAGGER_GUARD_FLINCH" => EnemyVisualSpec {
            state_code: "STAGGER_GUARD_FLINCH",
            base_srgb: [0.54, 0.52, 0.94],
            emissive_linear: [0.18, 0.16, 0.40],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.06,
                lunge_offset_z: 0.10,
                // Guard penetrated: brief guarded flinch
                torso_pitch_rad: 0.12,
                torso_yaw_rad: -0.18,
                torso_roll_rad: 0.10,
                waist_euler: [0.04, -0.14, 0.06],
                head_euler: [0.10, 0.16, -0.08],
                left_arm_euler: [1.32, -0.20, -0.22],
                right_arm_euler: [1.26, 0.18, 0.22],
                left_elbow_pitch_rad: 1.92,
                right_elbow_pitch_rad: 1.88,
                left_hip_euler: [0.46, -0.10, -0.08],
                right_hip_euler: [-0.22, 0.12, 0.08],
                left_knee_pitch_rad: -0.76,
                right_knee_pitch_rad: -0.62,
            },
        },
        "BLOCKED" => EnemyVisualSpec {
            state_code: "BLOCKED",
            base_srgb: [0.35, 0.40, 0.47],
            emissive_linear: [0.01, 0.01, 0.02],
            pose: EnemyPoseSpec {
                hip_offset_y: -0.04,
                lunge_offset_z: 0.02,
                torso_pitch_rad: -0.04,
                torso_yaw_rad: -0.18,
                torso_roll_rad: -0.16,
                waist_euler: [0.06, -0.18, -0.10],
                head_euler: [0.10, 0.30, 0.12],
                left_arm_euler: [0.85, -0.25, 0.28],
                right_arm_euler: [0.85, 0.25, -0.28],
                left_elbow_pitch_rad: 1.55,
                right_elbow_pitch_rad: 1.55,
                left_hip_euler: [0.42, -0.10, -0.10],
                right_hip_euler: [-0.20, 0.12, 0.12],
                left_knee_pitch_rad: -0.62,
                right_knee_pitch_rad: -0.48,
            },
        },
        "KNOCKDOWN" => EnemyVisualSpec {
            state_code: "KNOCKDOWN",
            base_srgb: [0.46, 0.36, 0.72],
            emissive_linear: [0.14, 0.10, 0.28],
            pose: EnemyPoseSpec {
                // Knocked backward onto the dojo mat after excessive push-kick impulse:
                // pelvis dropped, back near floor, head slightly raised and arms braced wide.
                hip_offset_y: -0.71,
                lunge_offset_z: 0.72,
                torso_pitch_rad: 1.42,
                torso_yaw_rad: -0.10,
                torso_roll_rad: -0.08,
                waist_euler: [-0.08, -0.06, 0.0],
                head_euler: [-0.28, 0.12, -0.06],
                left_arm_euler: [0.24, -0.12, -0.78],
                right_arm_euler: [0.28, 0.12, 0.74],
                left_elbow_pitch_rad: 0.58,
                right_elbow_pitch_rad: 0.62,
                left_hip_euler: [0.44, -0.14, -0.20],
                right_hip_euler: [0.34, 0.16, 0.22],
                left_knee_pitch_rad: -0.82,
                right_knee_pitch_rad: -0.72,
            },
        },
        "NEUTRALIZED" => EnemyVisualSpec {
            state_code: "NEUTRALIZED",
            base_srgb: [0.22, 0.23, 0.26],
            emissive_linear: [0.0, 0.0, 0.0],
            pose: EnemyPoseSpec {
                // Incapacitated / downed backward onto the dojo mat with knees crumpled
                // so fallen legs remain well clear of the opponent at close clinch range (0.60m).
                hip_offset_y: -0.74,
                lunge_offset_z: 0.80,
                torso_pitch_rad: 1.48,
                torso_yaw_rad: 0.14,
                torso_roll_rad: 0.12,
                waist_euler: [0.04, 0.06, 0.0],
                head_euler: [-0.14, -0.18, 0.12],
                left_arm_euler: [0.14, -0.06, -0.58],
                right_arm_euler: [0.16, 0.06, 0.58],
                left_elbow_pitch_rad: 0.36,
                right_elbow_pitch_rad: 0.32,
                left_hip_euler: [0.32, -0.18, -0.26],
                right_hip_euler: [0.24, 0.20, 0.28],
                left_knee_pitch_rad: -0.64,
                right_knee_pitch_rad: -0.52,
            },
        },
        _ => pose_and_style_for_state_label("STALK"),
    }
}

/// Role accent color for the chest crest on enemy humanoids.
pub fn role_accent_color(role: EnemyRole) -> Color {
    match role {
        EnemyRole::Engager => Color::srgb(0.95, 0.36, 0.28),
        EnemyRole::Flanker => Color::srgb(0.96, 0.76, 0.22),
        EnemyRole::Circler => Color::srgb(0.32, 0.82, 0.78),
    }
}

/// Maps `PlayerState` (or replay state label) to a distinct player body tint for 3rd-person / replay view.
pub fn player_state_color_from_label(label: &str) -> Color {
    match label {
        "STRIKE"
        | "STRIKE_MID"
        | "STRIKE_LOW"
        | "STRIKE_CLOSE"
        | "STRIKE_MID_CLOSE"
        | "STRIKE_LOW_CLOSE"
        | "STRIKE_UPPERCUT"
        | "STRIKE_PALM_HEEL"
        | "STRIKE_PUSH_KICK"
        | "STRIKE_GROIN_KICK"
        | "STRIKE_ELBOW"
        | "STRIKE_HAMMER_FIST"
        | "FEINT"
        | "GRAPPLE"
        | "DISARM"
        | "ENGAGING" => Color::srgb(0.24, 0.86, 0.54),
        "GUARD_COUNTER" | "PARRY_SLIP" | "PARRY_SLIP_LEFT" | "PARRY_SLIP_RIGHT" => {
            Color::srgb(0.24, 0.74, 0.98)
        }
        "STAGGER" => Color::srgb(0.95, 0.28, 0.36),
        "TURN_HEAD" | "TURN_HEAD_LEFT" | "TURN_HEAD_RIGHT" | "TURN_HEAD_BACK" => {
            Color::srgb(0.92, 0.82, 0.28)
        }
        _ => Color::srgb(0.22, 0.78, 0.62),
    }
}

pub fn player_state_short_label(state: &PlayerState) -> &'static str {
    game_core::log::player_state_label(state)
}

/// Visual hand posture: Krav Maga defaults to open-palm defensive/ready hands and only
/// clenches into a fist during punch strikes and punch feints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandShape {
    OpenPalm,
    Fist,
}

/// Determines whether the player's hands should be clenched fists (punching only) or open palms
/// (Krav Maga passive ready stance, defenses, palm-heel, elbow, kicks, grapples).
pub fn player_hand_shape_for_state_label(label: &str) -> HandShape {
    match label {
        "STRIKE"
        | "STRIKE_MID"
        | "STRIKE_LOW"
        | "STRIKE_CLOSE"
        | "STRIKE_MID_CLOSE"
        | "STRIKE_LOW_CLOSE"
        | "STRIKE_UPPERCUT"
        | "STRIKE_HAMMER_FIST"
        | "FEINT" => HandShape::Fist,
        _ => HandShape::OpenPalm,
    }
}

/// Determines enemy hand posture: conventional clenched fists in fighting states, open hands
/// when grappling or incapacitated on the mat.
pub fn enemy_hand_shape_for_state_label(label: &str) -> HandShape {
    match label {
        "GRAPPLE" | "KNOCKDOWN" | "NEUTRALIZED" => HandShape::OpenPalm,
        _ => HandShape::Fist,
    }
}

/// Profile-aware enemy hand posture: armed right hands always clench around the weapon grip;
/// unarmed [`CombatStyle::Grappler`] uses open collar-tie hands in ready/guard/telegraph/strike.
pub fn enemy_hand_shape_for_profile_state_label(
    label: &str,
    profile: EnemyProfile,
    is_left: bool,
) -> HandShape {
    if profile.weapon.is_armed() {
        if !is_left {
            return HandShape::Fist;
        }
        if matches!(label, "KNOCKDOWN" | "NEUTRALIZED") {
            return HandShape::OpenPalm;
        }
        return match profile.weapon {
            EnemyWeapon::Firearm => HandShape::Fist,
            EnemyWeapon::Blunt | EnemyWeapon::Bladed => HandShape::OpenPalm,
            EnemyWeapon::Unarmed => HandShape::Fist,
        };
    }
    if matches!(label, "KNOCKDOWN" | "NEUTRALIZED") {
        return HandShape::OpenPalm;
    }
    if matches!(profile.style, CombatStyle::Grappler)
        && matches!(
            label,
            "STALK" | "ADVANCE" | "GUARD" | "TELEGRAPH" | "STRIKE" | "GRAPPLE" | "RECOVER"
        )
    {
        return HandShape::OpenPalm;
    }
    enemy_hand_shape_for_state_label(label)
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Clamps all joint angles and offsets of a standing [`EnemyPoseSpec`] strictly inside human ROM limits.
pub fn clamp_standing_pose_rom(mut p: EnemyPoseSpec) -> EnemyPoseSpec {
    p.hip_offset_y = p.hip_offset_y.clamp(-0.42, 0.22);
    p.lunge_offset_z = p.lunge_offset_z.clamp(-0.62, 0.62);
    p.torso_pitch_rad = p.torso_pitch_rad.clamp(-0.72, 0.62);
    p.torso_yaw_rad = p.torso_yaw_rad.clamp(-1.55, 1.55);
    p.torso_roll_rad = p.torso_roll_rad.clamp(-0.56, 0.56);
    p.waist_euler[0] = p.waist_euler[0].clamp(-0.62, 0.42);
    p.waist_euler[1] = p.waist_euler[1].clamp(-0.82, 0.82);
    p.waist_euler[2] = p.waist_euler[2].clamp(-0.42, 0.42);
    p.head_euler[0] = p.head_euler[0].clamp(-0.72, 0.72);
    p.head_euler[1] = p.head_euler[1].clamp(-1.22, 1.22);
    p.head_euler[2] = p.head_euler[2].clamp(-0.52, 0.52);
    for arm in [&mut p.left_arm_euler, &mut p.right_arm_euler] {
        arm[0] = arm[0].clamp(-1.02, 3.10);
        arm[1] = arm[1].clamp(-1.55, 1.55);
        arm[2] = arm[2].clamp(-2.55, 2.55);
    }
    p.left_elbow_pitch_rad = p.left_elbow_pitch_rad.clamp(0.0, 2.45);
    p.right_elbow_pitch_rad = p.right_elbow_pitch_rad.clamp(0.0, 2.45);
    p.left_hip_euler[0] = p.left_hip_euler[0].clamp(-0.82, 2.05);
    p.left_hip_euler[1] = p.left_hip_euler[1].clamp(-0.82, 0.82);
    p.left_hip_euler[2] = p.left_hip_euler[2].clamp(-1.32, 0.42);
    p.right_hip_euler[0] = p.right_hip_euler[0].clamp(-0.82, 2.05);
    p.right_hip_euler[1] = p.right_hip_euler[1].clamp(-0.82, 0.82);
    p.right_hip_euler[2] = p.right_hip_euler[2].clamp(-0.42, 1.32);
    p.left_knee_pitch_rad = p.left_knee_pitch_rad.clamp(-2.45, 0.0);
    p.right_knee_pitch_rad = p.right_knee_pitch_rad.clamp(-2.45, 0.0);
    p
}

/// Coiled chamber pose preceding an explosive punch, elbow, palm-heel, or kick so multi-tick
/// strikes execute a natural `chamber -> whip extension -> follow-through` arc instead of
/// freezing in mid-air at full extension for the entire wind-up duration.
pub fn chamber_pose_for_action(label: &str) -> EnemyPoseSpec {
    match label {
        "STRIKE_PUSH_KICK" => EnemyPoseSpec {
            hip_offset_y: 0.01,
            lunge_offset_z: 0.04,
            torso_pitch_rad: 0.26,
            torso_yaw_rad: -0.12,
            torso_roll_rad: -0.06,
            waist_euler: [0.14, -0.10, -0.03],
            head_euler: [-0.26, 0.18, 0.04],
            left_arm_euler: [1.46, -0.30, 0.26],
            right_arm_euler: [1.08, 0.36, -0.20],
            left_elbow_pitch_rad: 1.52,
            right_elbow_pitch_rad: 1.38,
            // Planted left leg + chest-high chambered right knee folded tightly before piston push
            left_hip_euler: [-0.24, -0.06, -0.06],
            right_hip_euler: [1.74, 0.06, 0.08],
            left_knee_pitch_rad: -0.14,
            right_knee_pitch_rad: -1.82,
        },
        "STRIKE_GROIN_KICK" => EnemyPoseSpec {
            hip_offset_y: -0.01,
            lunge_offset_z: -0.02,
            torso_pitch_rad: 0.06,
            torso_yaw_rad: -0.10,
            torso_roll_rad: -0.03,
            waist_euler: [0.02, 0.06, 0.0],
            head_euler: [-0.08, 0.08, 0.0],
            left_arm_euler: [1.42, -0.26, 0.22],
            right_arm_euler: [1.34, 0.24, -0.22],
            left_elbow_pitch_rad: 1.60,
            right_elbow_pitch_rad: 1.54,
            // Compact low knee chamber aligned on centerline before upward groin snap
            left_hip_euler: [0.10, 0.0, -0.05],
            right_hip_euler: [0.85, -0.02, 0.0],
            left_knee_pitch_rad: -0.24,
            right_knee_pitch_rad: -1.35,
        },
        "STRIKE_HAMMER_FIST" => EnemyPoseSpec {
            hip_offset_y: -0.02,
            lunge_offset_z: -0.06,
            // Overhead chamber: right hammer fist cocked high above shoulder ready to chop down onto nape
            torso_pitch_rad: 0.04,
            torso_yaw_rad: -0.24,
            torso_roll_rad: -0.06,
            waist_euler: [0.04, -0.20, -0.04],
            head_euler: [-0.04, 0.36, 0.06],
            left_arm_euler: [1.38, -0.26, 0.24],
            right_arm_euler: [2.68, -0.18, -0.24],
            left_elbow_pitch_rad: 1.56,
            right_elbow_pitch_rad: 0.72,
            left_hip_euler: [0.44, -0.12, -0.08],
            right_hip_euler: [-0.20, 0.14, 0.08],
            left_knee_pitch_rad: -0.56,
            right_knee_pitch_rad: -0.44,
        },
        "STRIKE_LOW" | "STRIKE_LOW_CLOSE" => EnemyPoseSpec {
            hip_offset_y: -0.15,
            lunge_offset_z: -0.04,
            torso_pitch_rad: -0.24,
            torso_yaw_rad: -0.26,
            torso_roll_rad: -0.04,
            waist_euler: [-0.10, -0.20, -0.03],
            head_euler: [0.24, 0.42, 0.03],
            left_arm_euler: [1.32, -0.32, 0.26],
            right_arm_euler: [0.76, 0.30, -0.24],
            left_elbow_pitch_rad: 1.54,
            right_elbow_pitch_rad: 1.60,
            // Deep knee-bent crouch chamber for lowered body/groin hand strikes
            left_hip_euler: [1.08, -0.14, -0.10],
            right_hip_euler: [0.62, 0.12, 0.08],
            left_knee_pitch_rad: -1.30,
            right_knee_pitch_rad: -1.16,
        },
        _ => EnemyPoseSpec {
            // Coiled rear shoulder & loaded rear hip with high lead-hand chin protection
            hip_offset_y: -0.03,
            lunge_offset_z: 0.06,
            torso_pitch_rad: -0.04,
            torso_yaw_rad: -0.30,
            torso_roll_rad: -0.04,
            waist_euler: [0.02, -0.24, -0.04],
            head_euler: [0.04, 0.48, 0.04],
            left_arm_euler: [1.38, -0.30, 0.24],
            right_arm_euler: [0.64, 0.34, -0.26],
            left_elbow_pitch_rad: 1.46,
            right_elbow_pitch_rad: 1.58,
            left_hip_euler: [0.34, -0.10, -0.08],
            right_hip_euler: [-0.28, 0.16, 0.10],
            left_knee_pitch_rad: -0.52,
            right_knee_pitch_rad: -0.68,
        },
    }
}

/// Evaluates a biomechanically valid multi-phase pose curve across `phase_t` in `[0.0, 1.0]`
/// for multi-tick player combat actions (strikes, kicks, feints, grapples, recoils, recovery),
/// transitioning from/to the player's Krav Maga passive ready stance (`player_guard_pose()`).
pub fn pose_for_action_phase(label: &str, base_pose: EnemyPoseSpec, phase_t: f32) -> EnemyPoseSpec {
    pose_for_action_phase_with_guard(label, base_pose, player_guard_pose(), phase_t)
}

/// Evaluates a multi-phase pose curve for enemy combat actions, transitioning from/to the
/// enemy's conventional fighting stance (`STALK`) rather than the player's Krav Maga passive stance.
pub fn enemy_pose_for_action_phase(
    label: &str,
    base_pose: EnemyPoseSpec,
    phase_t: f32,
) -> EnemyPoseSpec {
    pose_for_action_phase_with_guard(
        label,
        base_pose,
        pose_and_style_for_state_label("STALK").pose,
        phase_t,
    )
}

/// Profile-aware multi-phase curve for enemy actions so armed strikes (bat swing, knife thrust,
/// handgun recoil) and style attacks (Kickboxer kick, Boxer cross, Grappler shoot) transition
/// directly from that profile's own ready stance and telegraph pose.
pub fn enemy_pose_for_profile_action_phase(
    label: &str,
    base_pose: EnemyPoseSpec,
    profile: EnemyProfile,
    phase_t: f32,
) -> EnemyPoseSpec {
    let guard = pose_and_style_for_profile_state_label("STALK", profile).pose;
    let t = phase_t.clamp(0.0, 1.0);

    if label == "STRIKE"
        && (profile.weapon.is_armed()
            || matches!(
                profile.style,
                CombatStyle::Kickboxer | CombatStyle::Grappler | CombatStyle::Boxer | CombatStyle::Mixed
            ))
    {
        let telegraph = pose_and_style_for_profile_state_label("TELEGRAPH", profile).pose;
        let raw = if matches!(profile.weapon, EnemyWeapon::Firearm) {
            // Aimed hold -> sharp muzzle-flip kick -> slight sight settle
            if t < 0.28 {
                telegraph.lerp(base_pose, smoothstep01(t / 0.28))
            } else {
                let u = smoothstep01((t - 0.28) / 0.72);
                base_pose.lerp(telegraph, u * 0.45)
            }
        } else if t < 0.26 {
            guard.lerp(telegraph, smoothstep01(t / 0.26))
        } else if t < 0.78 {
            let u = ((t - 0.26) / 0.52).clamp(0.0, 1.0);
            let whip = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
            telegraph.lerp(base_pose, whip)
        } else {
            let u = smoothstep01((t - 0.78) / 0.22);
            base_pose.lerp(guard, u * 0.35)
        };
        return clamp_standing_pose_rom(raw);
    }

    pose_for_action_phase_with_guard(label, base_pose, guard, t)
}

fn pose_for_action_phase_with_guard(
    label: &str,
    base_pose: EnemyPoseSpec,
    guard: EnemyPoseSpec,
    phase_t: f32,
) -> EnemyPoseSpec {
    let t = phase_t.clamp(0.0, 1.0);
    let raw = match label {
        "STRIKE_PUSH_KICK" => {
            let chamber = chamber_pose_for_action(label);
            if t < 0.38 {
                // Phase 1: lift knee high toward chest while starting counter-lean
                guard.lerp(chamber, smoothstep01(t / 0.38))
            } else if t < 0.86 {
                // Phase 2: heavy piston hip-thrust & deep torso lean-back pushing sole through target
                let u = ((t - 0.38) / 0.48).clamp(0.0, 1.0);
                let push = 1.0 - (1.0 - u) * (1.0 - u);
                chamber.lerp(base_pose, push)
            } else {
                // Phase 3: strong follow-through push hold (minimal early pull-back so push reads clearly)
                let u = smoothstep01((t - 0.86) / 0.14);
                base_pose.lerp(chamber, u * 0.14)
            }
        }
        "STRIKE_GROIN_KICK" => {
            let chamber = chamber_pose_for_action(label);
            if t < 0.24 {
                // Quick low knee cock
                guard.lerp(chamber, smoothstep01(t / 0.24))
            } else if t < 0.64 {
                // Fast upward whip snap to groin
                let u = ((t - 0.24) / 0.40).clamp(0.0, 1.0);
                let snap = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                chamber.lerp(base_pose, snap)
            } else {
                // Crisp snap-back retraction into upright shell guard
                let u = smoothstep01((t - 0.64) / 0.36);
                base_pose.lerp(chamber, u * 0.55)
            }
        }
        "STRIKE"
        | "STRIKE_MID"
        | "STRIKE_LOW"
        | "STRIKE_CLOSE"
        | "STRIKE_MID_CLOSE"
        | "STRIKE_LOW_CLOSE" => {
            // Physically paced Krav Maga combinations calibrated to each strike's windup duration:
            // - Low (0.56s): 2-hit (Jab -> Cross, or Jab -> Close Uppercut)
            // - Mid (0.70s): 2-hit (Jab -> Cross) or 3-hit close (Jab -> Cross -> Uppercut)
            // - High (0.98s): 3-hit (Jab -> Cross -> Horizontal Hook, or Jab -> Cross -> Uppercut)
            let include_uppercut = matches!(
                label,
                "STRIKE_CLOSE" | "STRIKE_MID_CLOSE" | "STRIKE_LOW_CLOSE"
            );
            let is_low = matches!(label, "STRIKE_LOW" | "STRIKE_LOW_CLOSE");
            let is_mid = matches!(label, "STRIKE_MID" | "STRIKE_MID_CLOSE");
            let (arm_pitch, torso_pitch, hip_y, l_hip_x, r_hip_x, knee_l, knee_r) = if is_mid {
                (1.46_f32, -0.34_f32, -0.08_f32, 0.96_f32, -0.16_f32, -0.96_f32, -0.22_f32)
            } else if is_low {
                (1.06_f32, -0.32_f32, -0.17_f32, 1.14_f32, 0.64_f32, -1.32_f32, -1.16_f32)
            } else {
                (2.04_f32, -0.14_f32, -0.02_f32, 0.74_f32, -0.18_f32, -0.74_f32, -0.22_f32)
            };
            let left_jab = EnemyPoseSpec {
                hip_offset_y: hip_y,
                lunge_offset_z: -0.26,
                torso_pitch_rad: torso_pitch,
                torso_yaw_rad: -0.36,
                torso_roll_rad: -0.05,
                waist_euler: [torso_pitch * 0.4, -0.34, -0.04],
                head_euler: [-torso_pitch * 0.85, 0.56, 0.04],
                left_arm_euler: [arm_pitch, 0.14, 0.18],
                right_arm_euler: [1.38, 0.32, -0.26],
                left_elbow_pitch_rad: 0.10,
                right_elbow_pitch_rad: 1.62,
                left_hip_euler: [l_hip_x, -0.14, -0.08],
                right_hip_euler: [r_hip_x, 0.14, 0.08],
                left_knee_pitch_rad: knee_l,
                right_knee_pitch_rad: knee_r,
            };
            let left_hook = EnemyPoseSpec {
                hip_offset_y: hip_y,
                lunge_offset_z: -0.30,
                torso_pitch_rad: torso_pitch,
                torso_yaw_rad: -0.42,
                torso_roll_rad: -0.06,
                waist_euler: [torso_pitch * 0.4, -0.40, -0.04],
                head_euler: [-torso_pitch * 0.85, 0.64, 0.04],
                // True horizontal hook: forearm parallel to floor sweeping across target height
                left_arm_euler: [(arm_pitch - 0.44).clamp(1.05, 1.56), -0.18, -1.35],
                right_arm_euler: [1.42, 0.34, -0.26],
                left_elbow_pitch_rad: 1.42,
                right_elbow_pitch_rad: 1.62,
                left_hip_euler: [l_hip_x, -0.16, -0.08],
                right_hip_euler: [r_hip_x, 0.14, 0.08],
                left_knee_pitch_rad: knee_l,
                right_knee_pitch_rad: knee_r,
            };
            let right_uppercut = player_pose_for_state_label("STRIKE_UPPERCUT");
            let chamber = chamber_pose_for_action(label);

            if is_low {
                // 2-hit fast low combination (0.56s total -> ~0.22s/hit, humanly feasible)
                let finisher = if include_uppercut {
                    right_uppercut
                } else {
                    base_pose
                };
                if t < 0.16 {
                    guard.lerp(chamber, smoothstep01(t / 0.16))
                } else if t < 0.50 {
                    let u = ((t - 0.16) / 0.34).clamp(0.0, 1.0);
                    let snap = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    chamber.lerp(left_jab, snap)
                } else if t < 0.88 {
                    let u = ((t - 0.50) / 0.38).clamp(0.0, 1.0);
                    let drive = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    left_jab.lerp(finisher, drive)
                } else {
                    let u = smoothstep01((t - 0.88) / 0.12);
                    finisher.lerp(guard, u * 0.65)
                }
            } else if include_uppercut {
                // 3-hit close-range combination: Left Jab -> Right Cross -> Right Uppercut finisher
                if t < 0.12 {
                    guard.lerp(chamber, smoothstep01(t / 0.12))
                } else if t < 0.36 {
                    let u = ((t - 0.12) / 0.24).clamp(0.0, 1.0);
                    let snap = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    chamber.lerp(left_jab, snap)
                } else if t < 0.64 {
                    let u = ((t - 0.36) / 0.28).clamp(0.0, 1.0);
                    let whip = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    left_jab.lerp(base_pose, whip)
                } else if t < 0.90 {
                    let u = ((t - 0.64) / 0.26).clamp(0.0, 1.0);
                    let drive = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    base_pose.lerp(right_uppercut, drive)
                } else {
                    let u = smoothstep01((t - 0.90) / 0.10);
                    right_uppercut.lerp(guard, u * 0.65)
                }
            } else if is_mid {
                // 2-hit mid combination (0.70s total): Left Jab -> Right Body Cross
                if t < 0.16 {
                    guard.lerp(chamber, smoothstep01(t / 0.16))
                } else if t < 0.48 {
                    let u = ((t - 0.16) / 0.32).clamp(0.0, 1.0);
                    let snap = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    chamber.lerp(left_jab, snap)
                } else if t < 0.88 {
                    let u = ((t - 0.48) / 0.40).clamp(0.0, 1.0);
                    let whip = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                    left_jab.lerp(base_pose, whip)
                } else {
                    let u = smoothstep01((t - 0.88) / 0.12);
                    base_pose.lerp(guard, u * 0.65)
                }
            } else if t < 0.12 {
                // High 3-hit combination (0.98s total): Step-in & coil
                guard.lerp(chamber, smoothstep01(t / 0.12))
            } else if t < 0.38 {
                // Hit 1: Left Jab to target zone
                let u = ((t - 0.12) / 0.26).clamp(0.0, 1.0);
                let snap = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                chamber.lerp(left_jab, snap)
            } else if t < 0.68 {
                // Hit 2: Right Cross to exact target zone (`base_pose`)
                let u = ((t - 0.38) / 0.30).clamp(0.0, 1.0);
                let whip = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                left_jab.lerp(base_pose, whip)
            } else if t < 0.90 {
                // Hit 3: Left Horizontal Hook follow-through at target height
                let u = ((t - 0.68) / 0.22).clamp(0.0, 1.0);
                let whip = 1.0 - (1.0 - u) * (1.0 - u);
                base_pose.lerp(left_hook, whip)
            } else {
                // Retract cleanly toward guard
                let u = smoothstep01((t - 0.90) / 0.10);
                left_hook.lerp(guard, u * 0.65)
            }
        }
        "STRIKE_PALM_HEEL" | "STRIKE_ELBOW" | "STRIKE_UPPERCUT" | "STRIKE_HAMMER_FIST" => {
            let chamber = chamber_pose_for_action(label);
            if t < 0.32 {
                // Phase 1: quick coil
                guard.lerp(chamber, smoothstep01(t / 0.32))
            } else if t < 0.80 {
                // Phase 2: explosive whip extension into impact
                let u = ((t - 0.32) / 0.48).clamp(0.0, 1.0);
                let whip = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u);
                chamber.lerp(base_pose, whip)
            } else {
                // Phase 3: crisp impact follow-through & initial retraction
                let u = smoothstep01((t - 0.80) / 0.20);
                base_pose.lerp(chamber, u * 0.28)
            }
        }
        "TELEGRAPH" => {
            // Progressive wind-up coil deepening toward the strike release
            guard.lerp(base_pose, smoothstep01((t * 1.25).min(1.0)))
        }
        "FEINT" => {
            if t < 0.50 {
                guard.lerp(base_pose, smoothstep01(t / 0.50))
            } else {
                base_pose.lerp(guard, smoothstep01((t - 0.50) / 0.50) * 0.80)
            }
        }
        "GRAPPLE" | "DISARM" => {
            let dip = guard.lerp(base_pose, 0.45);
            if t < 0.35 {
                guard.lerp(dip, smoothstep01(t / 0.35))
            } else {
                dip.lerp(base_pose, smoothstep01((t - 0.35) / 0.65))
            }
        }
        "STAGGER"
        | "STAGGER_SNAP_BACK"
        | "STAGGER_DOUBLE_OVER"
        | "STAGGER_GROIN_CLUTCH"
        | "STAGGER_KNOCKBACK"
        | "STAGGER_GUARD_FLINCH" => {
            // Sharp hit impact snap followed by damped off-balance recovery toward guard
            if t < 0.20 {
                let u = 1.0 - (1.0 - t / 0.20).powi(2);
                guard.lerp(base_pose, 0.35 + 0.65 * u)
            } else {
                let settle = smoothstep01((t - 0.20) / 0.80) * 0.58;
                base_pose.lerp(guard, settle)
            }
        }
        "KNOCKDOWN" => {
            let fall_from = pose_and_style_for_state_label("STAGGER_KNOCKBACK").pose;
            let recover = pose_and_style_for_state_label("RECOVER").pose;
            if t < 0.22 {
                return collapse_pose_for_progress(
                    fall_from,
                    base_pose,
                    (t / 0.22).clamp(0.0, 1.0),
                );
            } else if t < 0.76 {
                return base_pose;
            } else {
                let u = ((t - 0.76) / 0.24).clamp(0.0, 1.0);
                return getup_pose_for_progress(base_pose, recover, u);
            }
        }
        "RECOVER" | "RECOVERY" => base_pose.lerp(guard, smoothstep01(t) * 0.65),
        _ => return base_pose,
    };
    clamp_standing_pose_rom(raw)
}

/// Modulates a base enemy stagger pose using real impact physics (linear impulse magnitude,
/// impact height factor, and lateral rotational torque) with damped elastic decay over
/// `stagger_progress` (`0.0` at impact -> `1.0` at recovery).
///
/// - `impulse`: linear impact impulse (nominal medium strike ~`0.22`, heavy PushKick up to ~`0.65`).
/// - `height_factor`: `[-1.0, 1.0]` (`+1.0` high head/upper-torso snap-back, `0.0` mid-core
///   linear pushback / abdominal fold, `-1.0` low pelvic drop & knee buckle).
/// - `lateral_torque`: `[-1.0, 1.0]` signed off-axis / hook rotational twist around spine & neck.
/// - `stagger_progress`: `[0.0, 1.0]` normalized stagger timeline progress.
///
/// All resulting joint angles and offsets are clamped strictly inside standing human ROM limits.
pub fn apply_action_reaction_physics(
    base_pose: EnemyPoseSpec,
    impulse: f32,
    height_factor: f32,
    lateral_torque: f32,
    stagger_progress: f32,
) -> EnemyPoseSpec {
    let p = stagger_progress.clamp(0.0, 1.0);
    // Peak whiplash at impact, smoothly damped as the fighter regains balance over stagger duration.
    let envelope = (1.0 - p).powf(1.35);
    let strength = (impulse.max(0.0) / 0.22).clamp(0.0, 2.0);
    let gain = strength * envelope;
    if gain <= 1e-4 {
        return clamp_standing_pose_rom(base_pose);
    }

    let h = height_factor.clamp(-1.0, 1.0);
    let torque = lateral_torque.clamp(-1.0, 1.0);

    let mut out = base_pose;

    // 1. Linear momentum shift along local +Z (away from attacker), suppressed on low/groin hits
    //    so a Groin Kick folds the opponent forward instead of blowing them backward
    let low_w = (-h).max(0.0);
    let high_w = h.max(0.0);
    let mid_w = 1.0 - h.abs();

    out.lunge_offset_z += 0.14 * gain * (1.0 - low_w * 0.95);

    // 2. Impact elevation mechanics:
    //    - High (+1.0): whip head & upper torso backward (+pitch)
    //    - Mid  ( 0.0): drive hips backward & fold abdomen forward (-waist pitch)
    //    - Low  (-1.0): fold torso/waist/head DEEPLY forward (-pitch), buckle knees, exposing nape
    out.torso_pitch_rad += (0.14 * high_w + 0.06 * mid_w - 0.18 * low_w) * gain;
    out.waist_euler[0] += (0.16 * high_w - 0.14 * mid_w - 0.18 * low_w) * gain;
    out.head_euler[0] += (0.24 * high_w - 0.10 * mid_w - 0.18 * low_w) * gain;

    // Conservative hip drop & knee buckle on low impacts without lifting already-crouched poses
    let hip_floor = base_pose.hip_offset_y.min(-0.08);
    out.hip_offset_y = (out.hip_offset_y - 0.01 * low_w * gain).max(hip_floor);
    out.left_knee_pitch_rad -= 0.05 * low_w * gain;
    out.right_knee_pitch_rad -= 0.04 * low_w * gain;

    // 3. Directional lateral torque (off-axis angle, horizontal Elbow, 3-hit combo hook)
    out.torso_yaw_rad += 0.24 * torque * gain;
    out.torso_roll_rad += 0.12 * torque * gain;
    out.waist_euler[1] += 0.28 * torque * gain;
    out.waist_euler[2] += 0.14 * torque * gain;
    out.head_euler[1] += 0.34 * torque * gain;
    out.head_euler[2] += 0.12 * torque * gain;

    // 4. Arm inertia / guard disruption: heavy impulse flares arms outward (preserving torso/head clearance)
    out.left_arm_euler[2] -= 0.16 * gain;
    out.right_arm_euler[2] += 0.16 * gain;
    out.left_elbow_pitch_rad -= 0.12 * gain;
    out.right_elbow_pitch_rad -= 0.12 * gain;

    clamp_standing_pose_rom(out)
}

/// Two-stage gravity knockdown trajectory from a standing `start_pose` to `neutralized_pose`:
/// 1. Early phase (`0.0..0.48`): knees buckle deeply and pelvis drops under gravity while torso
///    stays relatively upright, keeping feet near the floor instead of kicking into mid-air.
/// 2. Late phase (`0.48..1.0`): hips hit the mat and upper torso/head fall flat onto the tatami.
pub fn collapse_pose_for_progress(
    start_pose: EnemyPoseSpec,
    neutralized_pose: EnemyPoseSpec,
    progress: f32,
) -> EnemyPoseSpec {
    let p = progress.clamp(0.0, 1.0);
    let crumple = EnemyPoseSpec {
        hip_offset_y: -0.32,
        lunge_offset_z: 0.40,
        torso_pitch_rad: 0.34,
        torso_yaw_rad: 0.10,
        torso_roll_rad: 0.06,
        waist_euler: [0.10, 0.04, 0.02],
        head_euler: [0.16, -0.10, 0.06],
        left_arm_euler: [0.42, -0.22, -0.52],
        right_arm_euler: [0.44, 0.22, 0.52],
        left_elbow_pitch_rad: 0.68,
        right_elbow_pitch_rad: 0.62,
        // Deeply folded hips & knees keep both boots on the tatami instead of stabbing underground
        left_hip_euler: [1.26, -0.18, -0.22],
        right_hip_euler: [1.18, 0.18, 0.24],
        left_knee_pitch_rad: -1.96,
        right_knee_pitch_rad: -1.92,
    };
    if p < 0.48 {
        let u = smoothstep01(p / 0.48);
        start_pose.lerp(crumple, u)
    } else {
        let u = smoothstep01((p - 0.48) / 0.52);
        crumple.lerp(neutralized_pose, u)
    }
}

/// Two-stage Krav Maga tactical get-up from supine `knockdown_pose` to standing `recover_pose`:
/// 1. Early phase (`0.0..0.52`): sit up onto the rear bracing hand while tucking both feet flat
///    onto the tatami (keeping the lead hand up in guard).
/// 2. Late phase (`0.52..1.0`): drive upward off the planted feet into the standing `recover_pose`
///    without stabbing the shins/boots through the floor.
pub fn getup_pose_for_progress(
    knockdown_pose: EnemyPoseSpec,
    recover_pose: EnemyPoseSpec,
    progress: f32,
) -> EnemyPoseSpec {
    let p = progress.clamp(0.0, 1.0);
    let tactical_base = EnemyPoseSpec {
        hip_offset_y: -0.32,
        lunge_offset_z: 0.42,
        torso_pitch_rad: 0.28,
        torso_yaw_rad: 0.18,
        torso_roll_rad: -0.10,
        waist_euler: [-0.22, 0.12, -0.06],
        head_euler: [-0.18, -0.24, 0.08],
        // Lead arm guards face; rear arm posts downward toward the mat
        left_arm_euler: [1.24, -0.24, 0.22],
        right_arm_euler: [-0.32, 0.24, 0.48],
        left_elbow_pitch_rad: 1.28,
        right_elbow_pitch_rad: 0.18,
        left_hip_euler: [1.52, -0.18, -0.22],
        right_hip_euler: [1.46, 0.20, 0.26],
        left_knee_pitch_rad: -2.28,
        right_knee_pitch_rad: -2.24,
    };
    if p < 0.52 {
        let u = smoothstep01(p / 0.52);
        knockdown_pose.lerp(tactical_base, u)
    } else {
        let u = smoothstep01((p - 0.52) / 0.48);
        tactical_base.lerp(recover_pose, u)
    }
}

/// Velocity-synchronized procedural stepping gait state tracked per 3D humanoid root.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocomotionGaitState {
    pub prev_world_pos: Option<Vec3>,
    pub phase_rad: f32,
    pub blend: f32,
    pub strafe_ratio: f32,
}

impl LocomotionGaitState {
    pub fn reset(&mut self, pos: Vec3) {
        self.prev_world_pos = Some(pos);
        self.blend = 0.0;
        self.strafe_ratio = 0.0;
    }

    pub fn update(&mut self, current_pos: Vec3, facing_rot: Quat, dt: f32, active: bool) {
        let Some(prev) = self.prev_world_pos else {
            self.prev_world_pos = Some(current_pos);
            self.blend = 0.0;
            return;
        };
        self.prev_world_pos = Some(current_pos);

        if !active || dt <= 1e-5 {
            self.blend = (self.blend - dt * 10.0).max(0.0);
            return;
        }

        let mut delta = current_pos - prev;
        delta.y = 0.0;
        let dist = delta.length();
        let speed = dist / dt;

        if speed > 0.04 && dist < 2.5 {
            let local_delta = facing_rot.inverse() * delta;
            // Local -Z is forward, +X is right strafe
            let fwd = -local_delta.z;
            let right = local_delta.x;
            let dir_sign = if fwd >= -0.02 { 1.0 } else { -1.0 };
            self.phase_rad = (self.phase_rad + dir_sign * dist * 7.4).rem_euclid(TAU);
            let target_strafe = (right / dist.max(1e-4)).clamp(-1.0, 1.0);
            self.strafe_ratio += (target_strafe - self.strafe_ratio) * (dt * 12.0).clamp(0.0, 1.0);
            let target_blend = (speed / 1.05).clamp(0.18, 1.0);
            self.blend += (target_blend - self.blend) * (dt * 14.0).clamp(0.0, 1.0);
        } else {
            self.blend = (self.blend - dt * 9.0).max(0.0);
        }
    }
}

/// Overlays alternating martial-arts stepping footwork, knee lift, pelvis rhythm bob, and
/// upper-body counter-rotation onto a standing pose while preserving grounding and ROM limits.
pub fn apply_locomotion_gait(
    pose: EnemyPoseSpec,
    label: &str,
    phase_rad: f32,
    blend: f32,
    strafe_ratio: f32,
) -> EnemyPoseSpec {
    let w = blend.clamp(0.0, 1.0);
    if w <= 1e-3
        || label.starts_with("STRIKE")
        || label.starts_with("STAGGER")
        || label.starts_with("PARRY_SLIP")
        || matches!(
            label,
            "NEUTRALIZED" | "KNOCKDOWN" | "GRAPPLE" | "INTERCEPT_REACT"
        )
    {
        return pose;
    }

    let s = phase_rad.sin();
    let left_lift = s.max(0.0);
    let right_lift = (-s).max(0.0);
    let stride_scale = if matches!(label, "APPROACH" | "ADVANCE") {
        1.0
    } else {
        0.72
    };
    let amp = w * stride_scale;
    let strafe = strafe_ratio.clamp(-1.0, 1.0);

    let mut out = pose;
    // Slight knee bend & rhythm bob keeps the planted stance foot grounded during the step cycle
    out.hip_offset_y += (-0.014 + 0.016 * (phase_rad * 2.0).cos()) * amp;
    out.left_hip_euler[0] += 0.24 * s * amp;
    out.right_hip_euler[0] -= 0.24 * s * amp;
    out.left_hip_euler[2] -= 0.10 * strafe.abs() * left_lift * amp;
    out.right_hip_euler[2] += 0.10 * strafe.abs() * right_lift * amp;
    out.left_knee_pitch_rad -= 0.26 * left_lift * amp;
    out.right_knee_pitch_rad -= 0.26 * right_lift * amp;

    // Natural counter-rotation in waist and guard arms
    out.torso_roll_rad += -0.05 * strafe * amp + 0.03 * s * amp;
    out.waist_euler[1] -= 0.10 * s * amp;
    out.left_arm_euler[0] -= 0.08 * s * amp;
    out.right_arm_euler[0] += 0.08 * s * amp;

    clamp_standing_pose_rom(out)
}

/// Subtle combat breathing & guard micro-rhythm applied when stationary during live/replay frames.
pub fn apply_idle_combat_rhythm(pose: EnemyPoseSpec, label: &str, elapsed_s: f32, weight: f32) -> EnemyPoseSpec {
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-3 || label == "NEUTRALIZED" {
        return pose;
    }
    let breath = (elapsed_s * 3.1).sin();
    let sway = (elapsed_s * 1.7).sin();
    let mut out = pose;
    out.hip_offset_y += -0.005 * breath.abs() * w;
    out.waist_euler[0] += -0.014 * breath * w;
    out.torso_yaw_rad += 0.016 * sway * w;
    out.left_arm_euler[0] += 0.018 * breath * w;
    out.right_arm_euler[0] += 0.018 * breath * w;
    clamp_standing_pose_rom(out)
}

/// Root entity of an enemy's 3D humanoid rig.
#[derive(Component, Debug, Clone)]
pub struct EnemyVisualRoot {
    pub enemy_id: EntityId,
    pub profile: EnemyProfile,
    pub body_material: Handle<StandardMaterial>,
    pub current_srgb: [f32; 3],
    pub current_emissive: [f32; 3],
    pub current_pose: EnemyPoseSpec,
    pub gait: LocomotionGaitState,
    pub was_downed: bool,
    pub downed_progress: f32,
    pub fall_start_pose: EnemyPoseSpec,
}

/// Pelvis/hip whole-body pose pivot child of [`EnemyVisualRoot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyPosePivot {
    pub enemy_id: EntityId,
}

/// Upper torso / waist twist joint child of [`EnemyPosePivot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyTorsoJoint {
    pub enemy_id: EntityId,
}

/// Head & neck joint child of [`EnemyTorsoJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyHeadJoint {
    pub enemy_id: EntityId,
}

/// Left or right shoulder joint child of [`EnemyTorsoJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyArmJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Left or right elbow joint child of [`EnemyArmJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyElbowJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Left or right hip joint child of [`EnemyPosePivot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyHipJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Left or right knee joint child of [`EnemyHipJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyKneeJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Left or right ankle joint child of [`EnemyKneeJoint`] keeping planted boots level on the tatami.
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyAnkleJoint {
    pub enemy_id: EntityId,
    pub is_left: bool,
}

/// Visual hand-shape toggle child of [`EnemyElbowJoint`] (`OpenPalm` vs `Fist`).
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyHandVisual {
    pub enemy_id: EntityId,
    pub is_left: bool,
    pub shape: HandShape,
}

/// Visual 3D weapon assembly attached to an enemy's right [`EnemyElbowJoint`].
/// Toggled live and in replay according to [`EnemyProfile::weapon`]; hidden on `Unarmed`.
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyWeaponVisual {
    pub enemy_id: EntityId,
    pub weapon: EnemyWeapon,
}

/// Floor highlight ring child under an enemy that is visible when selected as `player.target_id`.
#[derive(Component, Debug, Clone, Copy)]
pub struct EnemyTargetHighlight {
    pub enemy_id: EntityId,
}

/// Root entity of the player's 3D humanoid rig (shown in 3rd-person and 3D Replay modes).
#[derive(Component, Debug, Clone)]
pub struct PlayerVisualRoot {
    pub body_material: Handle<StandardMaterial>,
    pub current_pose: EnemyPoseSpec,
    pub gait: LocomotionGaitState,
}

/// Pelvis/hip whole-body pose pivot child of [`PlayerVisualRoot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerPosePivot;

/// Upper torso / waist twist joint child of [`PlayerPosePivot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerTorsoJoint;

/// Head & neck joint child of [`PlayerTorsoJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerHeadJoint;

/// Left or right shoulder joint child of [`PlayerTorsoJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerArmJoint {
    pub is_left: bool,
}

/// Left or right elbow joint child of [`PlayerArmJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerElbowJoint {
    pub is_left: bool,
}

/// Left or right hip joint child of [`PlayerPosePivot`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerHipJoint {
    pub is_left: bool,
}

/// Left or right knee joint child of [`PlayerHipJoint`].
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerKneeJoint {
    pub is_left: bool,
}

/// Left or right ankle joint child of [`PlayerKneeJoint`] keeping planted boots level on the tatami.
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerAnkleJoint {
    pub is_left: bool,
}

/// Visual hand-shape toggle child of [`PlayerElbowJoint`] (`OpenPalm` vs `Fist`).
#[derive(Component, Debug, Clone, Copy)]
pub struct PlayerHandVisual {
    pub is_left: bool,
    pub shape: HandShape,
}

#[derive(Clone, Copy)]
enum RigJointOwner {
    Enemy(EntityId),
    Player,
}

/// Builds a flat-shaded Bevy 0.15 `Mesh` from indexed `TriangleList` geometry via
/// `duplicate_vertices()` + `compute_flat_normals()`.
pub fn build_flat_shaded_mesh(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Mesh {
    let uvs = vec![[0.0, 0.0]; positions.len()];
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh.duplicate_vertices();
    mesh.compute_flat_normals();
    mesh
}

/// Builds a closed, flat-shaded multi-ring faceted prism/frustum ordered bottom-to-top.
///
/// Each entry in `rings` is `(y, rx, rz, z_offset)`. Cross-sections are `sides`-sided polygons
/// with outward-facing CCW triangles and flat top/bottom end caps.
pub fn build_lofted_prism(
    sides: usize,
    rings: &[(f32, f32, f32, f32)],
    phase_offset_rad: f32,
) -> Mesh {
    assert!(sides >= 3, "prism must have at least 3 sides");
    assert!(rings.len() >= 2, "prism must have at least 2 rings");

    let mut positions = Vec::with_capacity(rings.len() * sides + 2);
    for &(y, rx, rz, z_off) in rings {
        for k in 0..sides {
            let theta = phase_offset_rad + (k as f32) * TAU / (sides as f32);
            positions.push([rx * theta.cos(), y, z_off + rz * theta.sin()]);
        }
    }

    let bot_center_idx = positions.len() as u32;
    positions.push([0.0, rings[0].0, rings[0].3]);
    let top_ring = rings[rings.len() - 1];
    let top_center_idx = positions.len() as u32;
    positions.push([0.0, top_ring.0, top_ring.3]);

    let mut indices = Vec::with_capacity((rings.len() - 1) * sides * 6 + sides * 6);
    let idx = |ring: usize, side: usize| -> u32 { (ring * sides + (side % sides)) as u32 };

    for r in 0..(rings.len() - 1) {
        for k in 0..sides {
            let a = idx(r, k);
            let b = idx(r, k + 1);
            let c = idx(r + 1, k + 1);
            let d = idx(r + 1, k);
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }

    let last = rings.len() - 1;
    for k in 0..sides {
        indices.extend_from_slice(&[bot_center_idx, idx(0, k), idx(0, k + 1)]);
        indices.extend_from_slice(&[top_center_idx, idx(last, k + 1), idx(last, k)]);
    }

    build_flat_shaded_mesh(positions, indices)
}

/// Builds a compact faceted polyhedral joint connector (for shoulders, elbows, hips, knees).
pub fn build_joint_polyhedron(sides: usize, rx: f32, ry: f32, rz: f32) -> Mesh {
    let phase = std::f32::consts::PI / (sides as f32);
    build_lofted_prism(
        sides,
        &[
            (-ry, rx * 0.40, rz * 0.40, 0.0),
            (0.0, rx, rz, 0.0),
            (ry, rx * 0.40, rz * 0.40, 0.0),
        ],
        phase,
    )
}

/// Builds an angular faceted chest crest badge pointing outward along `-Z`.
fn build_crest_emblem_mesh() -> Mesh {
    build_lofted_prism(
        4,
        &[
            (-0.085, 0.052, 0.018, 0.0),
            (0.0, 0.082, 0.026, -0.008),
            (0.085, 0.068, 0.020, 0.0),
        ],
        FRAC_PI_4,
    )
}

/// Shared flat-shaded VF1 low-poly mesh & contrast material handles so spawning/resetting creates
/// zero duplicate GPU meshes.
#[derive(Resource, Clone)]
pub struct HumanoidMeshAssets {
    pub pelvis_mesh: Handle<Mesh>,
    pub belt_mesh: Handle<Mesh>,
    pub torso_mesh: Handle<Mesh>,
    pub crest_mesh: Handle<Mesh>,
    pub head_mesh: Handle<Mesh>,
    pub visor_mesh: Handle<Mesh>,
    pub upper_arm_mesh: Handle<Mesh>,
    pub forearm_mesh: Handle<Mesh>,
    pub fist_mesh: Handle<Mesh>,
    pub open_palm_mesh: Handle<Mesh>,
    pub thumb_mesh: Handle<Mesh>,
    pub thigh_mesh: Handle<Mesh>,
    pub shin_mesh: Handle<Mesh>,
    pub foot_mesh: Handle<Mesh>,
    pub shoulder_joint_mesh: Handle<Mesh>,
    pub elbow_joint_mesh: Handle<Mesh>,
    pub hip_joint_mesh: Handle<Mesh>,
    pub knee_joint_mesh: Handle<Mesh>,
    pub weapon_blunt_grip_mesh: Handle<Mesh>,
    pub weapon_blunt_barrel_mesh: Handle<Mesh>,
    pub weapon_bladed_handle_mesh: Handle<Mesh>,
    pub weapon_bladed_guard_mesh: Handle<Mesh>,
    pub weapon_bladed_blade_mesh: Handle<Mesh>,
    pub weapon_firearm_grip_mesh: Handle<Mesh>,
    pub weapon_firearm_slide_mesh: Handle<Mesh>,
    pub target_ring_mesh: Handle<Mesh>,
    pub dark_trim_mat: Handle<StandardMaterial>,
    pub trousers_mat: Handle<StandardMaterial>,
    pub skin_mat: Handle<StandardMaterial>,
    pub weapon_grip_mat: Handle<StandardMaterial>,
    pub weapon_wood_mat: Handle<StandardMaterial>,
    pub weapon_steel_mat: Handle<StandardMaterial>,
    pub weapon_gunmetal_mat: Handle<StandardMaterial>,
    pub target_ring_mat: Handle<StandardMaterial>,
}

impl HumanoidMeshAssets {
    pub fn new(
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Self {
        // 8-sided tapered pelvis (waist belt down to hip base)
        let pelvis_mesh = build_lofted_prism(
            8,
            &[
                (-0.075, 0.125, 0.095, 0.0),
                (0.015, 0.155, 0.112, 0.0),
                (0.105, 0.160, 0.115, 0.0),
            ],
            FRAC_PI_8,
        );

        // Crisp 8-sided martial arts obi / belt
        let belt_mesh = build_lofted_prism(
            8,
            &[
                (0.060, 0.168, 0.122, 0.0),
                (0.115, 0.170, 0.124, 0.0),
            ],
            FRAC_PI_8,
        );

        // 8-sided V-taper VF1 chest & gi jacket (origin at waist joint y = 0.0)
        let torso_mesh = build_lofted_prism(
            8,
            &[
                (0.00, 0.155, 0.110, 0.0),
                (0.18, 0.195, 0.126, -0.008),
                (0.36, 0.238, 0.142, -0.016),
                (0.46, 0.188, 0.115, 0.0),
            ],
            FRAC_PI_8,
        );

        let crest_mesh = build_crest_emblem_mesh();

        // Angular faceted head + neck with chiseled jawline & brow ridge (origin at neck base y = 0.0)
        let head_mesh = build_lofted_prism(
            8,
            &[
                (0.00, 0.062, 0.064, 0.0),
                (0.065, 0.058, 0.060, 0.0),
                (0.105, 0.092, 0.108, -0.018),
                (0.205, 0.106, 0.118, -0.022),
                (0.275, 0.096, 0.110, 0.004),
                (0.315, 0.058, 0.068, 0.010),
            ],
            FRAC_PI_8,
        );

        // Angular faceted brow / visor band on local -Z
        let visor_mesh = build_lofted_prism(
            4,
            &[
                (-0.024, 0.116, 0.044, 0.0),
                (0.024, 0.124, 0.048, -0.006),
            ],
            FRAC_PI_4,
        );

        // 6-sided tapered upper arm (origin at shoulder y = 0.0 down to elbow y = -0.26)
        let upper_arm_mesh = build_lofted_prism(
            6,
            &[
                (-UPPER_ARM_LEN_M, 0.054, 0.054, 0.0),
                (-0.10, 0.076, 0.076, 0.0),
                (0.00, 0.072, 0.072, 0.0),
            ],
            FRAC_PI_6,
        );

        // 6-sided muscular tapered forearm (origin at elbow y = 0.0 down to wrist y = -0.24)
        let forearm_mesh = build_lofted_prism(
            6,
            &[
                (-FOREARM_LEN_M, 0.042, 0.040, 0.0),
                (-0.07, 0.064, 0.064, -0.004),
                (0.00, 0.056, 0.056, 0.0),
            ],
            FRAC_PI_6,
        );

        // Angular chiseled fighting glove / clenched fist
        let fist_mesh = build_lofted_prism(
            6,
            &[
                (-0.055, 0.044, 0.046, -0.004),
                (-0.015, 0.056, 0.062, -0.008),
                (0.035, 0.046, 0.044, 0.0),
            ],
            FRAC_PI_6,
        );

        // Flat, wide, extended open-palm + 4-finger blade for Krav Maga ready/defense/palm-heel states
        let open_palm_mesh = build_lofted_prism(
            6,
            &[
                (-0.165, 0.040, 0.009, 0.0),
                (-0.088, 0.056, 0.015, 0.0),
                (-0.028, 0.052, 0.018, 0.0),
                (0.005, 0.038, 0.020, 0.0),
            ],
            FRAC_PI_6,
        );

        // Distinct faceted thumb prism attached to the medial side of the open palm
        let thumb_mesh = build_lofted_prism(
            4,
            &[
                (-0.072, 0.012, 0.011, 0.0),
                (-0.034, 0.017, 0.015, 0.0),
                (0.004, 0.018, 0.016, 0.0),
            ],
            FRAC_PI_4,
        );

        // 6-sided tapered thigh (origin at hip y = 0.0 down to knee y = -0.40)
        let thigh_mesh = build_lofted_prism(
            6,
            &[
                (-THIGH_LEN_M, 0.066, 0.068, 0.0),
                (-0.16, 0.092, 0.094, 0.0),
                (0.00, 0.096, 0.098, 0.0),
            ],
            FRAC_PI_6,
        );

        // 6-sided tapered shin with calf ridge (origin at knee y = 0.0 down to ankle y = -0.39)
        let shin_mesh = build_lofted_prism(
            6,
            &[
                (-SHIN_LEN_M, 0.048, 0.050, 0.0),
                (-0.13, 0.076, 0.082, 0.010),
                (0.00, 0.068, 0.068, 0.0),
            ],
            FRAC_PI_6,
        );

        // Angular wedge boot/foot extending forward (-Z) from ankle y = 0.0 to sole y = -0.07
        let foot_mesh = build_lofted_prism(
            4,
            &[
                (-0.070, 0.062, 0.125, -0.055),
                (-0.030, 0.058, 0.105, -0.040),
                (0.010, 0.052, 0.062, 0.0),
            ],
            FRAC_PI_4,
        );

        let shoulder_joint_mesh = build_joint_polyhedron(8, 0.074, 0.068, 0.074);
        let elbow_joint_mesh = build_joint_polyhedron(6, 0.058, 0.054, 0.058);
        let hip_joint_mesh = build_joint_polyhedron(8, 0.094, 0.078, 0.094);
        let knee_joint_mesh = build_joint_polyhedron(6, 0.070, 0.062, 0.070);

        // VF1 flat-shaded Blunt weapon (baseball bat / heavy pipe) lofted along +Y
        let weapon_blunt_grip_mesh = build_lofted_prism(
            8,
            &[
                (-0.07, 0.028, 0.028, 0.0),
                (-0.04, 0.020, 0.020, 0.0),
                (0.18, 0.020, 0.020, 0.0),
            ],
            FRAC_PI_8,
        );
        let weapon_blunt_barrel_mesh = build_lofted_prism(
            8,
            &[
                (0.18, 0.021, 0.021, 0.0),
                (0.36, 0.032, 0.032, 0.0),
                (0.68, 0.042, 0.042, 0.0),
                (0.73, 0.030, 0.030, 0.0),
            ],
            FRAC_PI_8,
        );

        // VF1 flat-shaded Bladed weapon (combat knife) lofted along +Y
        let weapon_bladed_handle_mesh = build_lofted_prism(
            6,
            &[
                (-0.075, 0.017, 0.024, 0.0),
                (0.00, 0.019, 0.026, 0.0),
                (0.075, 0.018, 0.025, 0.0),
            ],
            FRAC_PI_6,
        );
        let weapon_bladed_guard_mesh = build_lofted_prism(
            4,
            &[
                (0.072, 0.022, 0.052, 0.0),
                (0.098, 0.022, 0.052, 0.0),
            ],
            FRAC_PI_4,
        );
        let weapon_bladed_blade_mesh = build_lofted_prism(
            4,
            &[
                (0.096, 0.009, 0.034, -0.004),
                (0.28, 0.008, 0.030, -0.006),
                (0.38, 0.003, 0.004, -0.014),
            ],
            FRAC_PI_4,
        );

        // VF1 flat-shaded Firearm (tactical handgun): angled polymer grip + blocky steel slide
        let weapon_firearm_grip_mesh = build_lofted_prism(
            4,
            &[
                (-0.095, 0.020, 0.030, 0.0),
                (0.025, 0.021, 0.032, 0.0),
            ],
            FRAC_PI_4,
        );
        let weapon_firearm_slide_mesh = build_lofted_prism(
            6,
            &[
                (-0.035, 0.022, 0.026, 0.0),
                (0.18, 0.022, 0.026, 0.0),
                (0.23, 0.017, 0.020, 0.0),
            ],
            FRAC_PI_6,
        );

        Self {
            pelvis_mesh: meshes.add(pelvis_mesh),
            belt_mesh: meshes.add(belt_mesh),
            torso_mesh: meshes.add(torso_mesh),
            crest_mesh: meshes.add(crest_mesh),
            head_mesh: meshes.add(head_mesh),
            visor_mesh: meshes.add(visor_mesh),
            upper_arm_mesh: meshes.add(upper_arm_mesh),
            forearm_mesh: meshes.add(forearm_mesh),
            fist_mesh: meshes.add(fist_mesh),
            open_palm_mesh: meshes.add(open_palm_mesh),
            thumb_mesh: meshes.add(thumb_mesh),
            thigh_mesh: meshes.add(thigh_mesh),
            shin_mesh: meshes.add(shin_mesh),
            foot_mesh: meshes.add(foot_mesh),
            shoulder_joint_mesh: meshes.add(shoulder_joint_mesh),
            elbow_joint_mesh: meshes.add(elbow_joint_mesh),
            hip_joint_mesh: meshes.add(hip_joint_mesh),
            knee_joint_mesh: meshes.add(knee_joint_mesh),
            weapon_blunt_grip_mesh: meshes.add(weapon_blunt_grip_mesh),
            weapon_blunt_barrel_mesh: meshes.add(weapon_blunt_barrel_mesh),
            weapon_bladed_handle_mesh: meshes.add(weapon_bladed_handle_mesh),
            weapon_bladed_guard_mesh: meshes.add(weapon_bladed_guard_mesh),
            weapon_bladed_blade_mesh: meshes.add(weapon_bladed_blade_mesh),
            weapon_firearm_grip_mesh: meshes.add(weapon_firearm_grip_mesh),
            weapon_firearm_slide_mesh: meshes.add(weapon_firearm_slide_mesh),
            target_ring_mesh: meshes.add(Annulus::new(0.36, 0.44)),
            dark_trim_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.10, 0.12, 0.15),
                perceptual_roughness: 0.48,
                metallic: 0.25,
                ..default()
            }),
            trousers_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.14, 0.17, 0.23),
                perceptual_roughness: 0.72,
                metallic: 0.05,
                ..default()
            }),
            skin_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.84, 0.67, 0.54),
                perceptual_roughness: 0.62,
                metallic: 0.02,
                ..default()
            }),
            weapon_grip_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.11, 0.12, 0.15),
                perceptual_roughness: 0.78,
                metallic: 0.08,
                ..default()
            }),
            weapon_wood_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.70, 0.49, 0.26),
                perceptual_roughness: 0.56,
                metallic: 0.05,
                ..default()
            }),
            weapon_steel_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.80, 0.85, 0.92),
                perceptual_roughness: 0.24,
                metallic: 0.78,
                ..default()
            }),
            weapon_gunmetal_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(0.34, 0.39, 0.46),
                perceptual_roughness: 0.34,
                metallic: 0.66,
                ..default()
            }),
            target_ring_mat: materials.add(StandardMaterial {
                base_color: Color::srgb(1.0, 0.86, 0.18),
                emissive: bevy::color::LinearRgba::rgb(0.85, 0.65, 0.05),
                unlit: true,
                cull_mode: None,
                ..default()
            }),
        }
    }
}

/// Local transform of the firearm polymer grip inside the right-hand weapon anchor:
/// top of grip (`y=+0.025`) seats cleanly into the underside of the slide (`z ≈ -0.039`),
/// while the grip butt (`y=-0.095`) extends downward (`+Z`) and ergonomically back (`+Y`).
pub fn firearm_grip_local_transform() -> Transform {
    Transform::from_xyz(0.0, 0.0, -0.015)
        .with_rotation(Quat::from_rotation_x(-FRAC_PI_2 - 0.22))
}

/// Local transform of the firearm slide/barrel inside the right-hand weapon anchor:
/// seated upright on top of the fist (`-Z`) with muzzle projecting straight along `-Y`.
pub fn firearm_slide_local_transform() -> Transform {
    Transform::from_xyz(0.0, -0.02, -0.044).with_rotation(Quat::from_rotation_x(PI))
}

/// Shared builder for spawning the multi-segment VF1 humanoid rig under a root entity.
///
/// Inserts `Enemy*Joint` components for [`RigJointOwner::Enemy`] or `Player*Joint` components
/// for [`RigJointOwner::Player`] so real-time & replay animation drives each rig independently.
fn spawn_vf1_rig_hierarchy(
    root: &mut ChildBuilder,
    assets: &HumanoidMeshAssets,
    body_mat: Handle<StandardMaterial>,
    role_mat: Option<Handle<StandardMaterial>>,
    pose: &EnemyPoseSpec,
    initial_weapon: EnemyWeapon,
    owner: RigJointOwner,
) {
    let mut pivot_cmd = root.spawn((
        Transform::from_translation(pose.pivot_translation()).with_rotation(pose.pivot_rotation()),
        Visibility::Inherited,
    ));
    match owner {
        RigJointOwner::Enemy(id) => {
            pivot_cmd.insert(EnemyPosePivot { enemy_id: id });
        }
        RigJointOwner::Player => {
            pivot_cmd.insert(PlayerPosePivot);
        }
    }

    pivot_cmd.with_children(|pivot| {
        // Pelvis (trousers) + dark obi belt
        pivot.spawn((
            Mesh3d(assets.pelvis_mesh.clone()),
            MeshMaterial3d(assets.trousers_mat.clone()),
            Transform::IDENTITY,
        ));
        pivot.spawn((
            Mesh3d(assets.belt_mesh.clone()),
            MeshMaterial3d(assets.dark_trim_mat.clone()),
            Transform::IDENTITY,
        ));

        // Left & Right Hip -> Thigh -> Knee -> Shin -> Ankle -> Foot
        for (is_left, hip_x, hip_rot, knee_rot, ankle_rot) in [
            (
                true,
                -HIP_PIVOT_X,
                pose.left_hip_rotation(),
                pose.left_knee_rotation(),
                pose.left_ankle_rotation(),
            ),
            (
                false,
                HIP_PIVOT_X,
                pose.right_hip_rotation(),
                pose.right_knee_rotation(),
                pose.right_ankle_rotation(),
            ),
        ] {
            let mut hip_cmd = pivot.spawn((
                Transform::from_xyz(hip_x, HIP_PIVOT_Y, 0.0).with_rotation(hip_rot),
                Visibility::Inherited,
            ));
            match owner {
                RigJointOwner::Enemy(id) => {
                    hip_cmd.insert(EnemyHipJoint {
                        enemy_id: id,
                        is_left,
                    });
                }
                RigJointOwner::Player => {
                    hip_cmd.insert(PlayerHipJoint { is_left });
                }
            }
            hip_cmd.with_children(|hip| {
                hip.spawn((
                    Mesh3d(assets.hip_joint_mesh.clone()),
                    MeshMaterial3d(assets.trousers_mat.clone()),
                    Transform::IDENTITY,
                ));
                hip.spawn((
                    Mesh3d(assets.thigh_mesh.clone()),
                    MeshMaterial3d(assets.trousers_mat.clone()),
                    Transform::IDENTITY,
                ));

                let mut knee_cmd = hip.spawn((
                    Transform::from_xyz(0.0, -THIGH_LEN_M, 0.0).with_rotation(knee_rot),
                    Visibility::Inherited,
                ));
                match owner {
                    RigJointOwner::Enemy(id) => {
                        knee_cmd.insert(EnemyKneeJoint {
                            enemy_id: id,
                            is_left,
                        });
                    }
                    RigJointOwner::Player => {
                        knee_cmd.insert(PlayerKneeJoint { is_left });
                    }
                }
                knee_cmd.with_children(|knee| {
                    knee.spawn((
                        Mesh3d(assets.knee_joint_mesh.clone()),
                        MeshMaterial3d(assets.trousers_mat.clone()),
                        Transform::IDENTITY,
                    ));
                    knee.spawn((
                        Mesh3d(assets.shin_mesh.clone()),
                        MeshMaterial3d(assets.trousers_mat.clone()),
                        Transform::IDENTITY,
                    ));
                    let mut ankle_cmd = knee.spawn((
                        Transform::from_xyz(0.0, -SHIN_LEN_M, 0.0).with_rotation(ankle_rot),
                        Visibility::Inherited,
                    ));
                    match owner {
                        RigJointOwner::Enemy(id) => {
                            ankle_cmd.insert(EnemyAnkleJoint {
                                enemy_id: id,
                                is_left,
                            });
                        }
                        RigJointOwner::Player => {
                            ankle_cmd.insert(PlayerAnkleJoint { is_left });
                        }
                    }
                    ankle_cmd.with_children(|ankle| {
                        ankle.spawn((
                            Mesh3d(assets.foot_mesh.clone()),
                            MeshMaterial3d(assets.dark_trim_mat.clone()),
                            Transform::IDENTITY,
                        ));
                    });
                });
            });
        }

        // Upper Torso / Waist twist joint -> Torso + Crest + Head + Arms
        let mut torso_cmd = pivot.spawn((
            Transform::from_xyz(0.0, WAIST_PIVOT_Y, 0.0).with_rotation(pose.waist_rotation()),
            Visibility::Inherited,
        ));
        match owner {
            RigJointOwner::Enemy(id) => {
                torso_cmd.insert(EnemyTorsoJoint { enemy_id: id });
            }
            RigJointOwner::Player => {
                torso_cmd.insert(PlayerTorsoJoint);
            }
        }

        torso_cmd.with_children(|torso| {
            torso.spawn((
                Mesh3d(assets.torso_mesh.clone()),
                MeshMaterial3d(body_mat.clone()),
                Transform::IDENTITY,
            ));
            if let Some(ref crest_mat) = role_mat {
                torso.spawn((
                    Mesh3d(assets.crest_mesh.clone()),
                    MeshMaterial3d(crest_mat.clone()),
                    Transform::from_xyz(0.0, 0.29, -0.145),
                ));
            }

            // Head & Neck + Visor
            let mut head_cmd = torso.spawn((
                Transform::from_xyz(0.0, HEAD_PIVOT_Y, 0.0).with_rotation(pose.head_rotation()),
                Visibility::Inherited,
            ));
            match owner {
                RigJointOwner::Enemy(id) => {
                    head_cmd.insert(EnemyHeadJoint { enemy_id: id });
                }
                RigJointOwner::Player => {
                    head_cmd.insert(PlayerHeadJoint);
                }
            }
            head_cmd.with_children(|head| {
                head.spawn((
                    Mesh3d(assets.head_mesh.clone()),
                    MeshMaterial3d(assets.skin_mat.clone()),
                    Transform::IDENTITY,
                ));
                head.spawn((
                    Mesh3d(assets.visor_mesh.clone()),
                    MeshMaterial3d(assets.dark_trim_mat.clone()),
                    Transform::from_xyz(0.0, 0.195, -0.112),
                ));
            });

            // Left & Right Shoulder -> Upper Arm -> Elbow -> Forearm + Fist
            for (is_left, shoulder_x, arm_rot, elbow_rot) in [
                (true, -SHOULDER_PIVOT_X, pose.left_arm_rotation(), pose.left_elbow_rotation()),
                (false, SHOULDER_PIVOT_X, pose.right_arm_rotation(), pose.right_elbow_rotation()),
            ] {
                let mut shoulder_cmd = torso.spawn((
                    Transform::from_xyz(shoulder_x, SHOULDER_PIVOT_Y, 0.0).with_rotation(arm_rot),
                    Visibility::Inherited,
                ));
                match owner {
                    RigJointOwner::Enemy(id) => {
                        shoulder_cmd.insert(EnemyArmJoint {
                            enemy_id: id,
                            is_left,
                        });
                    }
                    RigJointOwner::Player => {
                        shoulder_cmd.insert(PlayerArmJoint { is_left });
                    }
                }
                shoulder_cmd.with_children(|shoulder| {
                    shoulder.spawn((
                        Mesh3d(assets.shoulder_joint_mesh.clone()),
                        MeshMaterial3d(body_mat.clone()),
                        Transform::IDENTITY,
                    ));
                    shoulder.spawn((
                        Mesh3d(assets.upper_arm_mesh.clone()),
                        MeshMaterial3d(body_mat.clone()),
                        Transform::IDENTITY,
                    ));

                    let mut elbow_cmd = shoulder.spawn((
                        Transform::from_xyz(0.0, -UPPER_ARM_LEN_M, 0.0).with_rotation(elbow_rot),
                        Visibility::Inherited,
                    ));
                    match owner {
                        RigJointOwner::Enemy(id) => {
                            elbow_cmd.insert(EnemyElbowJoint {
                                enemy_id: id,
                                is_left,
                            });
                        }
                        RigJointOwner::Player => {
                            elbow_cmd.insert(PlayerElbowJoint { is_left });
                        }
                    }
                    elbow_cmd.with_children(|elbow| {
                        elbow.spawn((
                            Mesh3d(assets.elbow_joint_mesh.clone()),
                            MeshMaterial3d(assets.skin_mat.clone()),
                            Transform::IDENTITY,
                        ));
                        elbow.spawn((
                            Mesh3d(assets.forearm_mesh.clone()),
                            MeshMaterial3d(assets.skin_mat.clone()),
                            Transform::IDENTITY,
                        ));

                        let initial_shape = match owner {
                            RigJointOwner::Player => HandShape::OpenPalm,
                            RigJointOwner::Enemy(_) => HandShape::Fist,
                        };

                        // Clenched fist visual (shown during punch strikes & enemy fighting states)
                        let mut fist_cmd = elbow.spawn((
                            Mesh3d(assets.fist_mesh.clone()),
                            MeshMaterial3d(assets.dark_trim_mat.clone()),
                            Transform::from_xyz(0.0, FIST_TIP_OFFSET_Y, 0.0),
                            if initial_shape == HandShape::Fist {
                                Visibility::Inherited
                            } else {
                                Visibility::Hidden
                            },
                        ));
                        match owner {
                            RigJointOwner::Enemy(id) => {
                                fist_cmd.insert(EnemyHandVisual {
                                    enemy_id: id,
                                    is_left,
                                    shape: HandShape::Fist,
                                });
                            }
                            RigJointOwner::Player => {
                                fist_cmd.insert(PlayerHandVisual {
                                    is_left,
                                    shape: HandShape::Fist,
                                });
                            }
                        }

                        // Open-palm defensive/ready hand visual (wrist dorsiflexed so palm faces threat & fingers point up)
                        let mut palm_cmd = elbow.spawn((
                            Transform::from_xyz(0.0, -FOREARM_LEN_M, 0.0)
                                .with_rotation(Quat::from_rotation_x(0.85)),
                            if initial_shape == HandShape::OpenPalm {
                                Visibility::Inherited
                            } else {
                                Visibility::Hidden
                            },
                        ));
                        match owner {
                            RigJointOwner::Enemy(id) => {
                                palm_cmd.insert(EnemyHandVisual {
                                    enemy_id: id,
                                    is_left,
                                    shape: HandShape::OpenPalm,
                                });
                            }
                            RigJointOwner::Player => {
                                palm_cmd.insert(PlayerHandVisual {
                                    is_left,
                                    shape: HandShape::OpenPalm,
                                });
                            }
                        }
                        palm_cmd.with_children(|palm| {
                            palm.spawn((
                                Mesh3d(assets.open_palm_mesh.clone()),
                                MeshMaterial3d(assets.skin_mat.clone()),
                                Transform::IDENTITY,
                            ));
                            let thumb_x = if is_left { 0.052 } else { -0.052 };
                            let thumb_rot = Quat::from_rotation_z(if is_left { 0.62 } else { -0.62 });
                            palm.spawn((
                                Mesh3d(assets.thumb_mesh.clone()),
                                MeshMaterial3d(assets.skin_mat.clone()),
                                Transform::from_xyz(thumb_x, -0.042, -0.004)
                                    .with_rotation(thumb_rot),
                            ));
                        });

                        // Right-hand 3D weapon assemblies for enemies (visibility synchronized with EnemyProfile.weapon)
                        if let RigJointOwner::Enemy(enemy_id) = owner {
                            if !is_left {
                                // 1. Blunt (Baseball Bat / Steel Pipe): rises from top of clenched fist angled slightly forward
                                elbow
                                    .spawn((
                                        EnemyWeaponVisual {
                                            enemy_id,
                                            weapon: EnemyWeapon::Blunt,
                                        },
                                        Transform::from_xyz(0.0, FIST_TIP_OFFSET_Y, 0.0)
                                            .with_rotation(Quat::from_rotation_x(-FRAC_PI_2 - 0.28)),
                                        if initial_weapon == EnemyWeapon::Blunt {
                                            Visibility::Inherited
                                        } else {
                                            Visibility::Hidden
                                        },
                                    ))
                                    .with_children(|w| {
                                        w.spawn((
                                            Mesh3d(assets.weapon_blunt_grip_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_grip_mat.clone()),
                                            Transform::IDENTITY,
                                        ));
                                        w.spawn((
                                            Mesh3d(assets.weapon_blunt_barrel_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_wood_mat.clone()),
                                            Transform::IDENTITY,
                                        ));
                                    });

                                // 2. Bladed (Combat Knife): forward saber grip projecting along forearm/aim axis
                                elbow
                                    .spawn((
                                        EnemyWeaponVisual {
                                            enemy_id,
                                            weapon: EnemyWeapon::Bladed,
                                        },
                                        Transform::from_xyz(0.0, FIST_TIP_OFFSET_Y, 0.0)
                                            .with_rotation(Quat::from_rotation_x(-2.38)),
                                        if initial_weapon == EnemyWeapon::Bladed {
                                            Visibility::Inherited
                                        } else {
                                            Visibility::Hidden
                                        },
                                    ))
                                    .with_children(|w| {
                                        w.spawn((
                                            Mesh3d(assets.weapon_bladed_handle_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_grip_mat.clone()),
                                            Transform::IDENTITY,
                                        ));
                                        w.spawn((
                                            Mesh3d(assets.weapon_bladed_guard_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_gunmetal_mat.clone()),
                                            Transform::IDENTITY,
                                        ));
                                        w.spawn((
                                            Mesh3d(assets.weapon_bladed_blade_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_steel_mat.clone()),
                                            Transform::IDENTITY,
                                        ));
                                    });

                                // 3. Firearm (Tactical Handgun): grip inside fist (+Z), slide upright on top (-Z) pointing straight along -Y
                                elbow
                                    .spawn((
                                        EnemyWeaponVisual {
                                            enemy_id,
                                            weapon: EnemyWeapon::Firearm,
                                        },
                                        Transform::from_xyz(0.0, FIST_TIP_OFFSET_Y, 0.0),
                                        if initial_weapon == EnemyWeapon::Firearm {
                                            Visibility::Inherited
                                        } else {
                                            Visibility::Hidden
                                        },
                                    ))
                                    .with_children(|w| {
                                        w.spawn((
                                            Mesh3d(assets.weapon_firearm_grip_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_grip_mat.clone()),
                                            firearm_grip_local_transform(),
                                        ));
                                        w.spawn((
                                            Mesh3d(assets.weapon_firearm_slide_mesh.clone()),
                                            MeshMaterial3d(assets.weapon_gunmetal_mat.clone()),
                                            firearm_slide_local_transform(),
                                        ));
                                    });
                            }
                        }
                    });
                });
            }
        });
    });
}

/// Spawns an articulated VF1-style flat-shaded 3D humanoid rig for `enemy`.
pub fn spawn_enemy_humanoid(
    commands: &mut Commands,
    materials: &mut Assets<StandardMaterial>,
    assets: &HumanoidMeshAssets,
    enemy: &Enemy,
    initial_transform: Transform,
) -> Entity {
    let spec = pose_and_style_for_enemy_profile_state(&enemy.state, enemy.profile);
    let body_mat = materials.add(StandardMaterial {
        base_color: spec.base_color(),
        emissive: bevy::color::LinearRgba::rgb(
            spec.emissive_linear[0],
            spec.emissive_linear[1],
            spec.emissive_linear[2],
        ),
        perceptual_roughness: 0.58,
        metallic: 0.08,
        ..default()
    });
    let role_mat = materials.add(StandardMaterial {
        base_color: role_accent_color(enemy.role),
        perceptual_roughness: 0.42,
        ..default()
    });

    let enemy_id = enemy.id;
    commands
        .spawn((
            EnemyVisualRoot {
                enemy_id,
                profile: enemy.profile,
                body_material: body_mat.clone(),
                current_srgb: spec.base_srgb,
                current_emissive: spec.emissive_linear,
                current_pose: spec.pose,
                gait: LocomotionGaitState {
                    prev_world_pos: Some(initial_transform.translation),
                    ..Default::default()
                },
                was_downed: spec.state_code == "NEUTRALIZED",
                downed_progress: if spec.state_code == "NEUTRALIZED" { 1.0 } else { 0.0 },
                fall_start_pose: spec.pose,
            },
            initial_transform,
            Visibility::Visible,
        ))
        .with_children(|root| {
            // Selected-target highlight ring on the dojo floor
            root.spawn((
                EnemyTargetHighlight { enemy_id },
                Mesh3d(assets.target_ring_mesh.clone()),
                MeshMaterial3d(assets.target_ring_mat.clone()),
                Transform::from_xyz(0.0, 0.025, 0.0)
                    .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                Visibility::Hidden,
            ));

            spawn_vf1_rig_hierarchy(
                root,
                assets,
                body_mat,
                Some(role_mat),
                &spec.pose,
                enemy.profile.weapon,
                RigJointOwner::Enemy(enemy_id),
            );
        })
        .id()
}

/// Spawns the player's VF1-style 3D humanoid rig in a martial arts guard stance
/// (visible in 3rd-person and 3D Replay views).
pub fn spawn_player_humanoid(
    commands: &mut Commands,
    materials: &mut Assets<StandardMaterial>,
    assets: &HumanoidMeshAssets,
    initial_transform: Transform,
) -> Entity {
    let body_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.22, 0.78, 0.62),
        emissive: bevy::color::LinearRgba::rgb(0.03, 0.14, 0.09),
        perceptual_roughness: 0.55,
        metallic: 0.10,
        ..default()
    });
    let guard_pose = player_guard_pose();

    commands
        .spawn((
            PlayerVisualRoot {
                body_material: body_mat.clone(),
                current_pose: guard_pose,
                gait: LocomotionGaitState {
                    prev_world_pos: Some(initial_transform.translation),
                    ..Default::default()
                },
            },
            initial_transform,
            Visibility::Visible,
        ))
        .with_children(|root| {
            spawn_vf1_rig_hierarchy(
                root,
                assets,
                body_mat,
                None,
                &guard_pose,
                EnemyWeapon::Unarmed,
                RigJointOwner::Player,
            );
        })
        .id()
}
