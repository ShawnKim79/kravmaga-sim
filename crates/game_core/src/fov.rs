//! Field of View (`±55°`), Blind Spot audio cues, and Body Block occlusion logic.

use crate::state::{EntityId, Vec2};
use crate::terrain::TerrainMap;

/// Player forward FOV half-angle in degrees (`±55°`, total `110°`).
pub const FOV_HALF_ANGLE_DEG: f32 = 55.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FovVisibility {
    InFov,
    OutOfFov,
}

/// Directional sector for blind-spot audio cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioSector {
    Left,
    Right,
    Rear,
}

/// Non-visual cues emitted by `OUT_OF_FOV` enemies.
#[derive(Debug, Clone, PartialEq)]
pub enum BlindSpotCue {
    Footstep {
        enemy_id: EntityId,
        sector: AudioSector,
        approaching_fast: bool,
    },
    TelegraphAudio {
        enemy_id: EntityId,
        sector: AudioSector,
    },
    InterceptWarning {
        enemy_id: EntityId,
        sector: AudioSector,
    },
}

/// Normalizes any angle in degrees to `[-180.0, 180.0]`.
pub fn normalize_angle_deg(angle_deg: f32) -> f32 {
    let mut a = (angle_deg + 180.0) % 360.0;
    if a < 0.0 {
        a += 360.0;
    }
    a - 180.0
}

/// Signed angular difference from `look_angle_deg` to `target_pos` in `[-180, 180]`.
pub fn relative_bearing_deg(player_pos: Vec2, look_angle_deg: f32, target_pos: Vec2) -> f32 {
    let target_angle = player_pos.angle_to_deg(target_pos);
    normalize_angle_deg(target_angle - look_angle_deg)
}

/// Classifies whether `target_pos` is within the player's `±55°` forward FOV.
pub fn classify_fov(player_pos: Vec2, look_angle_deg: f32, target_pos: Vec2) -> FovVisibility {
    if relative_bearing_deg(player_pos, look_angle_deg, target_pos).abs() <= FOV_HALF_ANGLE_DEG {
        FovVisibility::InFov
    } else {
        FovVisibility::OutOfFov
    }
}

/// Classifies visibility combining the `±55°` forward FOV cone with terrain line-of-sight (`blocks_los`).
pub fn classify_fov_with_los(
    player_pos: Vec2,
    look_angle_deg: f32,
    target_pos: Vec2,
    terrain: &TerrainMap,
) -> FovVisibility {
    if classify_fov(player_pos, look_angle_deg, target_pos) == FovVisibility::InFov
        && terrain.has_line_of_sight(player_pos, target_pos)
    {
        FovVisibility::InFov
    } else {
        FovVisibility::OutOfFov
    }
}

/// Maps an `OUT_OF_FOV` enemy's bearing to Left, Right, or Rear audio sector.
pub fn audio_sector(player_pos: Vec2, look_angle_deg: f32, target_pos: Vec2) -> AudioSector {
    let bearing = relative_bearing_deg(player_pos, look_angle_deg, target_pos);
    if bearing.abs() >= 135.0 {
        AudioSector::Rear
    } else if bearing > 0.0 {
        AudioSector::Left
    } else {
        AudioSector::Right
    }
}

/// Body Block rule: returns `true` if `candidate_pos` is behind `blocker_pos`
/// along the player's line of sight within `occlusion_half_angle_deg`.
pub fn is_body_blocked(
    player_pos: Vec2,
    blocker_pos: Vec2,
    candidate_pos: Vec2,
    occlusion_half_angle_deg: f32,
) -> bool {
    let dist_blocker = player_pos.distance(blocker_pos);
    let dist_candidate = player_pos.distance(candidate_pos);

    if dist_candidate <= dist_blocker || dist_blocker <= f32::EPSILON {
        return false;
    }

    let angle_blocker = player_pos.angle_to_deg(blocker_pos);
    let angle_candidate = player_pos.angle_to_deg(candidate_pos);
    let diff = normalize_angle_deg(angle_candidate - angle_blocker).abs();

    diff <= occlusion_half_angle_deg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fov_boundary_checks() {
        let p = Vec2::ZERO;
        assert_eq!(classify_fov(p, 0.0, Vec2::new(2.0, 0.0)), FovVisibility::InFov);
        assert_eq!(classify_fov(p, 0.0, Vec2::new(-2.0, 0.0)), FovVisibility::OutOfFov);
    }

    #[test]
    fn body_block_aligns_behind_blocker() {
        let p = Vec2::ZERO;
        let a = Vec2::new(1.5, 0.0);
        let b = Vec2::new(3.0, 0.1);
        assert!(is_body_blocked(p, a, b, 15.0));
        assert!(!is_body_blocked(p, b, a, 15.0));
    }

    #[test]
    fn classify_fov_with_los_blocks_sight_behind_tall_obstacle_but_not_low_furniture() {
        use crate::terrain::{ObstacleKind, ObstacleRect, TerrainPreset};

        let pillar = ObstacleRect::new(
            1,
            "Pillar",
            ObstacleKind::Pillar,
            Vec2::new(1.0, -0.4),
            Vec2::new(1.8, 0.4),
            2.4,
            true,
            true,
        );
        let table = ObstacleRect::new(
            2,
            "Table",
            ObstacleKind::Furniture,
            Vec2::new(1.0, -0.4),
            Vec2::new(1.8, 0.4),
            0.85,
            true,
            false,
        );

        let map_pillar = TerrainMap {
            preset: TerrainPreset::AlleyDeadEnd,
            bounds_min: Vec2::new(-5.0, -5.0),
            bounds_max: Vec2::new(5.0, 5.0),
            obstacles: vec![pillar],
            exits: Vec::new(),
            default_player_pos: Vec2::ZERO,
            default_player_look_deg: 0.0,
        };
        assert_eq!(
            classify_fov_with_los(Vec2::ZERO, 0.0, Vec2::new(3.0, 0.0), &map_pillar),
            FovVisibility::OutOfFov
        );

        let map_table = TerrainMap {
            obstacles: vec![table],
            ..map_pillar
        };
        assert_eq!(
            classify_fov_with_los(Vec2::ZERO, 0.0, Vec2::new(3.0, 0.0), &map_table),
            FovVisibility::InFov
        );
    }
}
