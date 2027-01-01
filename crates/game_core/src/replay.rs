//! Per-tick replay recording and lightweight serialization.

use crate::log::{enemy_state_label, player_state_label};
use crate::state::{
    DefenseState, Direction, Enemy, EnemyProfile, EnemyRole, EngagingState, EntityId,
    ImpactPhysics, OffenseState, Player, PlayerState, StrikeZone, Tick, Vec2,
};
use crate::terrain::{TerrainMap, TerrainPreset};

#[derive(Debug, Clone)]
pub struct EnemySnapshot {
    pub id: EntityId,
    pub pos: Vec2,
    pub hp: i32,
    pub role: EnemyRole,
    pub profile: EnemyProfile,
    pub state_label: String,
    pub last_impact: Option<ImpactPhysics>,
}

#[derive(Debug, Clone)]
pub struct ReplayFrame {
    pub tick: Tick,
    pub player_pos: Vec2,
    pub look_angle_deg: f32,
    pub player_state_label: String,
    pub player_pose_label: String,
    pub player_target_id: Option<EntityId>,
    pub enemies: Vec<EnemySnapshot>,
    pub terrain_preset: TerrainPreset,
    pub discovered_exit_ids: Vec<u32>,
    pub attrition_level: u8,
}

/// Returns a fine-grained visual pose label for [`PlayerState`] (distinguishing High/Mid/Low
/// strikes, Left/Right parry slips, and directional head turns) while preserving canonical
/// HFSM labels for all other states.
pub fn player_visual_pose_label(state: &PlayerState) -> &'static str {
    match state {
        PlayerState::TurnHead { dir, .. } => match dir {
            Direction::Left => "TURN_HEAD_LEFT",
            Direction::Right => "TURN_HEAD_RIGHT",
            Direction::Back => "TURN_HEAD_BACK",
            Direction::Front => "TURN_HEAD",
        },
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
            zone,
            close_uppercut,
            ..
        })) => match (zone, *close_uppercut) {
            (StrikeZone::High, true) => "STRIKE_CLOSE",
            (StrikeZone::Mid, true) => "STRIKE_MID_CLOSE",
            (StrikeZone::Low, true) => "STRIKE_LOW_CLOSE",
            (StrikeZone::High, false) => "STRIKE",
            (StrikeZone::Mid, false) => "STRIKE_MID",
            (StrikeZone::Low, false) => "STRIKE_LOW",
        },
        PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip { dir, .. })) => {
            match dir {
                Direction::Right => "PARRY_SLIP_RIGHT",
                _ => "PARRY_SLIP_LEFT",
            }
        }
        other => player_state_label(other),
    }
}

/// Stores per-tick simulation snapshots for post-combat top-down or 3D replay.
#[derive(Debug, Clone, Default)]
pub struct ReplayBuffer {
    frames: Vec<ReplayFrame>,
}

impl ReplayBuffer {
    pub fn new() -> Self {
        Self { frames: Vec::new() }
    }

    pub fn record(&mut self, tick: Tick, player: &Player, enemies: &[Enemy]) {
        self.record_with_terrain(tick, player, enemies, &TerrainMap::default(), 0);
    }

    pub fn record_with_terrain(
        &mut self,
        tick: Tick,
        player: &Player,
        enemies: &[Enemy],
        terrain: &TerrainMap,
        attrition_level: u8,
    ) {
        let frame = ReplayFrame {
            tick,
            player_pos: player.pos,
            look_angle_deg: player.look_angle_deg,
            player_state_label: player_state_label(&player.state).to_string(),
            player_pose_label: player_visual_pose_label(&player.state).to_string(),
            player_target_id: player.target_id,
            enemies: enemies
                .iter()
                .map(|e| EnemySnapshot {
                    id: e.id,
                    pos: e.pos,
                    hp: e.hp,
                    role: e.role,
                    profile: e.profile,
                    state_label: enemy_state_label(&e.state).to_string(),
                    last_impact: e.last_impact,
                })
                .collect(),
            terrain_preset: terrain.preset,
            discovered_exit_ids: terrain.discovered_exit_ids(),
            attrition_level,
        };
        self.frames.push(frame);
    }

    pub fn frames(&self) -> &[ReplayFrame] {
        &self.frames
    }

    /// Serializes replay frames to newline-delimited JSON without external dependencies.
    pub fn to_json_lines(&self) -> String {
        let mut out = String::new();
        for f in &self.frames {
            let profiles = f
                .enemies
                .iter()
                .map(|e| {
                    format!(
                        "{{\"id\":{},\"style\":\"{}\",\"skill\":\"{}\",\"weapon\":\"{}\"}}",
                        e.id,
                        e.profile.style.label(),
                        e.profile.skill.label(),
                        e.profile.weapon.label()
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let exits = f
                .discovered_exit_ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            out.push_str(&format!(
                "{{\"tick\":{},\"player_pos\":[{:.2},{:.2}],\"look_angle_deg\":{:.1},\"player_state\":\"{}\",\"terrain\":\"{}\",\"discovered_exits\":[{}],\"attrition_level\":{},\"enemies\":{},\"enemy_profiles\":[{}]}}\n",
                f.tick,
                f.player_pos.x,
                f.player_pos.y,
                f.look_angle_deg,
                f.player_state_label,
                f.terrain_preset.label(),
                exits,
                f.attrition_level,
                f.enemies.len(),
                profiles
            ));
        }
        out
    }
}
