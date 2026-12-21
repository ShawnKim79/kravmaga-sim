//! Per-tick replay recording and lightweight serialization.

use crate::state::{
    Enemy, EnemyRole, EnemyState, EngagingState, EntityId, HitReactionKind, OffenseState, Player,
    PlayerState, Tick, Vec2,
};

#[derive(Debug, Clone)]
pub struct EnemySnapshot {
    pub id: EntityId,
    pub pos: Vec2,
    pub hp: i32,
    pub role: EnemyRole,
    pub state_label: String,
}

#[derive(Debug, Clone)]
pub struct ReplayFrame {
    pub tick: Tick,
    pub player_pos: Vec2,
    pub look_angle_deg: f32,
    pub player_state_label: String,
    pub enemies: Vec<EnemySnapshot>,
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
        let frame = ReplayFrame {
            tick,
            player_pos: player.pos,
            look_angle_deg: player.look_angle_deg,
            player_state_label: format_player_state(&player.state),
            enemies: enemies
                .iter()
                .map(|e| EnemySnapshot {
                    id: e.id,
                    pos: e.pos,
                    hp: e.hp,
                    role: e.role,
                    state_label: format_enemy_state(&e.state),
                })
                .collect(),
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
            out.push_str(&format!(
                "{{\"tick\":{},\"player_pos\":[{:.2},{:.2}],\"look_angle_deg\":{:.1},\"player_state\":\"{}\",\"enemies\":{}}}\n",
                f.tick,
                f.player_pos.x,
                f.player_pos.y,
                f.look_angle_deg,
                f.player_state_label,
                f.enemies.len()
            ));
        }
        out
    }
}

fn format_player_state(state: &PlayerState) -> String {
    match state {
        PlayerState::Observe => "OBSERVE".to_string(),
        PlayerState::TurnHead { .. } => "TURN_HEAD".to_string(),
        PlayerState::TargetSelect => "TARGET_SELECT".to_string(),
        PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
            technique, ..
        })) => technique.state_label().to_string(),
        PlayerState::Engaging(_) => "ENGAGING".to_string(),
        PlayerState::Recovery { .. } => "RECOVERY".to_string(),
        PlayerState::Stagger { .. } => "STAGGER".to_string(),
    }
}

fn format_enemy_state(state: &EnemyState) -> String {
    match state {
        EnemyState::Stalk => "STALK".to_string(),
        EnemyState::Advance { .. } => "ADVANCE".to_string(),
        EnemyState::Guard { .. } => "GUARD".to_string(),
        EnemyState::Telegraph { .. } => "TELEGRAPH".to_string(),
        EnemyState::Strike { .. } => "STRIKE".to_string(),
        EnemyState::Grapple { .. } => "GRAPPLE".to_string(),
        EnemyState::Recover { .. } => "RECOVER".to_string(),
        EnemyState::Stagger { reaction, .. } => match reaction {
            HitReactionKind::SnapBack => "STAGGER_SNAP_BACK".to_string(),
            HitReactionKind::DoubleOver => "STAGGER_DOUBLE_OVER".to_string(),
            HitReactionKind::GroinClutch => "STAGGER_GROIN_CLUTCH".to_string(),
            HitReactionKind::Knockback => "STAGGER_KNOCKBACK".to_string(),
            HitReactionKind::GuardFlinch => "STAGGER_GUARD_FLINCH".to_string(),
        },
        EnemyState::Blocked => "BLOCKED".to_string(),
        EnemyState::Neutralized => "NEUTRALIZED".to_string(),
    }
}
