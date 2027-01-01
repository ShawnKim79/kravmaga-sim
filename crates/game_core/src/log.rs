//! Structured combat progression logging and simulation health / anomaly detection.
//!
//! Pure `std` implementation (zero external dependencies) designed for deterministic
//! invariant verification in `game_core` and downstream consumption by TUI/file loggers.

use crate::combat::{
    DisarmResolution, GameOutcome, GrappleResolution, StrikeResolution, MIN_COMBAT_DISTANCE_M,
};
use crate::state::{
    DefenseState, Enemy, EnemyProfile, EnemyState, EnemyWeapon, EngagingState, EntityId,
    OffenseState, PlayerState, StrikeTechnique, StrikeZone, Tick, Vec2,
};
use crate::terrain::{ExitKind, ENTITY_COLLISION_RADIUS_M};
use crate::timeline::{DecisionPoint, PlayerCommand};
use crate::SimulationWorld;

/// Floating-point tolerance when checking `MIN_COMBAT_DISTANCE_M` so IEEE-754 rounding
/// in `enforce_min_separation` does not cause false-positive distance violations.
pub const MIN_DISTANCE_EPSILON_M: f32 = 1e-4;

/// Floating-point tolerance for terrain bounds and obstacle penetration invariant checks.
pub const TERRAIN_BOUNDS_EPSILON_M: f32 = 1e-3;
pub const OBSTACLE_PENETRATION_EPSILON_M: f32 = 0.02;

/// Simulation invariant violations detected before, during, or after a tick/command.
#[derive(Debug, Clone, PartialEq)]
pub enum AnomalyKind {
    /// Active enemy is closer to the player than `MIN_COMBAT_DISTANCE_M` (e.g. `0.0m` overlap).
    MinDistanceViolation {
        enemy_id: EntityId,
        distance_m: f32,
        min_allowed_m: f32,
    },
    /// Match outcome is `GameOutcome::Ongoing`, yet `available_commands()` returned empty.
    EmptyCommandsWhileOngoing,
    /// Player (`entity_id: None`) or enemy (`Some(id)`) HP lies outside `0..=max_hp` or `max_hp <= 0`.
    InvalidHpRange {
        entity_id: Option<EntityId>,
        hp: i32,
        max_hp: i32,
    },
    /// Player (`None`) or enemy (`Some(id)`) position / look angle contains `NaN` or `±Infinity`.
    NonFiniteSpatialState {
        entity_id: Option<EntityId>,
    },
    /// Enemy has `hp <= 0` without `EnemyState::Neutralized`, or is `Neutralized` while `hp > 0`.
    InconsistentNeutralizedState {
        enemy_id: EntityId,
        hp: i32,
        state_label: String,
    },
    /// Player (`None`) or enemy (`Some(id)`) lies outside the active terrain's `[bounds_min, bounds_max]`.
    OutOfTerrainBounds {
        entity_id: Option<EntityId>,
        pos: Vec2,
    },
    /// Player (`None`) or enemy (`Some(id)`) penetrated a solid `blocks_movement` terrain obstacle.
    ObstaclePenetration {
        entity_id: Option<EntityId>,
        obstacle_id: u32,
    },
}

impl AnomalyKind {
    /// Stable machine-readable anomaly code.
    pub fn code(&self) -> &'static str {
        match self {
            AnomalyKind::MinDistanceViolation { .. } => "MIN_DISTANCE_VIOLATION",
            AnomalyKind::EmptyCommandsWhileOngoing => "EMPTY_COMMANDS_WHILE_ONGOING",
            AnomalyKind::InvalidHpRange { .. } => "INVALID_HP_RANGE",
            AnomalyKind::NonFiniteSpatialState { .. } => "NON_FINITE_SPATIAL_STATE",
            AnomalyKind::InconsistentNeutralizedState { .. } => "INCONSISTENT_NEUTRALIZED_STATE",
            AnomalyKind::OutOfTerrainBounds { .. } => "OUT_OF_TERRAIN_BOUNDS",
            AnomalyKind::ObstaclePenetration { .. } => "OBSTACLE_PENETRATION",
        }
    }

    /// Concise human-readable description of the invariant violation.
    pub fn description(&self) -> String {
        match self {
            AnomalyKind::MinDistanceViolation {
                enemy_id,
                distance_m,
                min_allowed_m,
            } => format!(
                "enemy #{enemy_id} distance {distance_m:.3}m < min {min_allowed_m:.2}m"
            ),
            AnomalyKind::EmptyCommandsWhileOngoing => {
                "available_commands() is empty while outcome is Ongoing".to_string()
            }
            AnomalyKind::InvalidHpRange {
                entity_id: Some(id),
                hp,
                max_hp,
            } => format!("enemy #{id} invalid HP {hp}/{max_hp}"),
            AnomalyKind::InvalidHpRange {
                entity_id: None,
                hp,
                max_hp,
            } => format!("player invalid HP {hp}/{max_hp}"),
            AnomalyKind::NonFiniteSpatialState {
                entity_id: Some(id),
            } => format!("enemy #{id} has non-finite position"),
            AnomalyKind::NonFiniteSpatialState { entity_id: None } => {
                "player has non-finite position or look_angle_deg".to_string()
            }
            AnomalyKind::InconsistentNeutralizedState {
                enemy_id,
                hp,
                state_label,
            } => format!(
                "enemy #{enemy_id} state {state_label} inconsistent with HP {hp}"
            ),
            AnomalyKind::OutOfTerrainBounds {
                entity_id: Some(id),
                pos,
            } => format!("enemy #{id} out of terrain bounds at ({:.2},{:.2})", pos.x, pos.y),
            AnomalyKind::OutOfTerrainBounds {
                entity_id: None,
                pos,
            } => format!("player out of terrain bounds at ({:.2},{:.2})", pos.x, pos.y),
            AnomalyKind::ObstaclePenetration {
                entity_id: Some(id),
                obstacle_id,
            } => format!("enemy #{id} penetrated obstacle #{obstacle_id}"),
            AnomalyKind::ObstaclePenetration {
                entity_id: None,
                obstacle_id,
            } => format!("player penetrated obstacle #{obstacle_id}"),
        }
    }
}

/// Enemy offensive action category for structured resolution logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnemyAttackKind {
    Strike,
    Grapple,
}

/// Resolution result when an enemy's strike or grapple completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnemyAttackOutcome {
    HitPlayer {
        damage: i32,
        blind_spot: bool,
    },
    GuardedByPlayer,
    /// Frontal guard partially mitigated a weapon strike (`Blunt`/`Bladed`), but chip damage penetrated.
    GuardPenetrated {
        chip_damage: i32,
    },
    SlippedByPlayer {
        enemy_stagger_ticks: u64,
    },
    /// Ranged firearm line of fire was intercepted by a `blocks_los` terrain obstacle.
    BlockedByCover,
    MissedOutOfRange,
}

/// Domain event payload stored inside each [`CombatLogEntry`].
#[derive(Debug, Clone, PartialEq)]
pub enum CombatEvent {
    ScenarioInitialized {
        player_hp: i32,
        enemy_count: usize,
    },
    /// Records the combat style, skill tier, and weapon assigned to an enemy.
    EnemyProfileAssigned {
        enemy_id: EntityId,
        profile: EnemyProfile,
    },
    CommandApplied {
        command: PlayerCommand,
        prev_player_state: String,
        next_player_state: String,
        available_command_count: usize,
    },
    PlayerStateChanged {
        from: String,
        to: String,
    },
    EnemyStateChanged {
        enemy_id: EntityId,
        from: String,
        to: String,
        distance_m: f32,
    },
    PlayerStrikeResolved {
        target_id: EntityId,
        zone: StrikeZone,
        after_feint: bool,
        distance_m: Option<f32>,
        resolution: StrikeResolution,
        enemy_hp_before: Option<i32>,
        enemy_hp_after: Option<i32>,
    },
    PlayerKravStrikeResolved {
        target_id: EntityId,
        technique: StrikeTechnique,
        after_feint: bool,
        distance_m: Option<f32>,
        resolution: StrikeResolution,
        enemy_hp_before: Option<i32>,
        enemy_hp_after: Option<i32>,
        knockback_m: f32,
    },
    PlayerGrappleResolved {
        target_id: EntityId,
        distance_m: Option<f32>,
        resolution: GrappleResolution,
        enemy_hp_before: Option<i32>,
        enemy_hp_after: Option<i32>,
    },
    PlayerDisarmResolved {
        target_id: EntityId,
        enemy_profile: EnemyProfile,
        weapon_before: EnemyWeapon,
        weapon_after: EnemyWeapon,
        distance_m: Option<f32>,
        resolution: DisarmResolution,
    },
    EnemyAttackResolved {
        enemy_id: EntityId,
        kind: EnemyAttackKind,
        distance_m: f32,
        outcome: EnemyAttackOutcome,
        player_hp_before: i32,
        player_hp_after: i32,
    },
    /// Player visually discovered a spatial exit (`IN_FOV` + clear terrain LOS).
    ExitDiscovered {
        exit_id: u32,
        label: String,
        kind: ExitKind,
        distance_m: f32,
    },
    /// Player's attempt to move toward or enter an exit was blocked by an active enemy or obstacle.
    ExitBlocked {
        exit_id: u32,
        blocker_enemy_id: Option<EntityId>,
        distance_m: f32,
    },
    DecisionPointTriggered {
        reason: DecisionPoint,
    },
    OutcomeChanged {
        from: GameOutcome,
        to: GameOutcome,
    },
    TickStepped {
        player_state: String,
        player_hp: i32,
        player_pos: Vec2,
        active_enemies: usize,
        cues_emitted: usize,
        paused_at: Option<DecisionPoint>,
        outcome: GameOutcome,
    },
    AnomalyDetected {
        kind: AnomalyKind,
    },
}

/// Single chronological structured log record emitted by `SimulationWorld`.
#[derive(Debug, Clone, PartialEq)]
pub struct CombatLogEntry {
    pub seq: u64,
    pub tick: Tick,
    pub event: CombatEvent,
    pub nearest_enemy_distance_m: Option<f32>,
    pub enemy_distances: Vec<(EntityId, f32)>,
    pub anomaly: Option<AnomalyKind>,
}

impl CombatLogEntry {
    /// Returns `true` if this entry represents an invariant anomaly.
    pub fn is_anomaly(&self) -> bool {
        self.anomaly.is_some()
    }

    /// High-level category label suitable for filtering or UI badges.
    pub fn category(&self) -> &'static str {
        match &self.event {
            CombatEvent::ScenarioInitialized { .. }
            | CombatEvent::EnemyProfileAssigned { .. } => "INIT",
            CombatEvent::CommandApplied { .. } => "COMMAND",
            CombatEvent::PlayerStateChanged { .. } | CombatEvent::EnemyStateChanged { .. } => {
                "STATE"
            }
            CombatEvent::PlayerStrikeResolved { .. }
            | CombatEvent::PlayerKravStrikeResolved { .. }
            | CombatEvent::PlayerGrappleResolved { .. }
            | CombatEvent::PlayerDisarmResolved { .. }
            | CombatEvent::EnemyAttackResolved { .. } => "COMBAT",
            CombatEvent::ExitDiscovered { .. } | CombatEvent::ExitBlocked { .. } => "TERRAIN",
            CombatEvent::DecisionPointTriggered { .. } => "DECISION",
            CombatEvent::OutcomeChanged { .. } => "OUTCOME",
            CombatEvent::TickStepped { .. } => "TICK",
            CombatEvent::AnomalyDetected { .. } => "ANOMALY",
        }
    }

    /// Formats a single-line human-readable summary of the event.
    pub fn summary(&self) -> String {
        let dist_tag = match self.nearest_enemy_distance_m {
            Some(d) if d.is_finite() => format!("min_dist={d:.2}m"),
            Some(_) => "min_dist=NaN".to_string(),
            None => "min_dist=none".to_string(),
        };

        let detail = match &self.event {
            CombatEvent::ScenarioInitialized {
                player_hp,
                enemy_count,
            } => format!("ScenarioInitialized hp={player_hp} enemies={enemy_count}"),
            CombatEvent::EnemyProfileAssigned { enemy_id, profile } => format!(
                "EnemyProfile #{enemy_id} style={} skill={} weapon={}",
                profile.style.label(),
                profile.skill.label(),
                profile.weapon.label()
            ),
            CombatEvent::CommandApplied {
                command,
                prev_player_state,
                next_player_state,
                available_command_count,
            } => format!(
                "Command {command:?} ({prev_player_state} -> {next_player_state}, choices={available_command_count})"
            ),
            CombatEvent::PlayerStateChanged { from, to } => {
                format!("PlayerState {from} -> {to}")
            }
            CombatEvent::EnemyStateChanged {
                enemy_id,
                from,
                to,
                distance_m,
            } => format!("EnemyState #{enemy_id} {from} -> {to} (dist={distance_m:.2}m)"),
            CombatEvent::PlayerStrikeResolved {
                target_id,
                zone,
                after_feint,
                distance_m,
                resolution,
                enemy_hp_before,
                enemy_hp_after,
            } => format!(
                "PlayerStrike -> #{target_id} zone={zone:?} feint={after_feint} dist={} res={resolution:?} hp={:?}->{:?}",
                fmt_opt_dist(*distance_m),
                enemy_hp_before,
                enemy_hp_after
            ),
            CombatEvent::PlayerKravStrikeResolved {
                target_id,
                technique,
                after_feint,
                distance_m,
                resolution,
                enemy_hp_before,
                enemy_hp_after,
                knockback_m,
            } => format!(
                "PlayerKravStrike -> #{target_id} tech={technique:?} feint={after_feint} dist={} kb={knockback_m:.2}m res={resolution:?} hp={:?}->{:?}",
                fmt_opt_dist(*distance_m),
                enemy_hp_before,
                enemy_hp_after
            ),
            CombatEvent::PlayerGrappleResolved {
                target_id,
                distance_m,
                resolution,
                enemy_hp_before,
                enemy_hp_after,
            } => format!(
                "PlayerGrapple -> #{target_id} dist={} res={resolution:?} hp={:?}->{:?}",
                fmt_opt_dist(*distance_m),
                enemy_hp_before,
                enemy_hp_after
            ),
            CombatEvent::PlayerDisarmResolved {
                target_id,
                enemy_profile,
                weapon_before,
                weapon_after,
                distance_m,
                resolution,
            } => format!(
                "PlayerDisarm -> #{target_id} ({}/{}) weapon={}->{} dist={} res={resolution:?}",
                enemy_profile.style.label(),
                enemy_profile.skill.label(),
                weapon_before.label(),
                weapon_after.label(),
                fmt_opt_dist(*distance_m),
            ),
            CombatEvent::EnemyAttackResolved {
                enemy_id,
                kind,
                distance_m,
                outcome,
                player_hp_before,
                player_hp_after,
            } => format!(
                "Enemy{kind:?} #{enemy_id} dist={distance_m:.2}m -> {outcome:?} player_hp={player_hp_before}->{player_hp_after}"
            ),
            CombatEvent::ExitDiscovered {
                exit_id,
                label,
                kind,
                distance_m,
            } => format!(
                "ExitDiscovered #{exit_id} '{label}' ({}) dist={distance_m:.2}m",
                kind.label()
            ),
            CombatEvent::ExitBlocked {
                exit_id,
                blocker_enemy_id,
                distance_m,
            } => match blocker_enemy_id {
                Some(id) => {
                    format!("ExitBlocked #{exit_id} by enemy #{id} (exit_dist={distance_m:.2}m)")
                }
                None => format!("ExitBlocked #{exit_id} by obstacle (exit_dist={distance_m:.2}m)"),
            },
            CombatEvent::DecisionPointTriggered { reason } => {
                format!("DecisionPoint {reason:?}")
            }
            CombatEvent::OutcomeChanged { from, to } => {
                format!("Outcome {from:?} -> {to:?}")
            }
            CombatEvent::TickStepped {
                player_state,
                player_hp,
                player_pos,
                active_enemies,
                cues_emitted,
                paused_at,
                outcome,
            } => format!(
                "Tick state={player_state} hp={player_hp} pos=({:.2},{:.2}) active={active_enemies} cues={cues_emitted} pause={paused_at:?} outcome={outcome:?}",
                player_pos.x, player_pos.y
            ),
            CombatEvent::AnomalyDetected { kind } => {
                format!("ANOMALY [{}] {}", kind.code(), kind.description())
            }
        };

        format!("[T{:04}#{}] {} | {}", self.tick, self.seq, detail, dist_tag)
    }

    /// Serializes this entry as a single JSON line without external dependencies.
    pub fn to_json_line(&self) -> String {
        let anomaly_code = match &self.anomaly {
            Some(a) => format!("\"{}\"", a.code()),
            None => "null".to_string(),
        };
        let dists = self
            .enemy_distances
            .iter()
            .map(|(id, d)| format!("{{\"id\":{},\"dist_m\":{}}}", id, fmt_json_f32(*d)))
            .collect::<Vec<_>>()
            .join(",");

        format!(
            "{{\"seq\":{},\"tick\":{},\"category\":\"{}\",\"is_anomaly\":{},\"anomaly_code\":{},\"nearest_enemy_distance_m\":{},\"enemy_distances\":[{}],\"summary\":\"{}\"}}",
            self.seq,
            self.tick,
            self.category(),
            self.is_anomaly(),
            anomaly_code,
            fmt_json_opt_f32(self.nearest_enemy_distance_m),
            dists,
            escape_json_str(&self.summary())
        )
    }
}

/// Aggregated health and combat progression report for a [`SimulationWorld`].
#[derive(Debug, Clone, PartialEq)]
pub struct CombatHealthReport {
    pub tick: Tick,
    pub outcome: GameOutcome,
    pub is_healthy: bool,
    pub total_log_entries: usize,
    pub anomaly_count: usize,
    pub anomalies: Vec<AnomalyKind>,
    pub min_observed_distance_m: Option<f32>,
    pub commands_applied: usize,
    pub combat_resolutions: usize,
    pub state_transitions: usize,
}

impl CombatHealthReport {
    /// Builds an aggregated report from recorded logs plus a live invariant check on `world`.
    pub fn from_world(world: &SimulationWorld) -> Self {
        let mut anomalies: Vec<AnomalyKind> = world
            .combat_logs
            .iter()
            .filter_map(|e| e.anomaly.clone())
            .collect();

        for live in inspect_world_anomalies(world) {
            if !anomalies.contains(&live) {
                anomalies.push(live);
            }
        }

        let mut min_observed_distance_m: Option<f32> = None;
        let mut commands_applied = 0usize;
        let mut combat_resolutions = 0usize;
        let mut state_transitions = 0usize;

        for entry in &world.combat_logs {
            if let Some(d) = entry.nearest_enemy_distance_m {
                if d.is_finite() {
                    min_observed_distance_m = Some(match min_observed_distance_m {
                        Some(cur) => cur.min(d),
                        None => d,
                    });
                }
            }
            match &entry.event {
                CombatEvent::CommandApplied { .. } => commands_applied += 1,
                CombatEvent::PlayerStrikeResolved { .. }
                | CombatEvent::PlayerKravStrikeResolved { .. }
                | CombatEvent::PlayerGrappleResolved { .. }
                | CombatEvent::PlayerDisarmResolved { .. }
                | CombatEvent::EnemyAttackResolved { .. } => combat_resolutions += 1,
                CombatEvent::PlayerStateChanged { .. } | CombatEvent::EnemyStateChanged { .. } => {
                    state_transitions += 1
                }
                _ => {}
            }
        }

        let (live_nearest, _) = snapshot_enemy_distances(world.player.pos, &world.enemies);
        if let Some(d) = live_nearest {
            if d.is_finite() {
                min_observed_distance_m = Some(match min_observed_distance_m {
                    Some(cur) => cur.min(d),
                    None => d,
                });
            }
        }

        let anomaly_count = anomalies.len();
        Self {
            tick: world.tick,
            outcome: world.outcome,
            is_healthy: anomaly_count == 0,
            total_log_entries: world.combat_logs.len(),
            anomaly_count,
            anomalies,
            min_observed_distance_m,
            commands_applied,
            combat_resolutions,
            state_transitions,
        }
    }

    /// Formats a concise single-line health summary.
    pub fn summary(&self) -> String {
        let status = if self.is_healthy { "HEALTHY" } else { "UNHEALTHY" };
        format!(
            "{status} tick={} outcome={:?} entries={} anomalies={} min_dist={} cmds={} combats={} transitions={}",
            self.tick,
            self.outcome,
            self.total_log_entries,
            self.anomaly_count,
            fmt_opt_dist(self.min_observed_distance_m),
            self.commands_applied,
            self.combat_resolutions,
            self.state_transitions,
        )
    }

    /// Serializes the health report as a JSON object without external dependencies.
    pub fn to_json(&self) -> String {
        let codes = self
            .anomalies
            .iter()
            .map(|a| format!("\"{}\"", a.code()))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"tick\":{},\"outcome\":\"{:?}\",\"is_healthy\":{},\"total_log_entries\":{},\"anomaly_count\":{},\"anomaly_codes\":[{}],\"min_observed_distance_m\":{},\"commands_applied\":{},\"combat_resolutions\":{},\"state_transitions\":{}}}",
            self.tick,
            self.outcome,
            self.is_healthy,
            self.total_log_entries,
            self.anomaly_count,
            codes,
            fmt_json_opt_f32(self.min_observed_distance_m),
            self.commands_applied,
            self.combat_resolutions,
            self.state_transitions,
        )
    }
}

/// Canonical state label for player HFSM transitions (ignores tick countdowns).
pub fn player_state_label(state: &PlayerState) -> &'static str {
    match state {
        PlayerState::Observe => "OBSERVE",
        PlayerState::TurnHead { .. } => "TURN_HEAD",
        PlayerState::TargetSelect => "TARGET_SELECT",
        PlayerState::MoveTowardExit { .. } => "MOVE_TOWARD_EXIT",
        PlayerState::Engaging(EngagingState::Approach { .. }) => "APPROACH",
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike { .. })) => "STRIKE",
        PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
            technique, ..
        })) => technique.state_label(),
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint { .. })) => "FEINT",
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple { .. })) => "GRAPPLE",
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm { .. })) => "DISARM",
        PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter { .. })) => {
            "GUARD_COUNTER"
        }
        PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip { .. })) => {
            "PARRY_SLIP"
        }
        PlayerState::Engaging(EngagingState::InterceptReact { .. }) => "INTERCEPT_REACT",
        PlayerState::Recovery { .. } => "RECOVERY",
        PlayerState::Stagger { .. } => "STAGGER",
    }
}

/// Canonical state label for enemy FSM transitions (ignores tick countdowns).
pub fn enemy_state_label(state: &EnemyState) -> &'static str {
    match state {
        EnemyState::Stalk => "STALK",
        EnemyState::Advance { .. } => "ADVANCE",
        EnemyState::Guard { .. } => "GUARD",
        EnemyState::Telegraph { .. } => "TELEGRAPH",
        EnemyState::Strike { .. } => "STRIKE",
        EnemyState::Grapple { .. } => "GRAPPLE",
        EnemyState::Recover { .. } => "RECOVER",
        EnemyState::Stagger { .. } => "STAGGER",
        EnemyState::Knockdown { .. } => "KNOCKDOWN",
        EnemyState::Blocked => "BLOCKED",
        EnemyState::Neutralized => "NEUTRALIZED",
    }
}

/// Computes active enemy distances `(enemy_id, distance_m)` and the nearest active distance.
pub fn snapshot_enemy_distances(
    player_pos: Vec2,
    enemies: &[Enemy],
) -> (Option<f32>, Vec<(EntityId, f32)>) {
    let mut nearest: Option<f32> = None;
    let mut distances = Vec::new();

    for enemy in enemies {
        if !enemy.is_active() {
            continue;
        }
        let d = player_pos.distance(enemy.pos);
        distances.push((enemy.id, d));
        if d.is_finite() {
            nearest = Some(match nearest {
                Some(cur) => cur.min(d),
                None => d,
            });
        } else if nearest.is_none() {
            nearest = Some(d);
        }
    }

    (nearest, distances)
}

/// Inspects current `SimulationWorld` state for invariant violations without mutating it.
pub fn inspect_world_anomalies(world: &SimulationWorld) -> Vec<AnomalyKind> {
    let mut found = Vec::new();

    let player_pos_finite = world.player.pos.x.is_finite()
        && world.player.pos.y.is_finite()
        && world.player.look_angle_deg.is_finite();
    if !player_pos_finite {
        found.push(AnomalyKind::NonFiniteSpatialState { entity_id: None });
    } else {
        if !world
            .terrain
            .contains_bounds_with_eps(world.player.pos, TERRAIN_BOUNDS_EPSILON_M)
        {
            found.push(AnomalyKind::OutOfTerrainBounds {
                entity_id: None,
                pos: world.player.pos,
            });
        }
        for obs in &world.terrain.obstacles {
            if obs.blocks_movement
                && obs.penetrates_body(
                    world.player.pos,
                    ENTITY_COLLISION_RADIUS_M,
                    OBSTACLE_PENETRATION_EPSILON_M,
                )
            {
                found.push(AnomalyKind::ObstaclePenetration {
                    entity_id: None,
                    obstacle_id: obs.id,
                });
            }
        }
    }

    if world.player.max_hp <= 0 || world.player.hp < 0 || world.player.hp > world.player.max_hp {
        found.push(AnomalyKind::InvalidHpRange {
            entity_id: None,
            hp: world.player.hp,
            max_hp: world.player.max_hp,
        });
    }

    for enemy in &world.enemies {
        let enemy_pos_finite = enemy.pos.x.is_finite() && enemy.pos.y.is_finite();
        if !enemy_pos_finite {
            found.push(AnomalyKind::NonFiniteSpatialState {
                entity_id: Some(enemy.id),
            });
        } else {
            if !world
                .terrain
                .contains_bounds_with_eps(enemy.pos, TERRAIN_BOUNDS_EPSILON_M)
            {
                found.push(AnomalyKind::OutOfTerrainBounds {
                    entity_id: Some(enemy.id),
                    pos: enemy.pos,
                });
            }
            for obs in &world.terrain.obstacles {
                if obs.blocks_movement
                    && obs.penetrates_body(
                        enemy.pos,
                        ENTITY_COLLISION_RADIUS_M,
                        OBSTACLE_PENETRATION_EPSILON_M,
                    )
                {
                    found.push(AnomalyKind::ObstaclePenetration {
                        entity_id: Some(enemy.id),
                        obstacle_id: obs.id,
                    });
                }
            }
        }

        if enemy.max_hp <= 0 || enemy.hp < 0 || enemy.hp > enemy.max_hp {
            found.push(AnomalyKind::InvalidHpRange {
                entity_id: Some(enemy.id),
                hp: enemy.hp,
                max_hp: enemy.max_hp,
            });
        }

        let is_neutralized_state = matches!(enemy.state, EnemyState::Neutralized);
        if (enemy.hp <= 0 && !is_neutralized_state) || (enemy.hp > 0 && is_neutralized_state) {
            found.push(AnomalyKind::InconsistentNeutralizedState {
                enemy_id: enemy.id,
                hp: enemy.hp,
                state_label: enemy_state_label(&enemy.state).to_string(),
            });
        }

        if player_pos_finite && enemy_pos_finite {
            let dist = world.player.pos.distance(enemy.pos);
            if dist + MIN_DISTANCE_EPSILON_M < MIN_COMBAT_DISTANCE_M {
                found.push(AnomalyKind::MinDistanceViolation {
                    enemy_id: enemy.id,
                    distance_m: dist,
                    min_allowed_m: MIN_COMBAT_DISTANCE_M,
                });
            }
        }
    }

    if world.outcome == GameOutcome::Ongoing && world.available_commands().is_empty() {
        found.push(AnomalyKind::EmptyCommandsWhileOngoing);
    }

    found
}

fn fmt_opt_dist(d: Option<f32>) -> String {
    match d {
        Some(v) if v.is_finite() => format!("{v:.2}m"),
        Some(_) => "NaN".to_string(),
        None => "none".to_string(),
    }
}

fn fmt_json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.3}")
    } else {
        "null".to_string()
    }
}

fn fmt_json_opt_f32(v: Option<f32>) -> String {
    match v {
        Some(val) => fmt_json_f32(val),
        None => "null".to_string(),
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combat::ESCAPE_TICKS;
    use crate::state::{Direction, EnemyRole, Player};

    #[test]
    fn normal_1v3_progression_records_structured_logs_with_zero_anomalies() {
        let mut world = SimulationWorld::default_1v3_scenario();
        assert!(world.is_healthy());
        assert!(world.anomalies().is_empty());

        // Select primary target #1, approach, feint, strike, guard, slip, and turn head.
        let scripted_choices = [
            PlayerCommand::SelectTarget { target_id: 1 },
            PlayerCommand::Approach { target_id: 1 },
            PlayerCommand::Feint { target_id: 1 },
            PlayerCommand::Strike {
                target_id: 1,
                zone: StrikeZone::Low,
            },
            PlayerCommand::GuardCounter,
            PlayerCommand::ParrySlip {
                dir: Direction::Left,
            },
            PlayerCommand::TurnHead {
                dir: Direction::Right,
            },
        ];

        for cmd in scripted_choices {
            if world.outcome != GameOutcome::Ongoing {
                break;
            }
            if world.available_commands().contains(&cmd) {
                world.apply_command(cmd);
            } else {
                let fallback = world.available_commands()[0].clone();
                world.apply_command(fallback);
            }
            world.run_until_decision(20);
        }

        // Continue deterministic simulation for several more decision cycles.
        for step in 0..15 {
            if world.outcome != GameOutcome::Ongoing {
                break;
            }
            let cmds = world.available_commands();
            assert!(!cmds.is_empty());
            let choice = cmds[step % cmds.len()].clone();
            world.apply_command(choice);
            world.run_until_decision(15);
        }

        assert!(
            world.is_healthy(),
            "normal progression must have zero anomalies, got: {:?}",
            world.anomalies()
        );
        assert_eq!(world.anomalies().len(), 0);

        let report = world.health_report();
        assert!(report.is_healthy);
        assert_eq!(report.anomaly_count, 0);
        assert!(report.anomalies.is_empty());
        assert!(report.commands_applied >= 5);
        assert!(report.state_transitions >= 5);
        assert!(
            report
                .min_observed_distance_m
                .expect("must record enemy distances")
                + MIN_DISTANCE_EPSILON_M
                >= MIN_COMBAT_DISTANCE_M
        );

        assert!(world
            .combat_logs
            .iter()
            .any(|e| matches!(e.event, CombatEvent::ScenarioInitialized { .. })));
        assert!(world
            .combat_logs
            .iter()
            .any(|e| matches!(e.event, CombatEvent::CommandApplied { .. })));
        assert!(world
            .combat_logs
            .iter()
            .any(|e| matches!(e.event, CombatEvent::PlayerStateChanged { .. })));
        assert!(world
            .combat_logs
            .iter()
            .any(|e| matches!(e.event, CombatEvent::EnemyStateChanged { .. })));
        assert!(world
            .combat_logs
            .iter()
            .any(|e| matches!(e.event, CombatEvent::TickStepped { .. })));

        let jsonl = world.combat_logs_jsonl();
        assert_eq!(jsonl.lines().count(), world.combat_logs.len());
        assert!(report.summary().starts_with("HEALTHY "));
        assert!(report.to_json().contains("\"is_healthy\":true"));
    }

    #[test]
    fn player_strike_and_grapple_resolutions_logged_and_healthy_through_victory() {
        let mut player = Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let enemy = Enemy::new(1, "CloseTarget", Vec2::new(0.45, 0.0), 40, EnemyRole::Engager);
        let mut world = SimulationWorld::new(player, vec![enemy]);

        // 1) Execute Grapple within 0.5m (deals 15 dmg -> enemy HP 25, staggered 24 ticks).
        // Step through any intermediate InFovThreatStarted pause until Observe returns.
        world.apply_command(PlayerCommand::Grapple { target_id: 1 });
        while !matches!(world.player.state, PlayerState::Observe)
            && world.outcome == GameOutcome::Ongoing
        {
            let res = world.run_until_decision(20);
            if !matches!(world.player.state, PlayerState::Observe)
                && res.outcome == GameOutcome::Ongoing
            {
                world.apply_command(PlayerCommand::Continue);
            }
        }

        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerGrappleResolved {
                target_id: 1,
                resolution: GrappleResolution::Clinched { damage: 15, .. },
                enemy_hp_before: Some(40),
                enemy_hp_after: Some(25),
                ..
            }
        )));

        // 2) Execute High Strike at 0.80m (Elbow range: 30 base + 6 close uppercut bonus -> enemy HP 0).
        world.apply_command(PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        });
        while world.outcome == GameOutcome::Ongoing
            && !matches!(world.player.state, PlayerState::Observe)
        {
            let res = world.run_until_decision(20);
            if !matches!(world.player.state, PlayerState::Observe)
                && res.outcome == GameOutcome::Ongoing
            {
                world.apply_command(PlayerCommand::Continue);
            }
        }

        assert_eq!(world.outcome, GameOutcome::VictoryAllNeutralized);
        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerStrikeResolved {
                target_id: 1,
                zone: StrikeZone::High,
                resolution: StrikeResolution::Hit { damage: 36, .. },
                enemy_hp_before: Some(25),
                enemy_hp_after: Some(0),
                ..
            }
        )));
        assert!(world.combat_logs.iter().any(|e| matches!(
            &e.event,
            CombatEvent::EnemyStateChanged {
                enemy_id: 1,
                to,
                ..
            } if to == "NEUTRALIZED"
        )));
        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::OutcomeChanged {
                from: GameOutcome::Ongoing,
                to: GameOutcome::VictoryAllNeutralized,
            }
        )));
        assert!(world.is_healthy());
    }

    #[test]
    fn normal_escape_and_normal_defeat_produce_zero_anomalies() {
        // Sub-case A: Escape victory
        let player = Player::new(Vec2::ZERO, 0.0, 100);
        let mut enemy = Enemy::new(1, "Staggered", Vec2::new(1.2, 0.0), 80, EnemyRole::Engager);
        enemy.state = EnemyState::Stagger {
            remaining_ticks: ESCAPE_TICKS + 2,
            reaction: crate::state::HitReactionKind::SnapBack,
        };
        let mut escape_world = SimulationWorld::new(player, vec![enemy]);
        assert!(escape_world.is_escape_unlocked());
        escape_world.apply_command(PlayerCommand::Escape);
        assert_eq!(escape_world.outcome, GameOutcome::VictoryEscape);
        assert!(escape_world.is_healthy());

        // Sub-case B: Normal player defeat (HP reduced to 0 by enemy strike)
        let fragile_player = Player::new(Vec2::ZERO, 0.0, 10);
        let mut striker = Enemy::new(1, "Striker", Vec2::new(0.8, 0.0), 80, EnemyRole::Engager);
        striker.state = EnemyState::Strike { remaining_ticks: 1 };
        let mut defeat_world = SimulationWorld::new(fragile_player, vec![striker]);
        let res = defeat_world.step_tick();
        assert_eq!(res.outcome, GameOutcome::DefeatPlayerSubdued);
        assert_eq!(defeat_world.player.hp, 0);
        assert!(defeat_world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::EnemyAttackResolved {
                enemy_id: 1,
                kind: EnemyAttackKind::Strike,
                outcome: EnemyAttackOutcome::HitPlayer { damage: 18, .. },
                player_hp_before: 10,
                player_hp_after: 0,
                ..
            }
        )));
        assert!(
            defeat_world.is_healthy(),
            "normal defeat at 0 HP must not trigger anomalies: {:?}",
            defeat_world.anomalies()
        );
    }

    #[test]
    fn detects_zero_meter_overlap_min_distance_violation() {
        let mut world = SimulationWorld::default_1v3_scenario();
        assert!(world.is_healthy());

        // Inject artificial 0.0m overlap between player and enemy #1.
        world.enemies[0].pos = world.player.pos;
        assert!(
            !world.is_healthy(),
            "live world check must immediately flag 0.0m overlap"
        );

        // Even though step_tick runs enforce_min_separation at the end of the tick,
        // the pre-tick audit must permanently record MinDistanceViolation in combat_logs.
        world.step_tick();

        assert!(!world.is_healthy());
        let anomalies = world.anomalies();
        assert_eq!(anomalies.len(), 1);
        assert!(matches!(
            anomalies[0].anomaly,
            Some(AnomalyKind::MinDistanceViolation {
                enemy_id: 1,
                distance_m,
                min_allowed_m,
            }) if distance_m.abs() < 1e-6 && (min_allowed_m - MIN_COMBAT_DISTANCE_M).abs() < 1e-6
        ));

        let report = world.health_report();
        assert!(!report.is_healthy);
        assert_eq!(report.anomaly_count, 1);
        assert!(report.summary().starts_with("UNHEALTHY "));
    }

    #[test]
    fn detects_empty_commands_while_ongoing_anomaly() {
        let mut world = SimulationWorld::default_1v3_scenario();
        // Artificially set player HP to 0 while leaving match outcome as Ongoing.
        world.player.hp = 0;
        assert_eq!(world.outcome, GameOutcome::Ongoing);
        assert!(world.available_commands().is_empty());
        assert!(!world.is_healthy());

        world.step_tick();

        assert!(world.anomalies().iter().any(|entry| matches!(
            entry.anomaly,
            Some(AnomalyKind::EmptyCommandsWhileOngoing)
        )));
    }

    #[test]
    fn detects_invalid_hp_inconsistent_neutralized_and_non_finite_coordinates() {
        let mut world = SimulationWorld::default_1v3_scenario();
        world.player.hp = 150; // exceeds max_hp (100)
        world.enemies[0].hp = -5; // negative HP without Neutralized state
        world.enemies[1].pos = Vec2::new(f32::NAN, 1.0); // non-finite coordinate

        let recorded = world.audit_anomalies();
        assert!(!recorded.is_empty());
        assert!(!world.is_healthy());

        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::InvalidHpRange {
                entity_id: None,
                hp: 150,
                max_hp: 100,
            })
        )));
        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::InvalidHpRange {
                entity_id: Some(1),
                hp: -5,
                max_hp: 80,
            })
        )));
        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::InconsistentNeutralizedState {
                enemy_id: 1,
                hp: -5,
                ..
            })
        )));
        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::NonFiniteSpatialState {
                entity_id: Some(2),
            })
        )));

        // JSONL and report serialization must remain valid (using null instead of bare NaN).
        let jsonl = world.combat_logs_jsonl();
        assert!(!jsonl.contains(":NaN"));
        let report_json = world.health_report().to_json();
        assert!(report_json.contains("\"is_healthy\":false"));
    }

    #[test]
    fn detects_out_of_terrain_bounds_and_obstacle_penetration_anomalies() {
        use crate::terrain::TerrainPreset;

        let mut world = SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::RoomWithDoor);
        assert!(world.is_healthy());

        // Move player outside room bounds (`x > 4.5`) and enemy inside the Dining Table (`0.4..2.2, 1.35..2.35`).
        world.player.pos = Vec2::new(5.5, 0.0);
        world.enemies[0].pos = Vec2::new(1.2, 1.8);

        let recorded = world.audit_anomalies();
        assert!(!recorded.is_empty());
        assert!(!world.is_healthy());

        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::OutOfTerrainBounds {
                entity_id: None,
                ..
            })
        )));
        assert!(world.anomalies().iter().any(|e| matches!(
            e.anomaly,
            Some(AnomalyKind::ObstaclePenetration {
                entity_id: Some(1),
                obstacle_id: 10,
            })
        )));

        let jsonl = world.combat_logs_jsonl();
        assert!(jsonl.contains("OUT_OF_TERRAIN_BOUNDS"));
        assert!(jsonl.contains("OBSTACLE_PENETRATION"));
    }
}
