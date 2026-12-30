//! `game_core`: Pure deterministic simulation core for the 1st-person Krav Maga
//! tactical timeline combat prototype.
//!
//! Designed with zero rendering or engine dependencies so it can drive a
//! terminal prototype (`tui_client`) and later be embedded in Bevy or Godot.

pub mod combat;
pub mod fov;
pub mod log;
pub mod replay;
pub mod state;
pub mod timeline;

use combat::{
    can_escape, defense_success_chance_pct, enforce_min_separation, evaluate_outcome,
    grapple_success_chance_pct, strike_success_chance_pct, GameOutcome, GrappleResolution,
    StrikeResolution,
};
use fov::{classify_fov, is_body_blocked, BlindSpotCue, FovVisibility};
pub use log::{AnomalyKind, CombatEvent, CombatHealthReport, CombatLogEntry};
use log::{
    enemy_state_label, inspect_world_anomalies, player_state_label, snapshot_enemy_distances,
};
use replay::ReplayBuffer;
use state::{
    Enemy, EnemyRole, EnemyState, EntityId, Player, PlayerState, StrikeTechnique, StrikeZone, Tick,
    Vec2,
};
use timeline::{PlayerCommand, TickStepResult};

/// Default occlusion half-angle (degrees) used for the Body Block rule.
pub const BODY_BLOCK_HALF_ANGLE_DEG: f32 = 15.0;

/// Root simulation state containing the player, enemies, tick clock, replay log, and structured combat log.
#[derive(Debug, Clone)]
pub struct SimulationWorld {
    pub tick: Tick,
    pub player: Player,
    pub enemies: Vec<Enemy>,
    pub replay: ReplayBuffer,
    pub combat_logs: Vec<CombatLogEntry>,
    pub pending_cues: Vec<BlindSpotCue>,
    pub outcome: GameOutcome,
    /// Deterministic PRNG state for probabilistic technique resolution.
    pub rng_state: u64,
}

impl SimulationWorld {
    /// Creates a new scenario with the given player and enemy initial states.
    pub fn new(mut player: Player, mut enemies: Vec<Enemy>) -> Self {
        enforce_min_separation(&mut player.pos, &mut enemies);
        let mut world = Self {
            tick: 0,
            player,
            enemies,
            replay: ReplayBuffer::new(),
            combat_logs: Vec::new(),
            pending_cues: Vec::new(),
            outcome: GameOutcome::Ongoing,
            rng_state: 0x4B52_4156_2026_0001,
        };
        world.replay.record(world.tick, &world.player, &world.enemies);
        world.push_log(CombatEvent::ScenarioInitialized {
            player_hp: world.player.hp,
            enemy_count: world.enemies.len(),
        });
        world.audit_anomalies();
        world
    }

    /// Creates a preset 1v1, 1v2, or 1v3 Krav Maga scenario (count clamped to `1..=3`).
    pub fn preset_scenario(enemy_count: usize) -> Self {
        let count = enemy_count.clamp(1, 3);
        let mut player = Player::new(Vec2::new(0.0, 0.0), 0.0, 100);
        if count <= 2 {
            player.target_id = Some(1);
        }
        let mut enemies = vec![Enemy::new(
            1,
            "Engager",
            Vec2::new(2.2, 0.2),
            80,
            EnemyRole::Engager,
        )];
        if count >= 2 {
            enemies.push(Enemy::new(
                2,
                "Flanker",
                Vec2::new(1.5, 2.4),
                70,
                EnemyRole::Flanker,
            ));
        }
        if count >= 3 {
            enemies.push(Enemy::new(
                3,
                "Circler",
                Vec2::new(3.2, -1.8),
                75,
                EnemyRole::Circler,
            ));
        }
        Self::new(player, enemies)
    }

    /// Creates a default 1v3 Krav Maga prototype scenario for quick testing.
    pub fn default_1v3_scenario() -> Self {
        Self::preset_scenario(3)
    }

    /// Appends a structured [`CombatEvent`] to `combat_logs` with live distance snapshots.
    pub fn push_log(&mut self, event: CombatEvent) {
        let (nearest_enemy_distance_m, enemy_distances) =
            snapshot_enemy_distances(self.player.pos, &self.enemies);
        let anomaly = match &event {
            CombatEvent::AnomalyDetected { kind } => Some(kind.clone()),
            _ => None,
        };
        let entry = CombatLogEntry {
            seq: self.combat_logs.len() as u64,
            tick: self.tick,
            event,
            nearest_enemy_distance_m,
            enemy_distances,
            anomaly,
        };
        self.combat_logs.push(entry);
    }

    /// Explicitly records an [`AnomalyKind`] into `combat_logs`.
    pub fn record_anomaly(&mut self, kind: AnomalyKind) {
        self.push_log(CombatEvent::AnomalyDetected { kind });
    }

    /// Returns all structured log entries representing detected anomalies.
    pub fn anomalies(&self) -> Vec<&CombatLogEntry> {
        self.combat_logs
            .iter()
            .filter(|entry| entry.is_anomaly())
            .collect()
    }

    /// Returns `true` when zero anomalies have been recorded AND current world state satisfies all invariants.
    pub fn is_healthy(&self) -> bool {
        self.anomalies().is_empty() && inspect_world_anomalies(self).is_empty()
    }

    /// Builds an aggregated [`CombatHealthReport`] covering all recorded events and live invariants.
    pub fn health_report(&self) -> CombatHealthReport {
        CombatHealthReport::from_world(self)
    }

    /// Inspects current world invariants and appends any violations not yet logged on this tick.
    pub fn audit_anomalies(&mut self) -> Vec<AnomalyKind> {
        let found = inspect_world_anomalies(self);
        let current_tick = self.tick;
        let mut newly_recorded = Vec::new();
        for kind in found {
            let already_logged_this_tick = self
                .combat_logs
                .iter()
                .any(|entry| entry.tick == current_tick && entry.anomaly.as_ref() == Some(&kind));
            if !already_logged_this_tick {
                self.record_anomaly(kind.clone());
                newly_recorded.push(kind);
            }
        }
        newly_recorded
    }

    /// Serializes all recorded `combat_logs` as newline-delimited JSON.
    pub fn combat_logs_jsonl(&self) -> String {
        let mut out = String::new();
        for entry in &self.combat_logs {
            out.push_str(&entry.to_json_line());
            out.push('\n');
        }
        out
    }

    /// Resolves a player strike against `target_id` and records structured resolution & state transition logs.
    pub fn resolve_player_strike(
        &mut self,
        target_id: EntityId,
        zone: StrikeZone,
        after_feint: bool,
    ) -> StrikeResolution {
        self.audit_anomalies();
        let res = if let Some(idx) = self.enemies.iter().position(|e| e.id == target_id) {
            let dist = self.player.pos.distance(self.enemies[idx].pos);
            let hp_before = self.enemies[idx].hp;
            let prev_state = enemy_state_label(&self.enemies[idx].state);
            let res = combat::resolve_player_strike(
                &self.player,
                &mut self.enemies[idx],
                zone,
                after_feint,
            );
            let mut recoil_m = 0.0;
            if matches!(
                res,
                StrikeResolution::Hit { .. } | StrikeResolution::CounterHit { .. }
            ) {
                if let Some(impact) = self.enemies[idx].last_impact {
                    let recoil_scale = match zone {
                        StrikeZone::High => 0.55,
                        StrikeZone::Mid => 0.45,
                        StrikeZone::Low => 0.35,
                    };
                    let obstacles: Vec<Vec2> = self.enemies.iter().map(|e| e.pos).collect();
                    recoil_m = combat::apply_player_recoil(
                        &mut self.player.pos,
                        impact,
                        recoil_scale,
                        &obstacles,
                    );
                }
            }
            let hp_after = self.enemies[idx].hp;
            let next_state = enemy_state_label(&self.enemies[idx].state);

            self.push_log(CombatEvent::PlayerStrikeResolved {
                target_id,
                zone,
                after_feint,
                distance_m: Some(dist),
                resolution: res,
                enemy_hp_before: Some(hp_before),
                enemy_hp_after: Some(hp_after),
            });

            if prev_state != next_state {
                self.push_log(CombatEvent::EnemyStateChanged {
                    enemy_id: target_id,
                    from: prev_state.to_string(),
                    to: next_state.to_string(),
                    distance_m: self.player.pos.distance(self.enemies[idx].pos),
                });
            }

            if recoil_m > 0.0 {
                enforce_min_separation(&mut self.player.pos, &mut self.enemies);
                self.update_body_blocks();
            }
            res
        } else {
            self.push_log(CombatEvent::PlayerStrikeResolved {
                target_id,
                zone,
                after_feint,
                distance_m: None,
                resolution: StrikeResolution::OutOfRange,
                enemy_hp_before: None,
                enemy_hp_after: None,
            });
            StrikeResolution::OutOfRange
        };
        self.audit_anomalies();
        res
    }

    /// Resolves a signature Krav Maga strike against `target_id`, applies knockback/separation/body-block,
    /// and records structured combat resolution & state transition logs.
    pub fn resolve_player_krav_strike(
        &mut self,
        target_id: EntityId,
        technique: StrikeTechnique,
        after_feint: bool,
    ) -> StrikeResolution {
        self.audit_anomalies();
        let res = if let Some(idx) = self.enemies.iter().position(|e| e.id == target_id) {
            let pos_before = self.enemies[idx].pos;
            let dist = self.player.pos.distance(pos_before);
            let hp_before = self.enemies[idx].hp;
            let prev_state = enemy_state_label(&self.enemies[idx].state);
            let res = combat::resolve_player_krav_strike(
                &self.player,
                &mut self.enemies[idx],
                technique,
                after_feint,
            );
            let raw_knockback_m = pos_before.distance(self.enemies[idx].pos);
            if raw_knockback_m > 0.0 {
                let obstacles: Vec<Vec2> = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != idx)
                    .map(|(_, e)| e.pos)
                    .collect();
                self.enemies[idx].pos = combat::move_with_collision(
                    pos_before,
                    self.enemies[idx].pos,
                    &obstacles,
                    combat::MIN_COMBAT_DISTANCE_M,
                );
            }
            let knockback_m = pos_before.distance(self.enemies[idx].pos);
            if raw_knockback_m > 0.0 && knockback_m + 1e-3 < raw_knockback_m {
                if let Some(slide) = self.enemies[idx].knockback_slide.as_mut() {
                    slide.collided_on_impact = true;
                }
            }
            let mut recoil_m = 0.0;
            if matches!(
                res,
                StrikeResolution::Hit { .. } | StrikeResolution::CounterHit { .. }
            ) {
                if let Some(impact) = self.enemies[idx].last_impact {
                    let recoil_scale = match technique {
                        StrikeTechnique::PushKick => 1.0,
                        StrikeTechnique::Elbow => 0.65,
                        StrikeTechnique::PalmHeel => 0.55,
                        StrikeTechnique::GroinKick => 0.35,
                        StrikeTechnique::HammerFist => 0.15,
                    };
                    let obstacles: Vec<Vec2> = self.enemies.iter().map(|e| e.pos).collect();
                    recoil_m = combat::apply_player_recoil(
                        &mut self.player.pos,
                        impact,
                        recoil_scale,
                        &obstacles,
                    );
                }
            }
            let hp_after = self.enemies[idx].hp;
            let next_state = enemy_state_label(&self.enemies[idx].state);

            self.push_log(CombatEvent::PlayerKravStrikeResolved {
                target_id,
                technique,
                after_feint,
                distance_m: Some(dist),
                resolution: res,
                enemy_hp_before: Some(hp_before),
                enemy_hp_after: Some(hp_after),
                knockback_m,
            });

            if prev_state != next_state {
                let dist_after = self.player.pos.distance(self.enemies[idx].pos);
                self.push_log(CombatEvent::EnemyStateChanged {
                    enemy_id: target_id,
                    from: prev_state.to_string(),
                    to: next_state.to_string(),
                    distance_m: dist_after,
                });
            }

            if knockback_m > 0.0 || recoil_m > 0.0 {
                enforce_min_separation(&mut self.player.pos, &mut self.enemies);
                self.update_body_blocks();
            }
            res
        } else {
            self.push_log(CombatEvent::PlayerKravStrikeResolved {
                target_id,
                technique,
                after_feint,
                distance_m: None,
                resolution: StrikeResolution::OutOfRange,
                enemy_hp_before: None,
                enemy_hp_after: None,
                knockback_m: 0.0,
            });
            StrikeResolution::OutOfRange
        };
        self.audit_anomalies();
        res
    }

    /// Resolves a player grapple against `target_id` and records structured resolution & state transition logs.
    pub fn resolve_player_grapple(&mut self, target_id: EntityId) -> GrappleResolution {
        self.audit_anomalies();
        let res = if let Some(idx) = self.enemies.iter().position(|e| e.id == target_id) {
            let dist = self.player.pos.distance(self.enemies[idx].pos);
            let hp_before = self.enemies[idx].hp;
            let prev_state = enemy_state_label(&self.enemies[idx].state);
            let res = combat::resolve_player_grapple(&self.player, &mut self.enemies[idx]);
            let hp_after = self.enemies[idx].hp;
            let next_state = enemy_state_label(&self.enemies[idx].state);

            self.push_log(CombatEvent::PlayerGrappleResolved {
                target_id,
                distance_m: Some(dist),
                resolution: res,
                enemy_hp_before: Some(hp_before),
                enemy_hp_after: Some(hp_after),
            });

            if prev_state != next_state {
                self.push_log(CombatEvent::EnemyStateChanged {
                    enemy_id: target_id,
                    from: prev_state.to_string(),
                    to: next_state.to_string(),
                    distance_m: dist,
                });
            }
            res
        } else {
            self.push_log(CombatEvent::PlayerGrappleResolved {
                target_id,
                distance_m: None,
                resolution: GrappleResolution::OutOfRange,
                enemy_hp_before: None,
                enemy_hp_after: None,
            });
            GrappleResolution::OutOfRange
        };
        self.audit_anomalies();
        res
    }

    /// Advances deterministic xorshift64 PRNG and returns a roll in `1..=100`.
    pub fn next_roll_pct(&mut self) -> u8 {
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x % 100) + 1) as u8
    }

    /// Counts active enemies within `radius_m` of the player.
    pub fn nearby_active_enemy_count(&self, radius_m: f32) -> usize {
        self.enemies
            .iter()
            .filter(|e| e.is_active() && self.player.pos.distance(e.pos) <= radius_m)
            .count()
    }

    /// Returns the estimated success probability (`Some(15..=98)`) for probabilistic combat commands.
    pub fn command_success_chance_pct(&self, cmd: &PlayerCommand) -> Option<u8> {
        let nearby = self.nearby_active_enemy_count(2.0);
        match *cmd {
            PlayerCommand::Strike { target_id, zone } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(strike_success_chance_pct(
                    &self.player,
                    enemy,
                    nearby,
                    zone == StrikeZone::Low,
                    false,
                ))
            }
            PlayerCommand::KravStrike {
                target_id,
                technique,
            } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(strike_success_chance_pct(
                    &self.player,
                    enemy,
                    nearby,
                    technique == StrikeTechnique::GroinKick,
                    technique == StrikeTechnique::PushKick,
                ))
            }
            PlayerCommand::Grapple { target_id } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(grapple_success_chance_pct(&self.player, enemy, nearby))
            }
            PlayerCommand::GuardCounter | PlayerCommand::ParrySlip { .. } => {
                let target_enemy = self
                    .player
                    .target_id
                    .and_then(|id| self.enemies.iter().find(|e| e.id == id && e.is_active()))
                    .or_else(|| self.enemies.iter().find(|e| e.is_active()))?;
                Some(defense_success_chance_pct(&self.player, target_enemy, nearby))
            }
            _ => None,
        }
    }

    /// Probabilistic strike resolution used during live timeline progression.
    pub fn resolve_player_strike_probabilistic(
        &mut self,
        target_id: EntityId,
        zone: StrikeZone,
        after_feint: bool,
    ) -> StrikeResolution {
        let cmd = PlayerCommand::Strike { target_id, zone };
        if let Some(chance) = self.command_success_chance_pct(&cmd) {
            if self.next_roll_pct() > chance {
                let dist = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| self.player.pos.distance(e.pos));
                let hp = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| e.hp);
                self.push_log(CombatEvent::PlayerStrikeResolved {
                    target_id,
                    zone,
                    after_feint,
                    distance_m: dist,
                    resolution: StrikeResolution::Evaded,
                    enemy_hp_before: hp,
                    enemy_hp_after: hp,
                });
                return StrikeResolution::Evaded;
            }
        }
        self.resolve_player_strike(target_id, zone, after_feint)
    }

    /// Probabilistic signature Krav Maga strike resolution used during live timeline progression.
    pub fn resolve_player_krav_strike_probabilistic(
        &mut self,
        target_id: EntityId,
        technique: StrikeTechnique,
        after_feint: bool,
    ) -> StrikeResolution {
        let cmd = PlayerCommand::KravStrike {
            target_id,
            technique,
        };
        if let Some(chance) = self.command_success_chance_pct(&cmd) {
            if self.next_roll_pct() > chance {
                let dist = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| self.player.pos.distance(e.pos));
                let hp = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| e.hp);
                self.push_log(CombatEvent::PlayerKravStrikeResolved {
                    target_id,
                    technique,
                    after_feint,
                    distance_m: dist,
                    resolution: StrikeResolution::Evaded,
                    enemy_hp_before: hp,
                    enemy_hp_after: hp,
                    knockback_m: 0.0,
                });
                return StrikeResolution::Evaded;
            }
        }
        self.resolve_player_krav_strike(target_id, technique, after_feint)
    }

    /// Probabilistic grapple resolution used during live timeline progression.
    pub fn resolve_player_grapple_probabilistic(&mut self, target_id: EntityId) -> GrappleResolution {
        let cmd = PlayerCommand::Grapple { target_id };
        if let Some(chance) = self.command_success_chance_pct(&cmd) {
            if self.next_roll_pct() > chance {
                let dist = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| self.player.pos.distance(e.pos));
                let hp = self
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id)
                    .map(|e| e.hp);
                self.push_log(CombatEvent::PlayerGrappleResolved {
                    target_id,
                    distance_m: dist,
                    resolution: GrappleResolution::Resisted,
                    enemy_hp_before: hp,
                    enemy_hp_after: hp,
                });
                return GrappleResolution::Resisted;
            }
        }
        self.resolve_player_grapple(target_id)
    }

    /// Returns whether the `ESCAPE` action is currently unlocked.
    pub fn is_escape_unlocked(&self) -> bool {
        can_escape(&self.player, &self.enemies)
    }

    /// Returns the visibility classification (`InFov` or `OutOfFov`) for a given enemy.
    pub fn enemy_visibility(&self, enemy: &Enemy) -> FovVisibility {
        classify_fov(self.player.pos, self.player.look_angle_deg, enemy.pos)
    }

    /// Recomputes `Body Block` status for active enemies relative to the player.
    pub fn update_body_blocks(&mut self) {
        let positions: Vec<(u32, Vec2, bool)> = self
            .enemies
            .iter()
            .map(|e| (e.id, e.pos, e.is_active()))
            .collect();

        let mut transitions: Vec<(EntityId, &'static str, &'static str, f32)> = Vec::new();
        let player_pos = self.player.pos;

        for enemy in &mut self.enemies {
            if !enemy.is_active() {
                continue;
            }
            let prev_label = enemy_state_label(&enemy.state);
            let blocked_by_other = positions.iter().any(|&(other_id, other_pos, other_active)| {
                other_id != enemy.id
                    && other_active
                    && is_body_blocked(
                        player_pos,
                        other_pos,
                        enemy.pos,
                        BODY_BLOCK_HALF_ANGLE_DEG,
                    )
            });

            if blocked_by_other
                && !matches!(
                    enemy.state,
                    EnemyState::Stagger { .. } | EnemyState::Neutralized
                )
            {
                enemy.state = EnemyState::Blocked;
            } else if matches!(enemy.state, EnemyState::Blocked) && !blocked_by_other {
                enemy.state = EnemyState::Stalk;
            }

            let next_label = enemy_state_label(&enemy.state);
            if prev_label != next_label {
                transitions.push((enemy.id, prev_label, next_label, player_pos.distance(enemy.pos)));
            }
        }

        for (enemy_id, from, to, distance_m) in transitions {
            self.push_log(CombatEvent::EnemyStateChanged {
                enemy_id,
                from: from.to_string(),
                to: to.to_string(),
                distance_m,
            });
        }
    }

    /// Applies a player command at a Decision Point.
    pub fn apply_command(&mut self, cmd: PlayerCommand) {
        timeline::apply_player_command(self, cmd);
    }

    /// Advances the simulation by a single tick and checks for Decision Points.
    pub fn step_tick(&mut self) -> TickStepResult {
        if self.outcome != GameOutcome::Ongoing {
            self.audit_anomalies();
            return TickStepResult {
                tick: self.tick,
                paused_at: None,
                outcome: self.outcome,
            };
        }

        self.tick += 1;
        self.audit_anomalies();

        self.pending_cues.clear();
        self.update_body_blocks();

        let paused_at = timeline::advance_one_tick(self);
        let prev_outcome = self.outcome;
        self.outcome = evaluate_outcome(&self.player, &self.enemies);

        if self.outcome != prev_outcome {
            self.push_log(CombatEvent::OutcomeChanged {
                from: prev_outcome,
                to: self.outcome,
            });
        }

        if let Some(ref reason) = paused_at {
            self.push_log(CombatEvent::DecisionPointTriggered {
                reason: reason.clone(),
            });
        }

        let active_enemies = self.enemies.iter().filter(|e| e.is_active()).count();
        self.push_log(CombatEvent::TickStepped {
            player_state: player_state_label(&self.player.state).to_string(),
            player_hp: self.player.hp,
            player_pos: self.player.pos,
            active_enemies,
            cues_emitted: self.pending_cues.len(),
            paused_at: paused_at.clone(),
            outcome: self.outcome,
        });

        self.audit_anomalies();
        self.replay.record(self.tick, &self.player, &self.enemies);

        TickStepResult {
            tick: self.tick,
            paused_at,
            outcome: self.outcome,
        }
    }

    /// Runs ticks until a Decision Point is reached, the match ends, or `max_ticks` elapses.
    pub fn run_until_decision(&mut self, max_ticks: u64) -> TickStepResult {
        for _ in 0..max_ticks {
            let res = self.step_tick();
            if res.paused_at.is_some() || res.outcome != GameOutcome::Ongoing {
                return res;
            }
        }
        TickStepResult {
            tick: self.tick,
            paused_at: None,
            outcome: self.outcome,
        }
    }

    /// Returns a list of currently valid player commands based on HFSM state.
    pub fn available_commands(&self) -> Vec<PlayerCommand> {
        timeline::available_commands(self)
    }
}

/// Convenience helper to check if the player is currently in `Observe`.
pub fn is_player_observing(player: &Player) -> bool {
    matches!(player.state, PlayerState::Observe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_scenario_clamps_and_builds_expected_layouts() {
        let w1 = SimulationWorld::preset_scenario(1);
        assert_eq!(w1.enemies.len(), 1);
        assert_eq!(w1.enemies[0].id, 1);
        assert_eq!(w1.enemies[0].role, EnemyRole::Engager);
        assert_eq!(w1.enemies[0].pos, Vec2::new(2.2, 0.2));
        assert_eq!(w1.player.target_id, Some(1));
        assert!(w1.is_healthy());

        let w2 = SimulationWorld::preset_scenario(2);
        assert_eq!(w2.enemies.len(), 2);
        assert_eq!(w2.enemies[0].role, EnemyRole::Engager);
        assert_eq!(w2.enemies[0].pos, Vec2::new(2.2, 0.2));
        assert_eq!(w2.enemies[1].id, 2);
        assert_eq!(w2.enemies[1].role, EnemyRole::Flanker);
        assert_eq!(w2.enemies[1].pos, Vec2::new(1.5, 2.4));
        assert_eq!(w2.player.target_id, Some(1));
        assert!(w2.is_healthy());

        let w3 = SimulationWorld::preset_scenario(3);
        let default_w = SimulationWorld::default_1v3_scenario();
        assert_eq!(w3.enemies.len(), 3);
        assert_eq!(w3.enemies[0].role, EnemyRole::Engager);
        assert_eq!(w3.enemies[1].role, EnemyRole::Flanker);
        assert_eq!(w3.enemies[2].role, EnemyRole::Circler);
        assert_eq!(w3.enemies[2].pos, Vec2::new(3.2, -1.8));
        assert_eq!(w3.player.target_id, default_w.player.target_id);
        assert_eq!(w3.enemies.len(), default_w.enemies.len());
        assert!(w3.is_healthy());

        // Clamping bounds
        assert_eq!(SimulationWorld::preset_scenario(0).enemies.len(), 1);
        assert_eq!(SimulationWorld::preset_scenario(9).enemies.len(), 3);
    }
}
