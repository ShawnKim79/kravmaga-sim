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
pub mod terrain;
pub mod timeline;

use combat::{
    can_escape_in_terrain, compute_attrition_level, defense_success_chance_pct,
    disarm_success_chance_pct, enforce_min_separation_in_terrain, evaluate_outcome_in_terrain,
    grapple_success_chance_pct, guard_success_chance_pct, krav_strike_success_chance_pct,
    strike_zone_success_chance_pct, DisarmResolution, GameOutcome, GrappleResolution,
    StrikeResolution,
};
use fov::{classify_fov, classify_fov_with_los, is_body_blocked, BlindSpotCue, FovVisibility};
pub use log::{AnomalyKind, CombatEvent, CombatHealthReport, CombatLogEntry};
use log::{
    enemy_state_label, inspect_world_anomalies, player_state_label, snapshot_enemy_distances,
};
use replay::ReplayBuffer;
pub use state::{CombatStyle, EnemyProfile, EnemyWeapon, SkillTier};
use state::{
    Enemy, EnemyRole, EnemyState, EntityId, Player, PlayerState, StrikeTechnique, StrikeZone, Tick,
    Vec2,
};
pub use terrain::{ExitKind, ExitZone, ObstacleKind, ObstacleRect, TerrainMap, TerrainPreset};
use timeline::{PlayerCommand, TickStepResult};

/// Default occlusion half-angle (degrees) used for the Body Block rule.
pub const BODY_BLOCK_HALF_ANGLE_DEG: f32 = 15.0;

/// Root simulation state containing the player, enemies, terrain, tick clock, replay log, and structured combat log.
#[derive(Debug, Clone)]
pub struct SimulationWorld {
    pub tick: Tick,
    pub player: Player,
    pub enemies: Vec<Enemy>,
    pub terrain: TerrainMap,
    /// Cumulative protracted-fight attrition pressure (`0..=4`), escalating after `ATTRITION_GRACE_TICKS`.
    pub attrition_level: u8,
    pub replay: ReplayBuffer,
    pub combat_logs: Vec<CombatLogEntry>,
    pub pending_cues: Vec<BlindSpotCue>,
    pub outcome: GameOutcome,
    /// Deterministic PRNG state for probabilistic technique resolution.
    pub rng_state: u64,
}

impl SimulationWorld {
    /// Creates a new open-field scenario with the given player and enemy initial states.
    pub fn new(player: Player, enemies: Vec<Enemy>) -> Self {
        Self::new_with_terrain(player, enemies, TerrainMap::from_preset(TerrainPreset::OpenField))
    }

    /// Creates a new scenario with an explicit [`TerrainMap`], resolving initial terrain/entity
    /// clearances and running an initial exit-discovery scan.
    pub fn new_with_terrain(
        mut player: Player,
        mut enemies: Vec<Enemy>,
        terrain: TerrainMap,
    ) -> Self {
        enforce_min_separation_in_terrain(&mut player.pos, &mut enemies, &terrain);
        let mut world = Self {
            tick: 0,
            player,
            enemies,
            terrain,
            attrition_level: 0,
            replay: ReplayBuffer::new(),
            combat_logs: Vec::new(),
            pending_cues: Vec::new(),
            outcome: GameOutcome::Ongoing,
            rng_state: 0x4B52_4156_2026_0001,
        };
        world.push_log(CombatEvent::ScenarioInitialized {
            player_hp: world.player.hp,
            enemy_count: world.enemies.len(),
        });
        let initial_profiles: Vec<(EntityId, EnemyProfile)> = world
            .enemies
            .iter()
            .map(|e| (e.id, e.profile))
            .collect();
        for (enemy_id, profile) in initial_profiles {
            world.push_log(CombatEvent::EnemyProfileAssigned { enemy_id, profile });
        }
        world.update_exit_discovery();
        world.replay.record_with_terrain(
            world.tick,
            &world.player,
            &world.enemies,
            &world.terrain,
            world.attrition_level,
        );
        world.audit_anomalies();
        world
    }

    /// Creates a 1v1 duel scenario against a single [`Enemy`] configured with `profile` at `distance_m`.
    pub fn profiled_duel(profile: EnemyProfile, distance_m: f32) -> Self {
        let mut player = Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let dist = distance_m.max(combat::MIN_COMBAT_DISTANCE_M);
        let label = format!(
            "{}-{}-{}",
            profile.style.label(),
            profile.skill.label(),
            profile.weapon.label()
        );
        let enemy =
            Enemy::new_with_profile(1, label, Vec2::new(dist, 0.0), 80, EnemyRole::Engager, profile);
        Self::new(player, vec![enemy])
    }

    /// Creates a preset 1v1, 1v2, or 1v3 Krav Maga scenario in [`TerrainPreset::OpenField`]
    /// (count clamped to `1..=3`).
    pub fn preset_scenario(enemy_count: usize) -> Self {
        Self::preset_scenario_with_terrain(enemy_count, TerrainPreset::OpenField)
    }

    /// Creates a preset 1v1, 1v2, or 1v3 Krav Maga scenario on the given [`TerrainPreset`]
    /// with collision-free player and enemy spawns.
    pub fn preset_scenario_with_terrain(enemy_count: usize, preset: TerrainPreset) -> Self {
        let count = enemy_count.clamp(1, 3);
        let terrain = TerrainMap::from_preset(preset);
        let mut player = Player::new(
            terrain.default_player_pos,
            terrain.default_player_look_deg,
            100,
        );
        if count <= 2 {
            player.target_id = Some(1);
        }
        let enemies = terrain
            .preset_enemy_spawns(count)
            .into_iter()
            .map(|(id, name, pos, hp, role)| Enemy::new(id, name, pos, hp, role))
            .collect();
        Self::new_with_terrain(player, enemies, terrain)
    }

    /// Creates a default 1v3 Krav Maga prototype scenario for quick testing.
    pub fn default_1v3_scenario() -> Self {
        Self::preset_scenario(3)
    }

    /// Returns current protracted-fight attrition pressure (`0..=4`).
    pub fn protracted_pressure(&self) -> u8 {
        self.attrition_level
    }

    /// Scans all undiscovered terrain exits against the player's `±55°` forward FOV and
    /// terrain line-of-sight (`blocks_los`). Newly spotted exits are marked `discovered = true`
    /// and emit [`CombatEvent::ExitDiscovered`]. Returns the IDs newly discovered on this call.
    pub fn update_exit_discovery(&mut self) -> Vec<u32> {
        let player_pos = self.player.pos;
        let look_deg = self.player.look_angle_deg;

        let mut newly_discovered: Vec<(u32, String, ExitKind, f32)> = Vec::new();
        for exit in &self.terrain.exits {
            if exit.discovered {
                continue;
            }
            if classify_fov(player_pos, look_deg, exit.center) == FovVisibility::InFov
                && self.terrain.has_line_of_sight(player_pos, exit.center)
            {
                newly_discovered.push((
                    exit.id,
                    exit.label.clone(),
                    exit.kind,
                    exit.distance_to(player_pos),
                ));
            }
        }

        let mut ids = Vec::with_capacity(newly_discovered.len());
        for (exit_id, label, kind, distance_m) in newly_discovered {
            if let Some(exit) = self.terrain.exits.iter_mut().find(|e| e.id == exit_id) {
                exit.discovered = true;
            }
            ids.push(exit_id);
            self.push_log(CombatEvent::ExitDiscovered {
                exit_id,
                label,
                kind,
                distance_m,
            });
        }
        ids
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
            if !self.terrain.has_line_of_sight(self.player.pos, self.enemies[idx].pos) {
                self.push_log(CombatEvent::PlayerStrikeResolved {
                    target_id,
                    zone,
                    after_feint,
                    distance_m: Some(dist),
                    resolution: StrikeResolution::OutOfRange,
                    enemy_hp_before: Some(hp_before),
                    enemy_hp_after: Some(hp_before),
                });
                self.audit_anomalies();
                return StrikeResolution::OutOfRange;
            }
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
                    recoil_m = combat::apply_player_recoil_in_terrain(
                        &mut self.player.pos,
                        impact,
                        recoil_scale,
                        &obstacles,
                        &self.terrain,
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
                enforce_min_separation_in_terrain(
                    &mut self.player.pos,
                    &mut self.enemies,
                    &self.terrain,
                );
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
            if !self.terrain.has_line_of_sight(self.player.pos, pos_before) {
                self.push_log(CombatEvent::PlayerKravStrikeResolved {
                    target_id,
                    technique,
                    after_feint,
                    distance_m: Some(dist),
                    resolution: StrikeResolution::OutOfRange,
                    enemy_hp_before: Some(hp_before),
                    enemy_hp_after: Some(hp_before),
                    knockback_m: 0.0,
                });
                self.audit_anomalies();
                return StrikeResolution::OutOfRange;
            }
            let res = combat::resolve_player_krav_strike(
                &self.player,
                &mut self.enemies[idx],
                technique,
                after_feint,
            );
            let desired_after_kb = self.enemies[idx].pos;
            let raw_knockback_m = pos_before.distance(desired_after_kb);
            if raw_knockback_m > 0.0 {
                let obstacles: Vec<Vec2> = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != idx)
                    .map(|(_, e)| e.pos)
                    .collect();
                self.enemies[idx].pos = combat::move_with_terrain_collision(
                    pos_before,
                    desired_after_kb,
                    &obstacles,
                    combat::MIN_COMBAT_DISTANCE_M,
                    &self.terrain,
                );
            }
            let knockback_m = pos_before.distance(self.enemies[idx].pos);
            if raw_knockback_m > 0.0
                && (knockback_m + 1e-3 < raw_knockback_m
                    || self.enemies[idx].pos.distance(desired_after_kb) > 1e-3)
            {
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
                    recoil_m = combat::apply_player_recoil_in_terrain(
                        &mut self.player.pos,
                        impact,
                        recoil_scale,
                        &obstacles,
                        &self.terrain,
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
                enforce_min_separation_in_terrain(
                    &mut self.player.pos,
                    &mut self.enemies,
                    &self.terrain,
                );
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
            if !self.terrain.has_line_of_sight(self.player.pos, self.enemies[idx].pos) {
                self.push_log(CombatEvent::PlayerGrappleResolved {
                    target_id,
                    distance_m: Some(dist),
                    resolution: GrappleResolution::OutOfRange,
                    enemy_hp_before: Some(hp_before),
                    enemy_hp_after: Some(hp_before),
                });
                self.audit_anomalies();
                return GrappleResolution::OutOfRange;
            }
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

    /// Resolves a player disarm attempt against `target_id`, updating the enemy's weapon to
    /// [`EnemyWeapon::Unarmed`] on success and recording structured combat & state transition logs.
    pub fn resolve_player_disarm(&mut self, target_id: EntityId) -> DisarmResolution {
        self.audit_anomalies();
        let res = if let Some(idx) = self.enemies.iter().position(|e| e.id == target_id) {
            let dist = self.player.pos.distance(self.enemies[idx].pos);
            let weapon_before = self.enemies[idx].profile.weapon;
            let prev_state = enemy_state_label(&self.enemies[idx].state);
            if !self.terrain.has_line_of_sight(self.player.pos, self.enemies[idx].pos) {
                let profile_after = self.enemies[idx].profile;
                self.push_log(CombatEvent::PlayerDisarmResolved {
                    target_id,
                    enemy_profile: profile_after,
                    weapon_before,
                    weapon_after: weapon_before,
                    distance_m: Some(dist),
                    resolution: DisarmResolution::OutOfRange,
                });
                self.audit_anomalies();
                return DisarmResolution::OutOfRange;
            }
            let res = combat::resolve_player_disarm(&self.player, &mut self.enemies[idx]);
            let profile_after = self.enemies[idx].profile;
            let weapon_after = profile_after.weapon;
            let next_state = enemy_state_label(&self.enemies[idx].state);

            self.push_log(CombatEvent::PlayerDisarmResolved {
                target_id,
                enemy_profile: profile_after,
                weapon_before,
                weapon_after,
                distance_m: Some(dist),
                resolution: res,
            });

            if weapon_before != weapon_after {
                self.push_log(CombatEvent::EnemyProfileAssigned {
                    enemy_id: target_id,
                    profile: profile_after,
                });
            }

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
            self.push_log(CombatEvent::PlayerDisarmResolved {
                target_id,
                enemy_profile: EnemyProfile::default(),
                weapon_before: EnemyWeapon::Unarmed,
                weapon_after: EnemyWeapon::Unarmed,
                distance_m: None,
                resolution: DisarmResolution::OutOfRange,
            });
            DisarmResolution::OutOfRange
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

    /// Selects the most urgent active threat for defensive probability evaluation:
    /// prefers enemies currently in `Strike`, then `Telegraph` / `Grapple` (soonest remaining ticks,
    /// then nearest distance), falling back to `player.target_id` or the nearest active enemy.
    pub fn primary_defense_threat_enemy(&self) -> Option<&Enemy> {
        let imminent = self
            .enemies
            .iter()
            .filter(|e| {
                e.is_active()
                    && matches!(
                        e.state,
                        EnemyState::Strike { .. }
                            | EnemyState::Telegraph { .. }
                            | EnemyState::Grapple { .. }
                    )
            })
            .min_by(|a, b| {
                let rank = |state: &EnemyState| -> (u8, u64) {
                    match *state {
                        EnemyState::Strike { remaining_ticks } => (0, remaining_ticks),
                        EnemyState::Grapple { remaining_ticks }
                        | EnemyState::Telegraph { remaining_ticks } => (1, remaining_ticks),
                        _ => (2, u64::MAX),
                    }
                };
                rank(&a.state)
                    .cmp(&rank(&b.state))
                    .then_with(|| {
                        let da = self.player.pos.distance(a.pos);
                        let db = self.player.pos.distance(b.pos);
                        da.total_cmp(&db)
                    })
                    .then_with(|| a.id.cmp(&b.id))
            });
        if imminent.is_some() {
            return imminent;
        }
        self.player
            .target_id
            .and_then(|id| self.enemies.iter().find(|e| e.id == id && e.is_active()))
            .or_else(|| {
                self.enemies
                    .iter()
                    .filter(|e| e.is_active())
                    .min_by(|a, b| {
                        let da = self.player.pos.distance(a.pos);
                        let db = self.player.pos.distance(b.pos);
                        da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
                    })
            })
    }

    /// Returns the estimated success probability (`Some(0..=98)`) for probabilistic combat commands.
    ///
    /// For `GuardCounter` and `ParrySlip`, evaluates against [`Self::primary_defense_threat_enemy`]
    /// so the displayed chance matches the live attack resolution roll (`0%` for `GuardCounter`
    /// against unguardable `Firearm`, blind-spot, or `Grapple` threats).
    pub fn command_success_chance_pct(&self, cmd: &PlayerCommand) -> Option<u8> {
        let nearby = self.nearby_active_enemy_count(2.0);
        match *cmd {
            PlayerCommand::Strike { target_id, zone } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(strike_zone_success_chance_pct(
                    &self.player,
                    enemy,
                    nearby,
                    zone,
                ))
            }
            PlayerCommand::KravStrike {
                target_id,
                technique,
            } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(krav_strike_success_chance_pct(
                    &self.player,
                    enemy,
                    nearby,
                    technique,
                ))
            }
            PlayerCommand::Grapple { target_id } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                Some(grapple_success_chance_pct(&self.player, enemy, nearby))
            }
            PlayerCommand::Disarm { target_id } => {
                let enemy = self.enemies.iter().find(|e| e.id == target_id && e.is_active())?;
                if !enemy.profile.weapon.is_armed() {
                    return None;
                }
                Some(disarm_success_chance_pct(
                    &self.player,
                    enemy,
                    nearby,
                    self.player.feint_primed,
                ))
            }
            PlayerCommand::GuardCounter => {
                let threat = self.primary_defense_threat_enemy()?;
                Some(guard_success_chance_pct(&self.player, threat, nearby))
            }
            PlayerCommand::ParrySlip { .. } => {
                let threat = self.primary_defense_threat_enemy()?;
                Some(defense_success_chance_pct(&self.player, threat, nearby))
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
        if let Some(enemy) = self.enemies.iter().find(|e| e.id == target_id) {
            if !self.terrain.has_line_of_sight(self.player.pos, enemy.pos) {
                return self.resolve_player_strike(target_id, zone, after_feint);
            }
        }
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
        if let Some(enemy) = self.enemies.iter().find(|e| e.id == target_id) {
            if !self.terrain.has_line_of_sight(self.player.pos, enemy.pos) {
                return self.resolve_player_krav_strike(target_id, technique, after_feint);
            }
        }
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
        if let Some(enemy) = self.enemies.iter().find(|e| e.id == target_id) {
            if !self.terrain.has_line_of_sight(self.player.pos, enemy.pos) {
                return self.resolve_player_grapple(target_id);
            }
        }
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

    /// Probabilistic close-quarters disarm resolution used during live timeline progression.
    pub fn resolve_player_disarm_probabilistic(
        &mut self,
        target_id: EntityId,
        after_feint: bool,
    ) -> DisarmResolution {
        let Some(idx) = self.enemies.iter().position(|e| e.id == target_id) else {
            return self.resolve_player_disarm(target_id);
        };
        let enemy = &self.enemies[idx];
        if !enemy.is_active() {
            return self.resolve_player_disarm(target_id);
        }
        if !enemy.profile.weapon.is_armed() {
            return self.resolve_player_disarm(target_id);
        }
        let dist = self.player.pos.distance(enemy.pos);
        if dist > enemy.profile.weapon.spec().disarm_range_m
            || !self.terrain.has_line_of_sight(self.player.pos, enemy.pos)
        {
            return self.resolve_player_disarm(target_id);
        }

        let nearby = self.nearby_active_enemy_count(2.0);
        let chance = disarm_success_chance_pct(&self.player, enemy, nearby, after_feint);
        if self.next_roll_pct() > chance {
            let profile = self.enemies[idx].profile;
            let weapon = profile.weapon;
            let chip_damage = weapon.spec().disarm_resist_chip_damage;
            if chip_damage > 0 {
                self.player.hp = (self.player.hp - chip_damage).max(0);
            }
            let res = DisarmResolution::Resisted { chip_damage };
            self.push_log(CombatEvent::PlayerDisarmResolved {
                target_id,
                enemy_profile: profile,
                weapon_before: weapon,
                weapon_after: weapon,
                distance_m: Some(dist),
                resolution: res,
            });
            self.audit_anomalies();
            return res;
        }
        self.resolve_player_disarm(target_id)
    }

    /// Returns whether the `ESCAPE` action is currently unlocked for the active terrain.
    pub fn is_escape_unlocked(&self) -> bool {
        can_escape_in_terrain(&self.player, &self.enemies, &self.terrain)
    }

    /// Returns whether the player has an unobstructed terrain line of sight (`blocks_los`) to `pos`.
    pub fn has_line_of_sight_to(&self, pos: Vec2) -> bool {
        self.terrain.has_line_of_sight(self.player.pos, pos)
    }

    /// Returns the visibility classification (`InFov` or `OutOfFov`) for a given enemy,
    /// accounting for both `±55°` forward FOV and terrain `blocks_los` occlusion.
    pub fn enemy_visibility(&self, enemy: &Enemy) -> FovVisibility {
        classify_fov_with_los(
            self.player.pos,
            self.player.look_angle_deg,
            enemy.pos,
            &self.terrain,
        )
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
        let active_before = self.enemies.iter().filter(|e| e.is_active()).count();
        self.attrition_level = compute_attrition_level(self.tick, active_before);
        self.audit_anomalies();

        self.pending_cues.clear();
        self.update_body_blocks();

        let paused_at = timeline::advance_one_tick(self);
        self.update_exit_discovery();
        let prev_outcome = self.outcome;
        self.outcome = evaluate_outcome_in_terrain(&self.player, &self.enemies, &self.terrain);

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
        self.replay.record_with_terrain(
            self.tick,
            &self.player,
            &self.enemies,
            &self.terrain,
            self.attrition_level,
        );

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

    #[test]
    fn enemy_profile_enums_stats_and_timing_differentiate_across_attributes() {
        assert_eq!(CombatStyle::ALL.len(), 5);
        assert_eq!(SkillTier::ALL.len(), 4);
        assert_eq!(EnemyWeapon::ALL.len(), 4);
        assert_eq!(CombatStyle::default(), CombatStyle::Thug);
        assert_eq!(SkillTier::default(), SkillTier::Novice);
        assert_eq!(EnemyWeapon::default(), EnemyWeapon::Unarmed);

        // Legacy Enemy::new must preserve exact baseline role stats for compatibility.
        let baseline = Enemy::new(1, "Base", Vec2::new(2.0, 0.0), 80, EnemyRole::Engager);
        assert_eq!(baseline.profile, EnemyProfile::default());
        assert_eq!(
            baseline.stats,
            state::FighterStats::for_enemy_role(EnemyRole::Engager)
        );
        assert_eq!(baseline.profile.telegraph_ticks(false), 5);
        assert_eq!(baseline.profile.telegraph_ticks(true), 4);
        assert_eq!(baseline.profile.guard_duration_ticks(), 4);
        assert_eq!(baseline.profile.recover_ticks(), 6);

        // Style differentiates FighterStats (Grappler strength/weight, Boxer physicality).
        let boxer = Enemy::new(1, "Boxer", Vec2::new(2.0, 0.0), 80, EnemyRole::Engager)
            .with_profile(EnemyProfile::new(
                CombatStyle::Boxer,
                SkillTier::Novice,
                EnemyWeapon::Unarmed,
            ));
        let grappler = Enemy::new_with_profile(
            2,
            "Grappler",
            Vec2::new(2.0, 0.0),
            80,
            EnemyRole::Engager,
            EnemyProfile::new(
                CombatStyle::Grappler,
                SkillTier::Novice,
                EnemyWeapon::Unarmed,
            ),
        );
        assert!(boxer.stats.physical > baseline.stats.physical);
        assert!(grappler.stats.strength > baseline.stats.strength);
        assert!(grappler.stats.weight_kg > boxer.stats.weight_kg);

        // SkillTier scales stats, telegraph windup speed, and defensive reaction speed monotonically.
        let tiers: Vec<Enemy> = SkillTier::ALL
            .iter()
            .map(|&skill| {
                Enemy::new_with_profile(
                    1,
                    skill.label(),
                    Vec2::new(2.0, 0.0),
                    80,
                    EnemyRole::Engager,
                    EnemyProfile::new(CombatStyle::Thug, skill, EnemyWeapon::Unarmed),
                )
            })
            .collect();
        for pair in tiers.windows(2) {
            assert!(pair[1].stats.strength > pair[0].stats.strength);
            assert!(pair[1].stats.physical > pair[0].stats.physical);
            assert!(pair[1].stats.max_stamina > pair[0].stats.max_stamina);
            assert!(pair[1].profile.telegraph_ticks(false) < pair[0].profile.telegraph_ticks(false));
            assert!(
                pair[1].profile.defense_reaction_bonus_pct()
                    > pair[0].profile.defense_reaction_bonus_pct()
            );
            assert!(pair[1].profile.recover_ticks() < pair[0].profile.recover_ticks());
        }

        // Boxer has faster telegraph than Thug at equal skill; Blunt/Firearm add windup ticks.
        assert!(boxer.profile.telegraph_ticks(false) < baseline.profile.telegraph_ticks(false));
        let blunt = EnemyProfile::default().with_weapon(EnemyWeapon::Blunt);
        let firearm = EnemyProfile::default().with_weapon(EnemyWeapon::Firearm);
        assert!(blunt.telegraph_ticks(false) > baseline.profile.telegraph_ticks(false));
        assert!(firearm.telegraph_ticks(false) > baseline.profile.telegraph_ticks(false));
    }

    #[test]
    fn enemy_profile_propagates_to_replay_snapshot_combat_events_and_jsonl() {
        let player = Player::new(Vec2::ZERO, 0.0, 100);
        let p1 = EnemyProfile::new(CombatStyle::Boxer, SkillTier::Veteran, EnemyWeapon::Bladed);
        let p2 = EnemyProfile::new(CombatStyle::Grappler, SkillTier::Trained, EnemyWeapon::Blunt);
        let p3 = EnemyProfile::new(CombatStyle::Mixed, SkillTier::Untrained, EnemyWeapon::Firearm);
        let enemies = vec![
            Enemy::new_with_profile(1, "E1", Vec2::new(2.0, 0.0), 80, EnemyRole::Engager, p1),
            Enemy::new_with_profile(2, "E2", Vec2::new(1.8, 2.0), 75, EnemyRole::Flanker, p2),
            Enemy::new_with_profile(3, "E3", Vec2::new(3.5, -1.5), 70, EnemyRole::Circler, p3),
        ];
        let world = SimulationWorld::new(player, enemies);
        assert!(world.is_healthy());

        let frame0 = &world.replay.frames()[0];
        assert_eq!(frame0.enemies.len(), 3);
        assert_eq!(frame0.enemies[0].profile, p1);
        assert_eq!(frame0.enemies[1].profile, p2);
        assert_eq!(frame0.enemies[2].profile, p3);

        let replay_jsonl = world.replay.to_json_lines();
        assert!(replay_jsonl.contains("\"style\":\"BOXER\",\"skill\":\"VETERAN\",\"weapon\":\"BLADED\""));
        assert!(replay_jsonl.contains("\"style\":\"GRAPPLER\",\"skill\":\"TRAINED\",\"weapon\":\"BLUNT\""));
        assert!(replay_jsonl.contains("\"style\":\"MIXED\",\"skill\":\"UNTRAINED\",\"weapon\":\"FIREARM\""));

        for (id, expected) in [(1, p1), (2, p2), (3, p3)] {
            assert!(world.combat_logs.iter().any(|entry| matches!(
                entry.event,
                CombatEvent::EnemyProfileAssigned { enemy_id, profile }
                    if enemy_id == id && profile == expected
            )));
        }

        let log_jsonl = world.combat_logs_jsonl();
        assert_eq!(log_jsonl.lines().count(), world.combat_logs.len());
        assert!(log_jsonl.contains("EnemyProfile #1 style=BOXER skill=VETERAN weapon=BLADED"));
    }

    #[test]
    fn terrain_presets_1v1_1v2_1v3_initialize_healthy_and_populate_replay_and_logs() {
        for preset in TerrainPreset::ALL {
            for count in 1..=3 {
                let world = SimulationWorld::preset_scenario_with_terrain(count, preset);
                assert_eq!(world.terrain.preset, preset);
                assert_eq!(world.enemies.len(), count);
                assert_eq!(world.attrition_level, 0);
                assert_eq!(world.protracted_pressure(), 0);
                assert!(
                    world.is_healthy(),
                    "preset {preset:?} ({count} enemies) must initialize healthy, got {:?}",
                    world.anomalies()
                );

                let frame0 = &world.replay.frames()[0];
                assert_eq!(frame0.terrain_preset, preset);
                assert_eq!(frame0.attrition_level, 0);

                let replay_jsonl = world.replay.to_json_lines();
                assert!(replay_jsonl.contains(&format!("\"terrain\":\"{}\"", preset.label())));
                assert!(replay_jsonl.contains("\"discovered_exits\":["));
                assert!(replay_jsonl.contains("\"attrition_level\":0"));

                if preset == TerrainPreset::OpenField {
                    assert!(world.terrain.obstacles.is_empty());
                    assert!(world.terrain.exits.is_empty());
                } else {
                    assert!(!world.terrain.obstacles.is_empty());
                    assert!(!world.terrain.exits.is_empty());
                    // Initial look direction intentionally faces away from the exit to require scanning.
                    assert!(
                        world.terrain.exits.iter().all(|e| !e.discovered),
                        "preset {preset:?} exits must start undiscovered before scanning"
                    );
                    assert!(frame0.discovered_exit_ids.is_empty());
                }
            }
        }
    }
}
