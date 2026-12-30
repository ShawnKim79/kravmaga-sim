//! Temporary deterministic combat resolution rules, strike specs, and win/loss evaluation.

use crate::fov::{classify_fov, FovVisibility};
use crate::state::{
    Enemy, EnemyState, HitReactionKind, ImpactPhysics, KnockbackSlide, Player, PlayerState,
    StrikeTechnique, StrikeZone, Vec2,
};

/// Minimum physical separation (meters) so entities never overlap (3D humanoid shoulder/torso clearance).
pub const MIN_COMBAT_DISTANCE_M: f32 = 0.60;

/// Newton's 3rd-law reaction recoil multiplier applied to the attacker along `-dir_world`.
pub const PLAYER_RECOIL_FACTOR: f32 = 0.22;

/// Per-tick ground friction damping factor for enemy knockback velocity (`vel *= 0.60`).
pub const ENEMY_VEL_FRICTION_DAMPING: f32 = 0.60;

/// Speed threshold (meters/tick) below which damped enemy velocity snaps cleanly to zero.
pub const ENEMY_VEL_STOP_EPSILON: f32 = 0.01;

/// Reference human body mass (kg) used to normalize knockback velocity and knockdown stability.
pub const REFERENCE_WEIGHT_KG: f32 = 75.0;

/// Base physical impulse threshold required to knock down a fresh 75kg fighter in neutral stance.
pub const BASE_KNOCKDOWN_THRESHOLD: f32 = 0.36;

/// Fraction of the normal knockdown threshold needed when a sliding enemy trips against
/// a wall or another fighter during knockback.
pub const COLLISION_TRIP_THRESHOLD_FACTOR: f32 = 0.65;

/// Slide speed (meters/tick) below which an overpowered knockback transitions into `Knockdown`.
pub const KNOCKDOWN_SLIDE_FALL_SPEED_EPSILON: f32 = 0.14;

/// Default duration (ticks) an enemy stays knocked down on the mat before standing back up.
pub const KNOCKDOWN_DURATION_TICKS: u64 = 24;

/// Stamina spent by an enemy when pushing themselves back up from `Knockdown`.
pub const KNOCKDOWN_GETUP_STAMINA_COST: u8 = 15;

/// Half-extent (meters) of the playable dojo floor clamping movement and knockback displacement.
pub const ARENA_HALF_EXTENT_M: f32 = 6.5;

/// Close-quarters engagement threshold (meters): enemies within `1.0m` must attack or defend.
pub const CLOSE_COMBAT_RANGE_M: f32 = 1.0;

/// Grapple / clinch threshold (meters): within `0.85m`, grappling is available alongside strike/guard.
pub const GRAPPLE_RANGE_M: f32 = 0.85;

/// Minimum voluntary enemy approach distance (meters): enemies stop advancing once comfortably
/// inside attackable melee range (`STRIKE_APPROACH_DISTANCE_M = 1.30m`) so neither fighter
/// crowds past collision clearance.
pub const ENEMY_MIN_APPROACH_DISTANCE_M: f32 = STRIKE_APPROACH_DISTANCE_M;

/// Target stand-off distance (meters) for `PlayerCommand::Approach`: closes only into comfortable
/// strike range (`<= 1.4m..1.5m` for High/Mid/Low strikes, PalmHeel, PushKick, and GroinKick)
/// rather than walking chest-to-chest into `MIN_COMBAT_DISTANCE_M`.
pub const STRIKE_APPROACH_DISTANCE_M: f32 = 1.30;

/// Target clinch/elbow distance (meters) for `PlayerCommand::CloseIn` against a hit-stunned,
/// knocked-down, or recovering enemy: brings the player inside both `GRAPPLE_RANGE_M` (`0.85m`)
/// and `StrikeTechnique::Elbow` (`0.90m`) while staying safely above `MIN_COMBAT_DISTANCE_M` (`0.60m`).
pub const CLINCH_APPROACH_DISTANCE_M: f32 = 0.78;

/// Maximum melee strike distance in meters.
pub const MELEE_RANGE_M: f32 = 1.5;

/// Grapple frame data and impact specs.
pub const GRAPPLE_WINDUP_TICKS: u64 = 4;
pub const GRAPPLE_RECOVERY_TICKS: u64 = 5;
pub const GRAPPLE_DAMAGE: i32 = 15;
pub const GRAPPLE_STAGGER_TICKS: u64 = 24;

/// Simultaneous incapacitation duration required to unlock `ESCAPE` (2.0s at 10 ticks/s).
pub const ESCAPE_TICKS: u64 = 20;

/// Minimum separation distance (meters) counting as escaped/disengaged for an enemy.
pub const ESCAPE_DISTANCE_M: f32 = 4.0;

/// Step distance (meters) on successful `PARRY_SLIP`.
pub const PARRY_SLIP_DISTANCE_M: f32 = 1.2;

/// Stagger inflicted on an enemy whose strike is slipped via `PARRY_SLIP`.
pub const PARRY_SLIP_ENEMY_STAGGER_TICKS: u64 = 12;

/// Recovery ticks when a player's strike is guarded by an enemy.
pub const GUARDED_STRIKE_RECOVERY_TICKS: u64 = 6;

/// Per-zone frame/tick data for Krav Maga strikes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrikeSpec {
    pub windup_ticks: u64,
    pub recovery_ticks: u64,
    pub damage: i32,
    pub stagger_ticks: u64,
    /// Fraction of stagger applied even if the enemy guards (`0.5` for `LOW`).
    pub guard_stagger_penetration: f32,
}

impl StrikeZone {
    pub const fn spec(self) -> StrikeSpec {
        match self {
            StrikeZone::High => StrikeSpec {
                windup_ticks: 7,
                recovery_ticks: 6,
                damage: 30,
                stagger_ticks: 22,
                guard_stagger_penetration: 0.0,
            },
            StrikeZone::Mid => StrikeSpec {
                windup_ticks: 5,
                recovery_ticks: 5,
                damage: 20,
                stagger_ticks: 16,
                guard_stagger_penetration: 0.0,
            },
            StrikeZone::Low => StrikeSpec {
                windup_ticks: 4,
                recovery_ticks: 6,
                damage: 25,
                stagger_ticks: 28,
                guard_stagger_penetration: 0.5,
            },
        }
    }
}

/// Per-technique frame/tick, range, hit-reaction, and knockback data for signature Krav Maga strikes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TechniqueSpec {
    pub range_m: f32,
    pub windup_ticks: u64,
    pub recovery_ticks: u64,
    pub damage: i32,
    pub stagger_ticks: u64,
    /// Fraction of stagger applied even if the enemy guards (`0.5` for `GroinKick`).
    pub guard_stagger_penetration: f32,
    pub hit_reaction: HitReactionKind,
    /// Distance (meters) the enemy is pushed away along the player->enemy vector on hit.
    pub knockback_m: f32,
}

impl StrikeTechnique {
    pub const fn spec(self) -> TechniqueSpec {
        match self {
            StrikeTechnique::PalmHeel => TechniqueSpec {
                range_m: 1.5,
                windup_ticks: 5,
                recovery_ticks: 5,
                damage: 26,
                stagger_ticks: 22,
                guard_stagger_penetration: 0.0,
                hit_reaction: HitReactionKind::SnapBack,
                knockback_m: 0.0,
            },
            StrikeTechnique::PushKick => TechniqueSpec {
                range_m: 1.6,
                windup_ticks: 6,
                recovery_ticks: 6,
                damage: 18,
                stagger_ticks: 20,
                guard_stagger_penetration: 0.0,
                hit_reaction: HitReactionKind::Knockback,
                knockback_m: 0.80,
            },
            StrikeTechnique::GroinKick => TechniqueSpec {
                range_m: 1.4,
                windup_ticks: 4,
                recovery_ticks: 6,
                damage: 24,
                stagger_ticks: 28,
                guard_stagger_penetration: 0.5,
                hit_reaction: HitReactionKind::GroinClutch,
                knockback_m: 0.0,
            },
            StrikeTechnique::Elbow => TechniqueSpec {
                range_m: 0.9,
                windup_ticks: 4,
                recovery_ticks: 5,
                damage: 32,
                stagger_ticks: 24,
                guard_stagger_penetration: 0.0,
                hit_reaction: HitReactionKind::SnapBack,
                knockback_m: 0.0,
            },
            StrikeTechnique::HammerFist => TechniqueSpec {
                range_m: 1.4,
                windup_ticks: 4,
                recovery_ticks: 5,
                damage: 36,
                stagger_ticks: 26,
                guard_stagger_penetration: 0.4,
                hit_reaction: HitReactionKind::DoubleOver,
                knockback_m: 0.0,
            },
        }
    }

    pub const fn range_m(self) -> f32 {
        self.spec().range_m
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameOutcome {
    Ongoing,
    VictoryAllNeutralized,
    VictoryEscape,
    DefeatPlayerSubdued,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeResolution {
    Hit { damage: i32, stagger_ticks: u64 },
    CounterHit { damage: i32, stagger_ticks: u64 },
    Guarded { penetrated_stagger: u64 },
    Evaded,
    OutOfRange,
}

/// Computes strike success probability (`15..=98%`) from HP ratio, strength, physicality, stamina,
/// enemy state, and multi-opponent pressure.
pub fn strike_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    is_groin_kick: bool,
    is_push_kick: bool,
) -> u8 {
    let p_hp = (player.hp.max(0) as f32) / (player.max_hp.max(1) as f32);
    let e_hp = (enemy.hp.max(0) as f32) / (enemy.max_hp.max(1) as f32);
    let hp_delta = (p_hp - e_hp) * 14.0;

    let d_str = f32::from(player.stats.strength) - f32::from(enemy.stats.strength);
    let d_phy = f32::from(player.stats.physical) - f32::from(enemy.stats.physical);

    let stat_bonus = if is_groin_kick {
        // Groin kick neutralizes raw strength gap, relies on speed/timing
        d_phy * 0.45
    } else if is_push_kick {
        d_str * 0.40 + d_phy * 0.60
    } else {
        d_str * 0.25 + d_phy * 0.55
    };

    let state_bonus = match enemy.state {
        EnemyState::Knockdown { .. } => 30.0,
        EnemyState::Stagger { .. } => 25.0,
        EnemyState::Telegraph { .. } | EnemyState::Recover { .. } => 15.0,
        EnemyState::Guard { .. } => {
            if is_groin_kick {
                -5.0
            } else {
                -15.0
            }
        }
        _ => 0.0,
    };

    let feint_bonus = if player.feint_primed { 18.0 } else { 0.0 };
    let stamina_penalty = if player.stats.stamina < 30 { -12.0 } else { 0.0 };
    let crowd_penalty = -6.0 * (nearby_active_enemies.saturating_sub(1) as f32);

    let raw = 78.0 + hp_delta + stat_bonus + state_bonus + feint_bonus + stamina_penalty + crowd_penalty;
    raw.round().clamp(15.0, 98.0) as u8
}

/// Computes grapple/clinch success probability (`15..=98%`); heavily weighted by strength & HP.
pub fn grapple_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
) -> u8 {
    let p_hp = (player.hp.max(0) as f32) / (player.max_hp.max(1) as f32);
    let e_hp = (enemy.hp.max(0) as f32) / (enemy.max_hp.max(1) as f32);
    let hp_delta = (p_hp - e_hp) * 16.0;

    let d_str = f32::from(player.stats.strength) - f32::from(enemy.stats.strength);
    let d_phy = f32::from(player.stats.physical) - f32::from(enemy.stats.physical);

    let state_bonus = match enemy.state {
        EnemyState::Knockdown { .. } => 30.0,
        EnemyState::Stagger { .. } => 28.0,
        EnemyState::Recover { .. } => 14.0,
        _ => 0.0,
    };
    let stamina_penalty = if player.stats.stamina < 30 { -15.0 } else { 0.0 };
    let crowd_penalty = -8.0 * (nearby_active_enemies.saturating_sub(1) as f32);

    let raw = 68.0 + hp_delta + d_str * 0.80 + d_phy * 0.30 + state_bonus + stamina_penalty + crowd_penalty;
    raw.round().clamp(15.0, 98.0) as u8
}

/// Computes defensive counter/slip success probability (`20..=98%`).
pub fn defense_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
) -> u8 {
    let d_phy = f32::from(player.stats.physical) - f32::from(enemy.stats.physical);
    let stamina_penalty = if player.stats.stamina < 25 { -10.0 } else { 0.0 };
    let crowd_penalty = -5.0 * (nearby_active_enemies.saturating_sub(1) as f32);
    let raw = 84.0 + d_phy * 0.60 + stamina_penalty + crowd_penalty;
    raw.round().clamp(20.0, 98.0) as u8
}

/// Computes physical impact impulse, elevation factor, lateral rotational torque, and unit
/// force direction from attacker/defender stats, strike vector, and off-axis geometry.
pub fn compute_impact_physics(
    player: &Player,
    enemy: &Enemy,
    base_impulse: f32,
    height_factor: f32,
    intrinsic_torque: f32,
    multiplier: f32,
) -> ImpactPhysics {
    let strength_ratio =
        (f32::from(player.stats.strength) / f32::from(enemy.stats.strength.max(1)))
            .clamp(0.65, 1.55);
    let impulse = (base_impulse * strength_ratio * multiplier).max(0.0);
    let dir_world = (enemy.pos - player.pos).normalize_or_x();

    let look_rad = player.look_angle_deg.to_radians();
    let player_fwd = Vec2::new(look_rad.cos(), look_rad.sin());
    // 2D cross product equals sin(relative bearing): positive when target is off-axis to player's left.
    let off_axis = (player_fwd.x * dir_world.y - player_fwd.y * dir_world.x).clamp(-1.0, 1.0);
    let lateral_torque = (intrinsic_torque + off_axis * 0.65).clamp(-1.0, 1.0);

    ImpactPhysics {
        impulse,
        height_factor: height_factor.clamp(-1.0, 1.0),
        lateral_torque,
        dir_world,
    }
}

/// Computes the impulse threshold required to knock `enemy` off their feet based on
/// body weight, remaining HP ratio, remaining stamina ratio, and pre-hit stance stability.
pub fn compute_knockdown_threshold(enemy: &Enemy, pre_hit_state: &EnemyState) -> f32 {
    let weight_factor = (f32::from(enemy.stats.weight_kg.max(40)) / REFERENCE_WEIGHT_KG)
        .clamp(0.60, 1.60);
    let hp_ratio = (enemy.hp.max(0) as f32 / enemy.max_hp.max(1) as f32).clamp(0.0, 1.0);
    let hp_factor = 0.45 + 0.55 * hp_ratio;
    let stamina_ratio = enemy.stats.stamina_ratio().clamp(0.0, 1.0);
    let stamina_factor = 0.70 + 0.30 * stamina_ratio;
    let stance_factor = match pre_hit_state {
        EnemyState::Stagger { .. } => 0.65,
        EnemyState::Advance { .. }
        | EnemyState::Telegraph { .. }
        | EnemyState::Strike { .. }
        | EnemyState::Grapple { .. } => 0.72,
        EnemyState::Recover { .. } => 0.85,
        EnemyState::Guard { .. } => 1.20,
        EnemyState::Stalk | EnemyState::Blocked => 1.00,
        EnemyState::Knockdown { .. } | EnemyState::Neutralized => 0.50,
    };
    BASE_KNOCKDOWN_THRESHOLD * weight_factor * hp_factor * stamina_factor * stance_factor
}

fn apply_enemy_impact(enemy: &mut Enemy, impact: ImpactPhysics) {
    enemy.last_impact = Some(impact);
    if enemy.is_active() {
        let mass_factor = (REFERENCE_WEIGHT_KG / f32::from(enemy.stats.weight_kg.max(40)))
            .clamp(0.65, 1.45);
        enemy.vel += impact.dir_world * (impact.impulse * mass_factor);
    } else {
        enemy.vel = Vec2::ZERO;
    }
}

fn register_push_kick_slide(
    enemy: &mut Enemy,
    impact: ImpactPhysics,
    pre_hit_state: &EnemyState,
    knockback_m: f32,
    hit_reaction: HitReactionKind,
) {
    if enemy.is_active()
        && knockback_m > 0.0
        && hit_reaction == HitReactionKind::Knockback
        && !matches!(enemy.state, EnemyState::Knockdown { .. })
    {
        let threshold = compute_knockdown_threshold(enemy, pre_hit_state);
        enemy.knockback_slide = Some(KnockbackSlide {
            impulse: impact.impulse,
            threshold,
            slide_ticks: 0,
            collided_on_impact: false,
        });
    }
}

/// Applies realistic action-reaction recoil to `player_pos` along `-impact.dir_world` using
/// swept-circle collision against `obstacles` and arena bounds clamping.
/// Returns the actual recoil distance moved (meters).
pub fn apply_player_recoil(
    player_pos: &mut Vec2,
    impact: ImpactPhysics,
    recoil_scale: f32,
    obstacles: &[Vec2],
) -> f32 {
    let recoil_dist = (impact.impulse * PLAYER_RECOIL_FACTOR * recoil_scale).max(0.0);
    if recoil_dist <= 1e-5 {
        return 0.0;
    }
    let start = *player_pos;
    let desired = start - impact.dir_world * recoil_dist;
    *player_pos = move_with_collision(start, desired, obstacles, MIN_COMBAT_DISTANCE_M);
    start.distance(*player_pos)
}

/// Resolves a completed player strike against `enemy` using the prototype matrix.
pub fn resolve_player_strike(
    player: &Player,
    enemy: &mut Enemy,
    zone: StrikeZone,
    after_feint: bool,
) -> StrikeResolution {
    let close_uppercut = player.pos.distance(enemy.pos) <= StrikeTechnique::Elbow.range_m();
    let mut spec = zone.spec();
    if close_uppercut {
        // Close-range Elbow-distance combination automatically appends a finishing Right Uppercut.
        spec.damage += 6;
    }
    let (hit_reaction, base_impulse, height_factor, intrinsic_torque) = match zone {
        // 3-hit Krav Maga combination (or 4-hit + Uppercut at Elbow range)
        StrikeZone::High => (HitReactionKind::SnapBack, if close_uppercut { 0.22 } else { 0.18 }, 1.0, -0.45),
        StrikeZone::Mid => (HitReactionKind::DoubleOver, if close_uppercut { 0.20 } else { 0.16 }, 0.0, -0.38),
        StrikeZone::Low => (HitReactionKind::GroinClutch, if close_uppercut { 0.18 } else { 0.14 }, -1.0, -0.25),
    };
    resolve_strike_with_spec(
        player,
        enemy,
        MELEE_RANGE_M,
        spec,
        hit_reaction,
        0.0,
        base_impulse,
        height_factor,
        intrinsic_torque,
        after_feint,
    )
}

/// Resolves a completed signature Krav Maga strike against `enemy`, applying knockback when hit.
pub fn resolve_player_krav_strike(
    player: &Player,
    enemy: &mut Enemy,
    technique: StrikeTechnique,
    after_feint: bool,
) -> StrikeResolution {
    let tech = technique.spec();
    let spec = StrikeSpec {
        windup_ticks: tech.windup_ticks,
        recovery_ticks: tech.recovery_ticks,
        damage: tech.damage,
        stagger_ticks: tech.stagger_ticks,
        guard_stagger_penetration: tech.guard_stagger_penetration,
    };
    let (base_impulse, height_factor, intrinsic_torque) = match technique {
        StrikeTechnique::PushKick => (0.34, 0.0, 0.0),
        StrikeTechnique::PalmHeel => (0.20, 1.0, 0.15),
        StrikeTechnique::Elbow => (0.24, 0.0, 0.75),
        StrikeTechnique::GroinKick => (0.14, -1.0, 0.0),
        StrikeTechnique::HammerFist => (0.10, -0.65, 0.15),
    };
    resolve_strike_with_spec(
        player,
        enemy,
        tech.range_m,
        spec,
        tech.hit_reaction,
        tech.knockback_m,
        base_impulse,
        height_factor,
        intrinsic_torque,
        after_feint,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_strike_with_spec(
    player: &Player,
    enemy: &mut Enemy,
    range_m: f32,
    spec: StrikeSpec,
    hit_reaction: HitReactionKind,
    knockback_m: f32,
    base_impulse: f32,
    height_factor: f32,
    intrinsic_torque: f32,
    after_feint: bool,
) -> StrikeResolution {
    if !enemy.is_active() || player.pos.distance(enemy.pos) > range_m {
        return StrikeResolution::OutOfRange;
    }

    let pre_hit_state = enemy.state.clone();

    match enemy.state {
        EnemyState::Recover { .. }
        | EnemyState::Stagger { .. }
        | EnemyState::Knockdown { .. } => {
            let mult = if after_feint { 1.25 } else { 1.0 };
            let impact = compute_impact_physics(
                player,
                enemy,
                base_impulse,
                height_factor,
                intrinsic_torque,
                mult,
            );
            apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::Hit {
                damage: spec.damage,
                stagger_ticks: spec.stagger_ticks,
            }
        }
        EnemyState::Telegraph { .. } => {
            let impact = compute_impact_physics(
                player,
                enemy,
                base_impulse,
                height_factor,
                intrinsic_torque,
                1.25,
            );
            let counter_stagger = (spec.stagger_ticks * 3) / 2;
            apply_damage_and_stagger(enemy, spec.damage, counter_stagger, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::CounterHit {
                damage: spec.damage,
                stagger_ticks: counter_stagger,
            }
        }
        EnemyState::Stalk
        | EnemyState::Advance { .. }
        | EnemyState::Guard { .. }
        | EnemyState::Blocked => {
            if after_feint {
                let impact = compute_impact_physics(
                    player,
                    enemy,
                    base_impulse,
                    height_factor,
                    intrinsic_torque,
                    1.25,
                );
                apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
                apply_knockback(player.pos, enemy, knockback_m);
                apply_enemy_impact(enemy, impact);
                register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
                StrikeResolution::Hit {
                    damage: spec.damage,
                    stagger_ticks: spec.stagger_ticks,
                }
            } else {
                let penetrated =
                    ((spec.stagger_ticks as f32) * spec.guard_stagger_penetration).round() as u64;
                if penetrated > 0 {
                    let guarded_impact = compute_impact_physics(
                        player,
                        enemy,
                        base_impulse * 0.40,
                        height_factor,
                        intrinsic_torque * 0.50,
                        1.0,
                    );
                    enemy.state = EnemyState::Stagger {
                        remaining_ticks: penetrated,
                        reaction: HitReactionKind::GuardFlinch,
                    };
                    apply_enemy_impact(enemy, guarded_impact);
                }
                StrikeResolution::Guarded {
                    penetrated_stagger: penetrated,
                }
            }
        }
        EnemyState::Strike { .. } | EnemyState::Grapple { .. } => {
            let mult = if after_feint { 1.25 } else { 1.0 };
            let impact = compute_impact_physics(
                player,
                enemy,
                base_impulse,
                height_factor,
                intrinsic_torque,
                mult,
            );
            apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::Hit {
                damage: spec.damage,
                stagger_ticks: spec.stagger_ticks,
            }
        }
        EnemyState::Neutralized => StrikeResolution::OutOfRange,
    }
}

/// Pushes an active enemy away from `player_pos` along the player->enemy vector,
/// clamped to `[-ARENA_HALF_EXTENT_M, ARENA_HALF_EXTENT_M]`.
pub fn apply_knockback(player_pos: Vec2, enemy: &mut Enemy, knockback_m: f32) {
    apply_knockback_with_obstacles(player_pos, enemy, knockback_m, &[]);
}

/// Pushes an active enemy away from `player_pos` along the player->enemy vector while
/// respecting obstacle collisions (other enemies, including neutralized ones) and arena bounds.
pub fn apply_knockback_with_obstacles(
    player_pos: Vec2,
    enemy: &mut Enemy,
    knockback_m: f32,
    obstacles: &[Vec2],
) {
    if !enemy.is_active() || knockback_m <= 0.0 {
        return;
    }
    let dx = enemy.pos.x - player_pos.x;
    let dy = enemy.pos.y - player_pos.y;
    let dist = (dx * dx + dy * dy).sqrt();
    let (nx, ny) = if dist > f32::EPSILON {
        (dx / dist, dy / dist)
    } else {
        (1.0, 0.0)
    };
    let desired = Vec2::new(enemy.pos.x + nx * knockback_m, enemy.pos.y + ny * knockback_m);
    enemy.pos = move_with_collision(enemy.pos, desired, obstacles, MIN_COMBAT_DISTANCE_M);
}

fn apply_damage_and_stagger(
    enemy: &mut Enemy,
    damage: i32,
    stagger_ticks: u64,
    reaction: HitReactionKind,
) {
    enemy.hp -= damage;
    if enemy.hp <= 0 {
        enemy.hp = 0;
        enemy.knockback_slide = None;
        enemy.state = EnemyState::Neutralized;
    } else if let EnemyState::Knockdown { remaining_ticks } = enemy.state {
        enemy.state = EnemyState::Knockdown {
            remaining_ticks: remaining_ticks.max(stagger_ticks.min(KNOCKDOWN_DURATION_TICKS)),
        };
    } else {
        let existing = enemy.stagger_remaining();
        enemy.state = EnemyState::Stagger {
            remaining_ticks: existing.max(stagger_ticks),
            reaction,
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrappleResolution {
    Clinched { damage: i32, stagger_ticks: u64 },
    Resisted,
    OutOfRange,
}

/// Resolves a close-quarters grapple (`<= 0.5m`), bypassing enemy guard stances.
pub fn resolve_player_grapple(player: &Player, enemy: &mut Enemy) -> GrappleResolution {
    if !enemy.is_active() || player.pos.distance(enemy.pos) > GRAPPLE_RANGE_M {
        return GrappleResolution::OutOfRange;
    }

    let impact = compute_impact_physics(player, enemy, 0.12, 0.0, 0.35, 1.0);
    apply_damage_and_stagger(
        enemy,
        GRAPPLE_DAMAGE,
        GRAPPLE_STAGGER_TICKS,
        HitReactionKind::DoubleOver,
    );
    apply_enemy_impact(enemy, impact);
    GrappleResolution::Clinched {
        damage: GRAPPLE_DAMAGE,
        stagger_ticks: GRAPPLE_STAGGER_TICKS,
    }
}

/// Clamps a 2D world coordinate to the playable dojo bounds `[-ARENA_HALF_EXTENT_M, ARENA_HALF_EXTENT_M]`.
pub fn clamp_to_arena(pos: Vec2) -> Vec2 {
    Vec2::new(
        pos.x.clamp(-ARENA_HALF_EXTENT_M, ARENA_HALF_EXTENT_M),
        pos.y.clamp(-ARENA_HALF_EXTENT_M, ARENA_HALF_EXTENT_M),
    )
}

/// Moves a circle from `start` toward `desired_end` using small sub-steps so it cannot tunnel
/// through any obstacle in `obstacles`, sliding along obstacle surfaces on glancing contact and
/// stopping cleanly on head-on contact. Always clamps to arena bounds.
pub fn move_with_collision(
    start: Vec2,
    desired_end: Vec2,
    obstacles: &[Vec2],
    min_sep: f32,
) -> Vec2 {
    let total_dx = desired_end.x - start.x;
    let total_dy = desired_end.y - start.y;
    let total_dist = (total_dx * total_dx + total_dy * total_dy).sqrt();
    if total_dist <= f32::EPSILON {
        return clamp_to_arena(start);
    }

    let dir_x = total_dx / total_dist;
    let dir_y = total_dy / total_dist;

    // Sub-step size much smaller than min_sep prevents tunneling through obstacles.
    const MAX_SUBSTEP_M: f32 = 0.04;
    let steps = ((total_dist / MAX_SUBSTEP_M).ceil() as usize).max(1);
    let step_len = total_dist / (steps as f32);

    let mut cur = start;
    for _ in 0..steps {
        let mut next = Vec2::new(cur.x + dir_x * step_len, cur.y + dir_y * step_len);

        // Resolve overlaps against all obstacles (2 passes handle corner wedges cleanly).
        for _ in 0..2 {
            for &obs in obstacles {
                let ox = next.x - obs.x;
                let oy = next.y - obs.y;
                let dist = (ox * ox + oy * oy).sqrt();
                if dist < min_sep {
                    let (nx, ny) = if dist > f32::EPSILON {
                        (ox / dist, oy / dist)
                    } else {
                        (-dir_x, -dir_y)
                    };
                    next = Vec2::new(obs.x + nx * min_sep, obs.y + ny * min_sep);
                }
            }
        }

        next = clamp_to_arena(next);

        // If blocked head-on (no forward progress along intended direction), stop moving.
        let moved_x = next.x - cur.x;
        let moved_y = next.y - cur.y;
        let forward_progress = moved_x * dir_x + moved_y * dir_y;
        if forward_progress <= 1e-4 {
            break;
        }
        cur = next;
    }

    cur
}

/// Enforces `MIN_COMBAT_DISTANCE_M` between the player and every enemy (including `Neutralized`
/// enemies so fallen bodies remain impassable) as well as between pairs of enemies, clamping all
/// resulting positions inside the arena bounds.
pub fn enforce_min_separation(player_pos: &mut Vec2, enemies: &mut [Enemy]) {
    *player_pos = clamp_to_arena(*player_pos);
    for e in enemies.iter_mut() {
        e.pos = clamp_to_arena(e.pos);
    }

    // Multiple relaxation passes resolve multi-body chains cleanly.
    for _ in 0..4 {
        // 1. Player vs every enemy (active and neutralized)
        for enemy in enemies.iter_mut() {
            let dx = enemy.pos.x - player_pos.x;
            let dy = enemy.pos.y - player_pos.y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < MIN_COMBAT_DISTANCE_M {
                let (nx, ny) = if dist > f32::EPSILON {
                    (dx / dist, dy / dist)
                } else {
                    (1.0, 0.0)
                };
                let push = MIN_COMBAT_DISTANCE_M - dist;
                if enemy.is_active() {
                    enemy.pos = clamp_to_arena(Vec2::new(
                        enemy.pos.x + nx * push,
                        enemy.pos.y + ny * push,
                    ));
                } else {
                    // Fallen enemy stays put; push the player out instead.
                    *player_pos = clamp_to_arena(Vec2::new(
                        player_pos.x - nx * push,
                        player_pos.y - ny * push,
                    ));
                }
            }
        }

        // 2. Enemy vs Enemy
        let n = enemies.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = enemies[j].pos.x - enemies[i].pos.x;
                let dy = enemies[j].pos.y - enemies[i].pos.y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < MIN_COMBAT_DISTANCE_M {
                    let (nx, ny) = if dist > f32::EPSILON {
                        (dx / dist, dy / dist)
                    } else {
                        (0.0, 1.0)
                    };
                    let push = MIN_COMBAT_DISTANCE_M - dist;
                    let i_active = enemies[i].is_active();
                    let j_active = enemies[j].is_active();
                    match (i_active, j_active) {
                        (true, false) => {
                            enemies[i].pos = clamp_to_arena(Vec2::new(
                                enemies[i].pos.x - nx * push,
                                enemies[i].pos.y - ny * push,
                            ));
                        }
                        (false, true) => {
                            enemies[j].pos = clamp_to_arena(Vec2::new(
                                enemies[j].pos.x + nx * push,
                                enemies[j].pos.y + ny * push,
                            ));
                        }
                        _ => {
                            let half = push * 0.5;
                            enemies[i].pos = clamp_to_arena(Vec2::new(
                                enemies[i].pos.x - nx * half,
                                enemies[i].pos.y - ny * half,
                            ));
                            enemies[j].pos = clamp_to_arena(Vec2::new(
                                enemies[j].pos.x + nx * half,
                                enemies[j].pos.y + ny * half,
                            ));
                        }
                    }
                }
            }
        }
    }
}

/// Checks whether `GUARD_COUNTER` can block an incoming strike from `attacker`.
pub fn can_guard_attack(player: &Player, attacker: &Enemy) -> bool {
    classify_fov(player.pos, player.look_angle_deg, attacker.pos) == FovVisibility::InFov
}

/// Returns `true` when every active enemy (`HP > 0`) simultaneously satisfies
/// one of the 3 escape-window conditions (`STAGGER >= 20`, `Blocked`, or `dist >= 4.0m`).
pub fn can_escape(player: &Player, enemies: &[Enemy]) -> bool {
    let active: Vec<&Enemy> = enemies.iter().filter(|e| e.is_active()).collect();
    if active.is_empty() {
        return true;
    }

    active.iter().all(|enemy| {
        let staggered_long = enemy.stagger_remaining() >= ESCAPE_TICKS;
        let knocked_down = matches!(enemy.state, EnemyState::Knockdown { .. });
        let blocked = matches!(enemy.state, EnemyState::Blocked);
        let far_enough = player.pos.distance(enemy.pos) >= ESCAPE_DISTANCE_M;
        staggered_long || knocked_down || blocked || far_enough
    })
}

/// Evaluates immediate win/loss conditions (excluding explicit `ESCAPE` execution).
pub fn evaluate_outcome(player: &Player, enemies: &[Enemy]) -> GameOutcome {
    if player.hp <= 0 {
        return GameOutcome::DefeatPlayerSubdued;
    }
    if let PlayerState::Stagger {
        blind_hits_taken, ..
    } = player.state
    {
        if blind_hits_taken >= 2 {
            return GameOutcome::DefeatPlayerSubdued;
        }
    }

    if enemies.iter().all(|e| !e.is_active()) {
        return GameOutcome::VictoryAllNeutralized;
    }

    GameOutcome::Ongoing
}
