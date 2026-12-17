//! Temporary deterministic combat resolution rules, strike specs, and win/loss evaluation.

use crate::fov::{classify_fov, FovVisibility};
use crate::state::{Enemy, EnemyState, HitReactionKind, Player, PlayerState, StrikeZone, Vec2};

/// Minimum physical separation (meters) so entities never overlap at `0.0m`.
pub const MIN_COMBAT_DISTANCE_M: f32 = 0.35;

/// Close-quarters engagement threshold (meters): enemies within `1.0m` must attack or defend.
pub const CLOSE_COMBAT_RANGE_M: f32 = 1.0;

/// Grapple / clinch threshold (meters): within `0.5m`, grappling is available alongside strike/guard.
pub const GRAPPLE_RANGE_M: f32 = 0.5;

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
    OutOfRange,
}

/// Resolves a completed player strike against `enemy` using the prototype matrix.
pub fn resolve_player_strike(
    player: &Player,
    enemy: &mut Enemy,
    zone: StrikeZone,
    after_feint: bool,
) -> StrikeResolution {
    if !enemy.is_active() || player.pos.distance(enemy.pos) > MELEE_RANGE_M {
        return StrikeResolution::OutOfRange;
    }

    let spec = zone.spec();
    let hit_reaction = match zone {
        StrikeZone::High => HitReactionKind::SnapBack,
        StrikeZone::Mid => HitReactionKind::DoubleOver,
        StrikeZone::Low => HitReactionKind::GroinClutch,
    };

    match enemy.state {
        EnemyState::Recover { .. } | EnemyState::Stagger { .. } => {
            apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
            StrikeResolution::Hit {
                damage: spec.damage,
                stagger_ticks: spec.stagger_ticks,
            }
        }
        EnemyState::Telegraph { .. } => {
            let counter_stagger = (spec.stagger_ticks * 3) / 2;
            apply_damage_and_stagger(enemy, spec.damage, counter_stagger, hit_reaction);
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
                apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
                StrikeResolution::Hit {
                    damage: spec.damage,
                    stagger_ticks: spec.stagger_ticks,
                }
            } else {
                let penetrated =
                    ((spec.stagger_ticks as f32) * spec.guard_stagger_penetration).round() as u64;
                if penetrated > 0 {
                    enemy.state = EnemyState::Stagger {
                        remaining_ticks: penetrated,
                        reaction: HitReactionKind::GuardFlinch,
                    };
                }
                StrikeResolution::Guarded {
                    penetrated_stagger: penetrated,
                }
            }
        }
        EnemyState::Strike { .. } | EnemyState::Grapple { .. } => {
            apply_damage_and_stagger(enemy, spec.damage, spec.stagger_ticks, hit_reaction);
            StrikeResolution::Hit {
                damage: spec.damage,
                stagger_ticks: spec.stagger_ticks,
            }
        }
        EnemyState::Neutralized => StrikeResolution::OutOfRange,
    }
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
        enemy.state = EnemyState::Neutralized;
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
    OutOfRange,
}

/// Resolves a close-quarters grapple (`<= 0.5m`), bypassing enemy guard stances.
pub fn resolve_player_grapple(player: &Player, enemy: &mut Enemy) -> GrappleResolution {
    if !enemy.is_active() || player.pos.distance(enemy.pos) > GRAPPLE_RANGE_M {
        return GrappleResolution::OutOfRange;
    }

    apply_damage_and_stagger(
        enemy,
        GRAPPLE_DAMAGE,
        GRAPPLE_STAGGER_TICKS,
        HitReactionKind::DoubleOver,
    );
    GrappleResolution::Clinched {
        damage: GRAPPLE_DAMAGE,
        stagger_ticks: GRAPPLE_STAGGER_TICKS,
    }
}

/// Enforces `MIN_COMBAT_DISTANCE_M` between the player and every active enemy so `0.0m` overlap never occurs.
pub fn enforce_min_separation(player_pos: Vec2, enemies: &mut [Enemy]) {
    for enemy in enemies {
        if !enemy.is_active() {
            continue;
        }
        let dx = enemy.pos.x - player_pos.x;
        let dy = enemy.pos.y - player_pos.y;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < MIN_COMBAT_DISTANCE_M {
            if dist <= f32::EPSILON {
                enemy.pos = Vec2::new(player_pos.x + MIN_COMBAT_DISTANCE_M, player_pos.y);
            } else {
                let scale = MIN_COMBAT_DISTANCE_M / dist;
                enemy.pos = Vec2::new(player_pos.x + dx * scale, player_pos.y + dy * scale);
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
        let blocked = matches!(enemy.state, EnemyState::Blocked);
        let far_enough = player.pos.distance(enemy.pos) >= ESCAPE_DISTANCE_M;
        staggered_long || blocked || far_enough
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
