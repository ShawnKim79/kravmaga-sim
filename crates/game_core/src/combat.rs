//! Temporary deterministic combat resolution rules, strike specs, and win/loss evaluation.

use crate::fov::{classify_fov, FovVisibility};
use crate::state::{
    CombatStyle, Enemy, EnemyProfile, EnemyState, EnemyWeapon, EntityId, HitReactionKind,
    ImpactPhysics, KnockbackSlide, Player, PlayerState, SkillTier, StrikeTechnique, StrikeZone,
    Tick, Vec2,
};
use crate::terrain::{ExitZone, TerrainMap, ENTITY_COLLISION_RADIUS_M};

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

/// Disarm frame data and stamina/stagger specs.
pub const DISARM_WINDUP_TICKS: u64 = 4;
pub const DISARM_RECOVERY_TICKS: u64 = 5;
pub const DISARM_RESISTED_RECOVERY_TICKS: u64 = 6;
pub const DISARM_SUCCESS_STAGGER_TICKS: u64 = 18;
pub const DISARM_STAMINA_COST: u8 = 12;

/// Ranged firearm engagement & maximum shot range in meters.
pub const FIREARM_THREAT_RANGE_M: f32 = 5.0;
pub const FIREARM_STRIKE_RANGE_M: f32 = 5.5;

/// Simultaneous incapacitation duration required to unlock `ESCAPE` (2.0s at 10 ticks/s).
pub const ESCAPE_TICKS: u64 = 20;

/// Minimum separation distance (meters) counting as escaped/disengaged for an enemy.
pub const ESCAPE_DISTANCE_M: f32 = 4.0;

/// Minimum stagger duration (ticks) an active enemy must have before the player can slip past
/// their body along an exit path (`Knockdown` / `Neutralized` enemies also do not block exits).
pub const EXIT_BYPASS_STAGGER_TICKS: u64 = 10;

/// Corridor clearance radius (meters) within which an active, non-staggered enemy blocks
/// movement toward or entry into an [`ExitZone`].
pub const EXIT_PATH_BLOCK_RADIUS_M: f32 = 0.85;

/// Distance (meters) from a discovered [`ExitZone`] within which `PlayerCommand::Escape` unlocks
/// on exit-based terrains (`RoomWithDoor`, `AlleyDeadEnd`).
pub const EXIT_ENTRY_TOLERANCE_M: f32 = 0.35;

/// Initial combat ticks with zero protracted-fight attrition (`0..=30` preserves baseline short-fight tests).
pub const ATTRITION_GRACE_TICKS: u64 = 30;

/// Ticks per escalation step of protracted-fight attrition after [`ATTRITION_GRACE_TICKS`].
pub const ATTRITION_STEP_TICKS: u64 = 20;

/// Maximum protracted-fight attrition level (`0..=4`).
pub const MAX_ATTRITION_LEVEL: u8 = 4;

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

/// Per-weapon reach, lethality, guard penetration, and disarm rules for [`EnemyWeapon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaponSpec {
    /// Maximum distance (meters) at which the enemy's strike/shot connects.
    pub attack_range_m: f32,
    /// Distance (meters) at which the enemy starts `TELEGRAPH` and triggers threat pauses.
    pub threat_engage_range_m: f32,
    /// Preferred standoff distance (meters) when the enemy advances toward the player.
    pub preferred_approach_dist_m: f32,
    /// Base HP damage dealt on an unguarded hit.
    pub strike_damage: i32,
    /// Player stagger duration (ticks) on an unguarded hit.
    pub player_hit_stagger_ticks: u64,
    /// Damage bleeding through a successful bare-handed frontal `GuardCounter`
    /// (`0` for `Unarmed` and unguardable `Firearm`).
    pub guard_chip_damage: i32,
    /// Whether bare-handed frontal `GuardCounter` can mitigate the attack (`false` for `Firearm`).
    pub guardable: bool,
    /// Maximum distance (meters) from which the player can attempt `Disarm` (`0.0` for `Unarmed`).
    pub disarm_range_m: f32,
    /// Difficulty adjustment (percentage points) for `Disarm` success probability.
    pub disarm_difficulty_penalty: f32,
    /// Chip damage suffered by the player if a `Disarm` attempt is resisted.
    pub disarm_resist_chip_damage: i32,
}

impl EnemyWeapon {
    pub const fn spec(self) -> WeaponSpec {
        match self {
            EnemyWeapon::Unarmed => WeaponSpec {
                attack_range_m: 1.6,
                threat_engage_range_m: MELEE_RANGE_M,
                preferred_approach_dist_m: ENEMY_MIN_APPROACH_DISTANCE_M,
                strike_damage: 18,
                player_hit_stagger_ticks: 5,
                guard_chip_damage: 0,
                guardable: true,
                disarm_range_m: 0.0,
                disarm_difficulty_penalty: 0.0,
                disarm_resist_chip_damage: 0,
            },
            EnemyWeapon::Blunt => WeaponSpec {
                attack_range_m: 2.1,
                threat_engage_range_m: 1.95,
                preferred_approach_dist_m: 1.65,
                strike_damage: 28,
                player_hit_stagger_ticks: 8,
                guard_chip_damage: 8,
                guardable: true,
                disarm_range_m: 1.35,
                disarm_difficulty_penalty: -4.0,
                disarm_resist_chip_damage: 5,
            },
            EnemyWeapon::Bladed => WeaponSpec {
                attack_range_m: 1.75,
                threat_engage_range_m: 1.65,
                preferred_approach_dist_m: 1.35,
                strike_damage: 34,
                player_hit_stagger_ticks: 6,
                guard_chip_damage: 14,
                guardable: true,
                disarm_range_m: 1.35,
                disarm_difficulty_penalty: -14.0,
                disarm_resist_chip_damage: 8,
            },
            EnemyWeapon::Firearm => WeaponSpec {
                attack_range_m: FIREARM_STRIKE_RANGE_M,
                threat_engage_range_m: FIREARM_THREAT_RANGE_M,
                preferred_approach_dist_m: 3.20,
                strike_damage: 45,
                player_hit_stagger_ticks: 8,
                guard_chip_damage: 0,
                guardable: false,
                disarm_range_m: 1.45,
                disarm_difficulty_penalty: -10.0,
                disarm_resist_chip_damage: 6,
            },
        }
    }
}

/// Player strike category used for [`EnemyProfile`] tactical matchup calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeMatchupKind {
    High,
    Mid,
    Low,
    PalmHeel,
    PushKick,
    GroinKick,
    Elbow,
    HammerFist,
}

impl From<StrikeZone> for StrikeMatchupKind {
    fn from(zone: StrikeZone) -> Self {
        match zone {
            StrikeZone::High => Self::High,
            StrikeZone::Mid => Self::Mid,
            StrikeZone::Low => Self::Low,
        }
    }
}

impl From<StrikeTechnique> for StrikeMatchupKind {
    fn from(tech: StrikeTechnique) -> Self {
        match tech {
            StrikeTechnique::PalmHeel => Self::PalmHeel,
            StrikeTechnique::PushKick => Self::PushKick,
            StrikeTechnique::GroinKick => Self::GroinKick,
            StrikeTechnique::Elbow => Self::Elbow,
            StrikeTechnique::HammerFist => Self::HammerFist,
        }
    }
}

/// Combat matchup multipliers derived from an enemy's [`EnemyProfile`] against a player strike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileMatchupModifiers {
    /// Additive hit/success chance adjustment in percentage points.
    pub hit_chance_delta: f32,
    /// Multiplicative damage scale applied when the player's strike lands.
    pub damage_mult: f32,
    /// Multiplicative stagger duration scale applied when the player's strike lands.
    pub stagger_mult: f32,
    /// Multiplicative adjustment to guard stagger penetration (`1.0` baseline).
    pub guard_penetration_mult: f32,
}

/// Computes tactical matchup modifiers for a player strike against `profile`.
///
/// Baseline (`Thug` / `Novice` / `Unarmed`) returns neutral `(0.0, 1.0, 1.0, 1.0)`.
pub fn profile_strike_matchup(
    profile: EnemyProfile,
    kind: StrikeMatchupKind,
) -> ProfileMatchupModifiers {
    // Zone-specific matchup deltas relative to the profile's baseline defensive reaction speed
    // (`profile.defense_reaction_bonus_pct()`).
    let (style_zone_hit, style_dmg, style_stagger, style_pen) = match profile.style {
        CombatStyle::Thug => (0.0, 1.0, 1.0, 1.0),
        CombatStyle::Boxer => match kind {
            // Tight high guard & head movement neutralize face/head shots, but bladed stance exposes legs.
            StrikeMatchupKind::High | StrikeMatchupKind::PalmHeel => (-10.0, 0.88, 0.85, 0.70),
            StrikeMatchupKind::Mid | StrikeMatchupKind::Elbow | StrikeMatchupKind::HammerFist => {
                (0.0, 0.96, 0.95, 0.90)
            }
            StrikeMatchupKind::Low | StrikeMatchupKind::GroinKick | StrikeMatchupKind::PushKick => {
                (12.0, 1.06, 1.12, 1.15)
            }
        },
        CombatStyle::Kickboxer => match kind {
            // Conditioned shin checks & teep defense blunt low/mid kicks.
            StrikeMatchupKind::Low | StrikeMatchupKind::GroinKick | StrikeMatchupKind::PushKick => {
                (-9.0, 0.85, 0.85, 0.65)
            }
            StrikeMatchupKind::Mid => (-3.0, 0.92, 0.92, 0.90),
            StrikeMatchupKind::High
            | StrikeMatchupKind::PalmHeel
            | StrikeMatchupKind::Elbow
            | StrikeMatchupKind::HammerFist => (0.0, 0.98, 0.98, 1.0),
        },
        CombatStyle::Grappler => match kind {
            // Strong inside the pocket, more exposed to stand-up strikes/teeps on entry.
            StrikeMatchupKind::Elbow | StrikeMatchupKind::HammerFist => (-4.0, 0.94, 0.92, 0.90),
            StrikeMatchupKind::High | StrikeMatchupKind::PalmHeel | StrikeMatchupKind::PushKick => {
                (8.0, 1.08, 1.06, 1.05)
            }
            StrikeMatchupKind::Mid | StrikeMatchupKind::Low | StrikeMatchupKind::GroinKick => {
                (2.0, 1.0, 1.0, 1.0)
            }
        },
        CombatStyle::Mixed => (-1.0, 0.94, 0.92, 0.85),
    };

    let (skill_dmg, skill_stagger, skill_pen) = match profile.skill {
        SkillTier::Untrained => (1.10, 1.15, 1.15),
        SkillTier::Novice => (1.0, 1.0, 1.0),
        SkillTier::Trained => (0.92, 0.90, 0.85),
        SkillTier::Veteran => (0.85, 0.82, 0.70),
    };

    let reaction_hit_penalty = -(profile.defense_reaction_bonus_pct() as f32);

    let (weapon_hit, weapon_dmg, weapon_stagger) = match profile.weapon {
        EnemyWeapon::Unarmed => (0.0, 1.0, 1.0),
        EnemyWeapon::Blunt => (-5.0, 1.0, 1.0),
        EnemyWeapon::Bladed => (-6.0, 1.0, 1.0),
        // Two-handed aiming grip leaves close-range striking defense exposed once inside melee range.
        EnemyWeapon::Firearm => (6.0, 1.05, 1.10),
    };

    ProfileMatchupModifiers {
        hit_chance_delta: style_zone_hit + reaction_hit_penalty + weapon_hit,
        damage_mult: style_dmg * skill_dmg * weapon_dmg,
        stagger_mult: style_stagger * skill_stagger * weapon_stagger,
        guard_penetration_mult: style_pen * skill_pen,
    }
}

/// Computes grapple matchup modifiers (`hit_delta`, `damage_mult`, `stagger_mult`) against `profile`.
pub fn profile_grapple_matchup(profile: EnemyProfile) -> (f32, f32, f32) {
    let (style_hit, style_dmg, style_stagger) = match profile.style {
        CombatStyle::Thug => (0.0, 1.0, 1.0),
        CombatStyle::Boxer => (6.0, 1.05, 1.10),
        CombatStyle::Kickboxer => (3.0, 1.0, 1.0),
        CombatStyle::Grappler => (-18.0, 0.80, 0.75),
        CombatStyle::Mixed => (-8.0, 0.92, 0.90),
    };
    let (skill_hit, skill_dmg, skill_stagger) = match profile.skill {
        SkillTier::Untrained => (8.0, 1.10, 1.15),
        SkillTier::Novice => (0.0, 1.0, 1.0),
        SkillTier::Trained => (-6.0, 0.92, 0.90),
        SkillTier::Veteran => (-12.0, 0.85, 0.82),
    };
    let weapon_hit = match profile.weapon {
        EnemyWeapon::Unarmed => 0.0,
        EnemyWeapon::Blunt => -4.0,
        EnemyWeapon::Bladed => -10.0,
        EnemyWeapon::Firearm => 6.0,
    };
    (
        style_hit + skill_hit + weapon_hit,
        style_dmg * skill_dmg,
        style_stagger * skill_stagger,
    )
}

/// Computes outgoing strike/shot damage for `enemy`, incorporating weapon lethality, skill, and style.
///
/// Baseline (`Thug` / `Novice` / `Unarmed`) returns `18`.
pub fn enemy_strike_damage(enemy: &Enemy) -> i32 {
    let base = enemy.profile.weapon.spec().strike_damage;
    if enemy.profile.weapon == EnemyWeapon::Firearm {
        let skill_delta = match enemy.profile.skill {
            SkillTier::Untrained => -5,
            SkillTier::Novice => 0,
            SkillTier::Trained => 5,
            SkillTier::Veteran => 10,
        };
        return (base + skill_delta).max(15);
    }
    let skill_delta = match enemy.profile.skill {
        SkillTier::Untrained => -3,
        SkillTier::Novice => 0,
        SkillTier::Trained => 3,
        SkillTier::Veteran => 6,
    };
    let style_delta = match enemy.profile.style {
        CombatStyle::Thug => 0,
        CombatStyle::Boxer => 4,
        CombatStyle::Kickboxer => 4,
        CombatStyle::Grappler => -2,
        CombatStyle::Mixed => 3,
    };
    (base + skill_delta + style_delta).max(6)
}

/// Computes outgoing close-quarters grapple damage for `enemy`.
///
/// Baseline (`Thug` / `Novice` / `Unarmed`) returns `12`.
pub fn enemy_grapple_damage(enemy: &Enemy) -> i32 {
    let skill_delta = match enemy.profile.skill {
        SkillTier::Untrained => -2,
        SkillTier::Novice => 0,
        SkillTier::Trained => 2,
        SkillTier::Veteran => 4,
    };
    let style_delta = match enemy.profile.style {
        CombatStyle::Grappler => 6,
        CombatStyle::Mixed => 3,
        _ => 0,
    };
    (12 + skill_delta + style_delta).max(6)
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

/// Computes strike success probability (`15..=98%`) for a specific [`StrikeMatchupKind`],
/// incorporating HP ratio, stats, stamina, enemy state, multi-opponent pressure, and [`EnemyProfile`].
pub fn strike_matchup_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    kind: StrikeMatchupKind,
) -> u8 {
    let is_groin_kick = matches!(kind, StrikeMatchupKind::Low | StrikeMatchupKind::GroinKick);
    let is_push_kick = matches!(kind, StrikeMatchupKind::PushKick);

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

    let matchup = profile_strike_matchup(enemy.profile, kind);
    let feint_bonus = if player.feint_primed { 18.0 } else { 0.0 };
    let stamina_penalty = if player.stats.stamina < 30 { -12.0 } else { 0.0 };
    let crowd_penalty = -6.0 * (nearby_active_enemies.saturating_sub(1) as f32);

    let raw = 78.0
        + hp_delta
        + stat_bonus
        + state_bonus
        + matchup.hit_chance_delta
        + feint_bonus
        + stamina_penalty
        + crowd_penalty;
    raw.round().clamp(15.0, 98.0) as u8
}

/// Computes zone-specific strike success probability (`15..=98%`).
pub fn strike_zone_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    zone: StrikeZone,
) -> u8 {
    strike_matchup_success_chance_pct(player, enemy, nearby_active_enemies, zone.into())
}

/// Computes technique-specific Krav Maga strike success probability (`15..=98%`).
pub fn krav_strike_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    technique: StrikeTechnique,
) -> u8 {
    strike_matchup_success_chance_pct(player, enemy, nearby_active_enemies, technique.into())
}

/// Computes strike success probability (`15..=98%`) from HP ratio, strength, physicality, stamina,
/// enemy state, enemy profile, and multi-opponent pressure.
pub fn strike_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    is_groin_kick: bool,
    is_push_kick: bool,
) -> u8 {
    let kind = if is_groin_kick {
        StrikeMatchupKind::GroinKick
    } else if is_push_kick {
        StrikeMatchupKind::PushKick
    } else {
        StrikeMatchupKind::Mid
    };
    strike_matchup_success_chance_pct(player, enemy, nearby_active_enemies, kind)
}

/// Computes grapple/clinch success probability (`15..=98%`); heavily weighted by strength, HP,
/// and enemy [`CombatStyle`] / [`SkillTier`] / [`EnemyWeapon`].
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
    let (profile_delta, _, _) = profile_grapple_matchup(enemy.profile);
    let stamina_penalty = if player.stats.stamina < 30 { -15.0 } else { 0.0 };
    let crowd_penalty = -8.0 * (nearby_active_enemies.saturating_sub(1) as f32);

    let raw = 68.0
        + hp_delta
        + d_str * 0.80
        + d_phy * 0.30
        + state_bonus
        + profile_delta
        + stamina_penalty
        + crowd_penalty;
    raw.round().clamp(15.0, 98.0) as u8
}

/// Computes defensive counter/slip success probability (`20..=98%`), penalized by enemy counter threat
/// and weapon lethality.
pub fn defense_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
) -> u8 {
    let d_phy = f32::from(player.stats.physical) - f32::from(enemy.stats.physical);
    let stamina_penalty = if player.stats.stamina < 25 { -10.0 } else { 0.0 };
    let crowd_penalty = -5.0 * (nearby_active_enemies.saturating_sub(1) as f32);
    let counter_penalty = -(enemy.profile.counter_threat_bonus_pct() as f32);
    let weapon_penalty = match enemy.profile.weapon {
        EnemyWeapon::Unarmed => 0.0,
        EnemyWeapon::Blunt => -8.0,
        EnemyWeapon::Bladed => -12.0,
        EnemyWeapon::Firearm => -18.0,
    };
    let raw =
        84.0 + d_phy * 0.60 + stamina_penalty + crowd_penalty + counter_penalty + weapon_penalty;
    raw.round().clamp(20.0, 98.0) as u8
}

/// Computes frontal `GuardCounter` success probability (`0` when the attack cannot be guarded
/// bare-handed — e.g., [`EnemyWeapon::Firearm`], blind-spot `OutOfFov`, or `EnemyState::Grapple` —
/// and [`defense_success_chance_pct`] otherwise).
pub fn guard_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
) -> u8 {
    if !can_guard_attack(player, enemy) || matches!(enemy.state, EnemyState::Grapple { .. }) {
        return 0;
    }
    defense_success_chance_pct(player, enemy, nearby_active_enemies)
}

/// Computes close-quarters weapon disarm probability (`15..=95%`) against an armed enemy.
pub fn disarm_success_chance_pct(
    player: &Player,
    enemy: &Enemy,
    nearby_active_enemies: usize,
    after_feint: bool,
) -> u8 {
    if !enemy.profile.weapon.is_armed() {
        return 0;
    }
    let d_str = f32::from(player.stats.strength) - f32::from(enemy.stats.strength);
    let d_phy = f32::from(player.stats.physical) - f32::from(enemy.stats.physical);

    let state_bonus = match enemy.state {
        EnemyState::Knockdown { .. } => 30.0,
        EnemyState::Stagger { .. } => 26.0,
        // Intercepting weapon extension / gun aim creates a prime Krav Maga redirect window.
        EnemyState::Telegraph { .. } => 16.0,
        EnemyState::Recover { .. } => 14.0,
        EnemyState::Guard { .. } => -8.0,
        _ => 0.0,
    };
    let weapon_penalty = enemy.profile.weapon.spec().disarm_difficulty_penalty;
    let style_delta = match enemy.profile.style {
        CombatStyle::Thug => 4.0,
        CombatStyle::Boxer => 0.0,
        CombatStyle::Kickboxer => -2.0,
        CombatStyle::Grappler => -8.0,
        CombatStyle::Mixed => -4.0,
    };
    let skill_delta = match enemy.profile.skill {
        SkillTier::Untrained => 10.0,
        SkillTier::Novice => 0.0,
        SkillTier::Trained => -8.0,
        SkillTier::Veteran => -15.0,
    };
    let feint_bonus = if after_feint || player.feint_primed {
        14.0
    } else {
        0.0
    };
    let stamina_penalty = if player.stats.stamina < 30 { -12.0 } else { 0.0 };
    let crowd_penalty = -7.0 * (nearby_active_enemies.saturating_sub(1) as f32);

    let raw = 64.0
        + d_phy * 0.65
        + d_str * 0.35
        + state_bonus
        + weapon_penalty
        + style_delta
        + skill_delta
        + feint_bonus
        + stamina_penalty
        + crowd_penalty;
    raw.round().clamp(15.0, 95.0) as u8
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
    apply_player_recoil_in_terrain(
        player_pos,
        impact,
        recoil_scale,
        obstacles,
        &TerrainMap::default(),
    )
}

/// Terrain-aware variant of [`apply_player_recoil`] that also collides with static `blocks_movement`
/// obstacles and clamps to `terrain` bounds.
pub fn apply_player_recoil_in_terrain(
    player_pos: &mut Vec2,
    impact: ImpactPhysics,
    recoil_scale: f32,
    obstacles: &[Vec2],
    terrain: &TerrainMap,
) -> f32 {
    let recoil_dist = (impact.impulse * PLAYER_RECOIL_FACTOR * recoil_scale).max(0.0);
    if recoil_dist <= 1e-5 {
        return 0.0;
    }
    let start = *player_pos;
    let desired = start - impact.dir_world * recoil_dist;
    *player_pos = move_with_terrain_collision(
        start,
        desired,
        obstacles,
        MIN_COMBAT_DISTANCE_M,
        terrain,
    );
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
        zone.into(),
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
        technique.into(),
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
    matchup_kind: StrikeMatchupKind,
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
    let mods = profile_strike_matchup(enemy.profile, matchup_kind);
    let scaled_damage = ((spec.damage as f32) * mods.damage_mult).round().max(1.0) as i32;
    let scaled_stagger = ((spec.stagger_ticks as f32) * mods.stagger_mult)
        .round()
        .max(1.0) as u64;
    let scaled_penetration =
        (spec.guard_stagger_penetration * mods.guard_penetration_mult).clamp(0.0, 1.0);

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
            apply_damage_and_stagger(enemy, scaled_damage, scaled_stagger, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::Hit {
                damage: scaled_damage,
                stagger_ticks: scaled_stagger,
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
            let counter_stagger = (scaled_stagger * 3) / 2;
            apply_damage_and_stagger(enemy, scaled_damage, counter_stagger, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::CounterHit {
                damage: scaled_damage,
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
                apply_damage_and_stagger(enemy, scaled_damage, scaled_stagger, hit_reaction);
                apply_knockback(player.pos, enemy, knockback_m);
                apply_enemy_impact(enemy, impact);
                register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
                StrikeResolution::Hit {
                    damage: scaled_damage,
                    stagger_ticks: scaled_stagger,
                }
            } else {
                let penetrated = ((scaled_stagger as f32) * scaled_penetration).round() as u64;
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
            apply_damage_and_stagger(enemy, scaled_damage, scaled_stagger, hit_reaction);
            apply_knockback(player.pos, enemy, knockback_m);
            apply_enemy_impact(enemy, impact);
            register_push_kick_slide(enemy, impact, &pre_hit_state, knockback_m, hit_reaction);
            StrikeResolution::Hit {
                damage: scaled_damage,
                stagger_ticks: scaled_stagger,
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

/// Resolves a close-quarters grapple (`<= GRAPPLE_RANGE_M`), bypassing enemy guard stances
/// and scaling damage/stagger by [`EnemyProfile`].
pub fn resolve_player_grapple(player: &Player, enemy: &mut Enemy) -> GrappleResolution {
    if !enemy.is_active() || player.pos.distance(enemy.pos) > GRAPPLE_RANGE_M {
        return GrappleResolution::OutOfRange;
    }

    let (_, dmg_mult, stagger_mult) = profile_grapple_matchup(enemy.profile);
    let damage = ((GRAPPLE_DAMAGE as f32) * dmg_mult).round().max(1.0) as i32;
    let stagger_ticks = ((GRAPPLE_STAGGER_TICKS as f32) * stagger_mult)
        .round()
        .max(1.0) as u64;

    let impact = compute_impact_physics(player, enemy, 0.12, 0.0, 0.35, 1.0);
    apply_damage_and_stagger(enemy, damage, stagger_ticks, HitReactionKind::DoubleOver);
    apply_enemy_impact(enemy, impact);
    GrappleResolution::Clinched {
        damage,
        stagger_ticks,
    }
}

/// Resolution result for a close-quarters weapon disarm attempt (`PlayerCommand::Disarm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisarmResolution {
    Disarmed {
        weapon: EnemyWeapon,
        stagger_ticks: u64,
    },
    Resisted {
        chip_damage: i32,
    },
    OutOfRange,
    TargetUnarmed,
}

/// Returns `true` when `player` is close enough to attempt `Disarm` against an armed active `enemy`.
pub fn can_attempt_disarm(player: &Player, enemy: &Enemy) -> bool {
    enemy.is_active()
        && enemy.profile.weapon.is_armed()
        && player.pos.distance(enemy.pos) <= enemy.profile.weapon.spec().disarm_range_m
}

/// Resolves a completed `Disarm` attempt against `enemy`, stripping their weapon to
/// [`EnemyWeapon::Unarmed`] and inflicting opening stagger.
pub fn resolve_player_disarm(player: &Player, enemy: &mut Enemy) -> DisarmResolution {
    if !enemy.is_active() {
        return DisarmResolution::OutOfRange;
    }
    if !enemy.profile.weapon.is_armed() {
        return DisarmResolution::TargetUnarmed;
    }
    let weapon = enemy.profile.weapon;
    if player.pos.distance(enemy.pos) > weapon.spec().disarm_range_m {
        return DisarmResolution::OutOfRange;
    }

    enemy.set_weapon(EnemyWeapon::Unarmed);
    let skill_mult = match enemy.profile.skill {
        SkillTier::Untrained => 1.15,
        SkillTier::Novice => 1.0,
        SkillTier::Trained => 0.90,
        SkillTier::Veteran => 0.80,
    };
    let stagger_ticks = ((DISARM_SUCCESS_STAGGER_TICKS as f32) * skill_mult)
        .round()
        .max(10.0) as u64;

    let impact = compute_impact_physics(player, enemy, 0.14, 0.0, 0.45, 1.0);
    apply_damage_and_stagger(enemy, 0, stagger_ticks, HitReactionKind::DoubleOver);
    apply_enemy_impact(enemy, impact);

    DisarmResolution::Disarmed {
        weapon,
        stagger_ticks,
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
/// through any entity obstacle in `obstacles`, sliding along obstacle surfaces on glancing contact
/// and stopping cleanly on head-on contact. Always clamps to open-field arena bounds.
pub fn move_with_collision(
    start: Vec2,
    desired_end: Vec2,
    obstacles: &[Vec2],
    min_sep: f32,
) -> Vec2 {
    move_with_terrain_collision(start, desired_end, obstacles, min_sep, &TerrainMap::default())
}

/// Terrain-aware swept circle collision against both fighter bodies (`obstacles`, separated by
/// `min_sep`) and static `blocks_movement` terrain obstacles (`ENTITY_COLLISION_RADIUS_M`),
/// clamped to `terrain` bounds.
pub fn move_with_terrain_collision(
    start: Vec2,
    desired_end: Vec2,
    obstacles: &[Vec2],
    min_sep: f32,
    terrain: &TerrainMap,
) -> Vec2 {
    let total_dx = desired_end.x - start.x;
    let total_dy = desired_end.y - start.y;
    let total_dist = (total_dx * total_dx + total_dy * total_dy).sqrt();
    if total_dist <= f32::EPSILON {
        return terrain.push_out_of_obstacles(start, ENTITY_COLLISION_RADIUS_M);
    }

    let dir_x = total_dx / total_dist;
    let dir_y = total_dy / total_dist;

    // Sub-step size much smaller than min_sep / ENTITY_COLLISION_RADIUS_M prevents tunneling.
    const MAX_SUBSTEP_M: f32 = 0.04;
    let steps = ((total_dist / MAX_SUBSTEP_M).ceil() as usize).max(1);
    let step_len = total_dist / (steps as f32);

    let resolve_candidate = |mut candidate: Vec2| -> Vec2 {
        // Resolve overlaps against fighter bodies and static terrain obstacles (4 passes handle corners).
        for _ in 0..4 {
            for &obs in obstacles {
                let ox = candidate.x - obs.x;
                let oy = candidate.y - obs.y;
                let dist = (ox * ox + oy * oy).sqrt();
                if dist < min_sep {
                    let (nx, ny) = if dist > f32::EPSILON {
                        (ox / dist, oy / dist)
                    } else {
                        (-dir_x, -dir_y)
                    };
                    candidate = Vec2::new(obs.x + nx * min_sep, obs.y + ny * min_sep);
                }
            }
            candidate = terrain.push_out_of_obstacles(candidate, ENTITY_COLLISION_RADIUS_M);
        }
        candidate
    };

    let mut cur = terrain.push_out_of_obstacles(start, ENTITY_COLLISION_RADIUS_M);
    for _ in 0..steps {
        let is_valid_step = |p: Vec2, cur_pos: Vec2| -> bool {
            if !terrain.contains_bounds_with_eps(p, 1e-4)
                || terrain.penetrates_any_movement_obstacle(p, ENTITY_COLLISION_RADIUS_M, 1e-3)
            {
                return false;
            }
            !obstacles.iter().any(|&obs| {
                let d_next = p.distance(obs);
                let d_cur = cur_pos.distance(obs);
                d_next + 1e-3 < min_sep && d_next + 1e-4 < d_cur
            })
        };

        let raw_next = Vec2::new(cur.x + dir_x * step_len, cur.y + dir_y * step_len);
        let next = resolve_candidate(raw_next);
        let forward_progress = (next.x - cur.x) * dir_x + (next.y - cur.y) * dir_y;

        if is_valid_step(next, cur) && forward_progress > 1e-4 {
            cur = next;
            continue;
        }

        // If full diagonal step penetrated a wall/corner or wedged against a body, try pure
        // axis-aligned wall sliding before stopping at the last safe position `cur`.
        let slide_candidates = [
            Vec2::new(cur.x + dir_x * step_len, cur.y),
            Vec2::new(cur.x, cur.y + dir_y * step_len),
        ];
        let mut best_slide: Option<(Vec2, f32)> = None;
        for cand_raw in slide_candidates {
            if cand_raw.distance(cur) <= 1e-6 {
                continue;
            }
            let cand = resolve_candidate(cand_raw);
            let prog = (cand.x - cur.x) * dir_x + (cand.y - cur.y) * dir_y;
            if is_valid_step(cand, cur)
                && prog > 1e-4
                && best_slide.map(|(_, bp)| prog > bp).unwrap_or(true)
            {
                best_slide = Some((cand, prog));
            }
        }
        if let Some((slid, _)) = best_slide {
            cur = slid;
        } else {
            break;
        }
    }

    cur
}

/// Enforces `MIN_COMBAT_DISTANCE_M` between the player and every enemy (including `Neutralized`
/// enemies so fallen bodies remain impassable) as well as between pairs of enemies, clamping all
/// resulting positions inside open-field arena bounds.
pub fn enforce_min_separation(player_pos: &mut Vec2, enemies: &mut [Enemy]) {
    enforce_min_separation_in_terrain(player_pos, enemies, &TerrainMap::default());
}

/// Terrain-aware variant of [`enforce_min_separation`] that also resolves `blocks_movement`
/// obstacle overlaps (`ENTITY_COLLISION_RADIUS_M`) and clamps entities to `terrain` bounds.
pub fn enforce_min_separation_in_terrain(
    player_pos: &mut Vec2,
    enemies: &mut [Enemy],
    terrain: &TerrainMap,
) {
    *player_pos = terrain.push_out_of_obstacles(*player_pos, ENTITY_COLLISION_RADIUS_M);
    for e in enemies.iter_mut() {
        e.pos = terrain.push_out_of_obstacles(e.pos, ENTITY_COLLISION_RADIUS_M);
    }

    // Multiple relaxation passes resolve multi-body chains and wall corners cleanly.
    for _ in 0..6 {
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
                    let candidate = terrain.push_out_of_obstacles(
                        Vec2::new(enemy.pos.x + nx * push, enemy.pos.y + ny * push),
                        ENTITY_COLLISION_RADIUS_M,
                    );
                    enemy.pos = candidate;
                    // If the enemy was pinned against a wall/obstacle, push the player back to preserve clearance.
                    let remaining = MIN_COMBAT_DISTANCE_M - player_pos.distance(enemy.pos);
                    if remaining > 1e-4 {
                        *player_pos = terrain.push_out_of_obstacles(
                            Vec2::new(
                                player_pos.x - nx * remaining,
                                player_pos.y - ny * remaining,
                            ),
                            ENTITY_COLLISION_RADIUS_M,
                        );
                    }
                } else {
                    // Fallen enemy stays put; push the player out instead.
                    *player_pos = terrain.push_out_of_obstacles(
                        Vec2::new(player_pos.x - nx * push, player_pos.y - ny * push),
                        ENTITY_COLLISION_RADIUS_M,
                    );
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
                            enemies[i].pos = terrain.push_out_of_obstacles(
                                Vec2::new(enemies[i].pos.x - nx * push, enemies[i].pos.y - ny * push),
                                ENTITY_COLLISION_RADIUS_M,
                            );
                        }
                        (false, true) => {
                            enemies[j].pos = terrain.push_out_of_obstacles(
                                Vec2::new(enemies[j].pos.x + nx * push, enemies[j].pos.y + ny * push),
                                ENTITY_COLLISION_RADIUS_M,
                            );
                        }
                        _ => {
                            let half = push * 0.5;
                            enemies[i].pos = terrain.push_out_of_obstacles(
                                Vec2::new(enemies[i].pos.x - nx * half, enemies[i].pos.y - ny * half),
                                ENTITY_COLLISION_RADIUS_M,
                            );
                            enemies[j].pos = terrain.push_out_of_obstacles(
                                Vec2::new(enemies[j].pos.x + nx * half, enemies[j].pos.y + ny * half),
                                ENTITY_COLLISION_RADIUS_M,
                            );
                        }
                    }
                }
            }
        }

        // 3. Ensure terrain obstacle clearance & bounds remain satisfied.
        *player_pos = terrain.push_out_of_obstacles(*player_pos, ENTITY_COLLISION_RADIUS_M);
        for e in enemies.iter_mut() {
            e.pos = terrain.push_out_of_obstacles(e.pos, ENTITY_COLLISION_RADIUS_M);
        }
    }
}

/// Checks whether bare-handed `GUARD_COUNTER` can block an incoming strike from `attacker`.
///
/// Requires the attacker to be inside the player's frontal FOV (`±55°`) and using a guardable
/// attack (bullets from [`EnemyWeapon::Firearm`] cannot be blocked with bare hands).
pub fn can_guard_attack(player: &Player, attacker: &Enemy) -> bool {
    attacker.profile.weapon.spec().guardable
        && classify_fov(player.pos, player.look_angle_deg, attacker.pos) == FovVisibility::InFov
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
        let escape_dist = ESCAPE_DISTANCE_M.max(enemy.profile.weapon.spec().attack_range_m + 0.5);
        let far_enough = player.pos.distance(enemy.pos) >= escape_dist;
        staggered_long || knocked_down || blocked || far_enough
    })
}

/// Computes deterministic protracted-fight attrition pressure (`0..=MAX_ATTRITION_LEVEL`).
///
/// Returns `0` for `tick <= ATTRITION_GRACE_TICKS` (preserving short-fight balance), then escalates
/// every `ATTRITION_STEP_TICKS` (accelerating 1.5× when outnumbered by 2+ active opponents).
pub fn compute_attrition_level(tick: Tick, active_enemy_count: usize) -> u8 {
    if tick <= ATTRITION_GRACE_TICKS || active_enemy_count == 0 {
        return 0;
    }
    let elapsed = tick - ATTRITION_GRACE_TICKS;
    let effective = if active_enemy_count >= 2 {
        elapsed + elapsed / 2
    } else {
        elapsed
    };
    let level = 1 + (effective / ATTRITION_STEP_TICKS);
    level.min(u64::from(MAX_ATTRITION_LEVEL)) as u8
}

/// Returns `true` when `enemy` is active and sufficiently upright/composed to physically block
/// an escape route (`Knockdown`, `Neutralized`, or `Stagger >= EXIT_BYPASS_STAGGER_TICKS` can be bypassed).
pub fn enemy_can_block_exit_path(enemy: &Enemy) -> bool {
    enemy.is_active()
        && !matches!(
            enemy.state,
            EnemyState::Knockdown { .. } | EnemyState::Neutralized
        )
        && enemy.stagger_remaining() < EXIT_BYPASS_STAGGER_TICKS
}

/// Outward escape direction for an [`ExitZone`] touching a terrain boundary edge, if any.
fn exit_escape_direction(exit: &ExitZone, terrain: &TerrainMap) -> Option<Vec2> {
    let min = exit.min();
    let max = exit.max();
    const EDGE_EPS: f32 = 0.05;
    let mut dir = Vec2::ZERO;
    if min.x <= terrain.bounds_min.x + EDGE_EPS {
        dir.x -= 1.0;
    }
    if max.x >= terrain.bounds_max.x - EDGE_EPS {
        dir.x += 1.0;
    }
    if min.y <= terrain.bounds_min.y + EDGE_EPS {
        dir.y -= 1.0;
    }
    if max.y >= terrain.bounds_max.y - EDGE_EPS {
        dir.y += 1.0;
    }
    if dir.length() > 1e-4 {
        Some(dir.normalize_or_x())
    } else {
        None
    }
}

/// Checks whether any active, non-staggered enemy physically obstructs the player's forward path
/// toward their nearest entry point on `exit` (or intercepts them directly ahead inside `exit`),
/// ignoring enemies behind the player, on the far side of a wide exit, or behind solid `blocks_los`
/// walls. Returns the nearest blocking enemy's ID.
pub fn find_exit_blocking_enemy(
    player_pos: Vec2,
    enemies: &[Enemy],
    exit: &ExitZone,
    terrain: &TerrainMap,
) -> Option<EntityId> {
    let entry_point = exit.closest_point(player_pos);
    let inside_exit = exit.contains(player_pos);
    let escape_dir = exit_escape_direction(exit, terrain);
    let seg = entry_point - player_pos;
    let len_sq = seg.x * seg.x + seg.y * seg.y;

    enemies
        .iter()
        .filter(|enemy| {
            if !enemy_can_block_exit_path(enemy) {
                return false;
            }
            if inside_exit {
                // Once inside the exit zone, only an enemy directly contesting the player's
                // position (with clear LOS and not already bypassed behind the escape direction)
                // can block final escape.
                if enemy.pos.distance(player_pos) > EXIT_PATH_BLOCK_RADIUS_M {
                    return false;
                }
                if !terrain.has_line_of_sight(player_pos, enemy.pos) {
                    return false;
                }
                if let Some(dir) = escape_dir {
                    let rel = enemy.pos - player_pos;
                    let forward_proj = rel.x * dir.x + rel.y * dir.y;
                    return forward_proj >= -0.10;
                }
                return true;
            }

            if len_sq > 1e-6 {
                let rel = enemy.pos - player_pos;
                let dot = rel.x * seg.x + rel.y * seg.y;
                if dot <= 0.0 {
                    // Enemy is behind or beside the player opposite the exit entry direction.
                    return false;
                }
                let t_raw = dot / len_sq;
                let t = t_raw.clamp(0.0, 1.0);
                let closest = player_pos + seg * t;
                let blocks_corridor = t_raw > 0.05
                    && enemy.pos.distance(closest) <= EXIT_PATH_BLOCK_RADIUS_M
                    && terrain.has_line_of_sight(enemy.pos, closest);
                let blocks_entry = enemy.pos.distance(entry_point) <= EXIT_PATH_BLOCK_RADIUS_M
                    && terrain.has_line_of_sight(enemy.pos, entry_point);
                return blocks_corridor || blocks_entry;
            }

            enemy.pos.distance(entry_point) <= EXIT_PATH_BLOCK_RADIUS_M
                && terrain.has_line_of_sight(enemy.pos, entry_point)
        })
        .min_by(|a, b| {
            let da = player_pos.distance(a.pos);
            let db = player_pos.distance(b.pos);
            da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
        })
        .map(|e| e.id)
}

/// Returns `true` when `player` has physically entered a discovered [`ExitZone`] with no active
/// enemy obstructing the exit.
pub fn has_reached_clear_exit(player: &Player, enemies: &[Enemy], terrain: &TerrainMap) -> bool {
    terrain.exits.iter().any(|exit| {
        exit.discovered
            && exit.contains(player.pos)
            && find_exit_blocking_enemy(player.pos, enemies, exit, terrain).is_none()
    })
}

/// Terrain-aware escape unlock check:
/// - On `OpenField` (no spatial exits): retains the legacy simultaneous incapacitation / 4.0m distance rule.
/// - On terrains with exits (`RoomWithDoor`, `AlleyDeadEnd`): requires reaching a discovered exit
///   without an active enemy obstructing it (abstract 4m distance escape is disabled).
pub fn can_escape_in_terrain(player: &Player, enemies: &[Enemy], terrain: &TerrainMap) -> bool {
    if !terrain.has_exits() {
        return can_escape(player, enemies);
    }
    terrain.exits.iter().any(|exit| {
        exit.discovered
            && exit.distance_to(player.pos) <= EXIT_ENTRY_TOLERANCE_M
            && find_exit_blocking_enemy(player.pos, enemies, exit, terrain).is_none()
    })
}

/// Evaluates immediate win/loss conditions (excluding explicit `ESCAPE` execution).
pub fn evaluate_outcome(player: &Player, enemies: &[Enemy]) -> GameOutcome {
    evaluate_outcome_in_terrain(player, enemies, &TerrainMap::default())
}

/// Terrain-aware win/loss evaluation: on exit-bearing terrains, reaching a discovered, unobstructed
/// [`ExitZone`] immediately achieves [`GameOutcome::VictoryEscape`].
pub fn evaluate_outcome_in_terrain(
    player: &Player,
    enemies: &[Enemy],
    terrain: &TerrainMap,
) -> GameOutcome {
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

    if terrain.has_exits() && has_reached_clear_exit(player, enemies, terrain) {
        return GameOutcome::VictoryEscape;
    }

    GameOutcome::Ongoing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::EnemyRole;

    fn duel_pair(profile: EnemyProfile, dist: f32) -> (Player, Enemy) {
        let mut player = Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let enemy = Enemy::new_with_profile(
            1,
            "Target",
            Vec2::new(dist, 0.0),
            100,
            EnemyRole::Engager,
            profile,
        );
        (player, enemy)
    }

    #[test]
    fn combat_style_and_skill_tier_modulate_hit_grapple_defense_damage_and_stagger() {
        let (player, thug) = duel_pair(EnemyProfile::default(), 0.8);
        let (_, boxer) = duel_pair(
            EnemyProfile::new(CombatStyle::Boxer, SkillTier::Novice, EnemyWeapon::Unarmed),
            0.8,
        );
        let (_, kickboxer) = duel_pair(
            EnemyProfile::new(
                CombatStyle::Kickboxer,
                SkillTier::Novice,
                EnemyWeapon::Unarmed,
            ),
            0.8,
        );
        let (_, grappler) = duel_pair(
            EnemyProfile::new(
                CombatStyle::Grappler,
                SkillTier::Novice,
                EnemyWeapon::Unarmed,
            ),
            0.8,
        );
        let (_, mixed) = duel_pair(
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Novice, EnemyWeapon::Unarmed),
            0.8,
        );

        // Boxer resists head strikes (High / PalmHeel) but is exposed to low kicks & grapples.
        let high_vs_thug = strike_zone_success_chance_pct(&player, &thug, 1, StrikeZone::High);
        let high_vs_boxer = strike_zone_success_chance_pct(&player, &boxer, 1, StrikeZone::High);
        let low_vs_boxer = strike_zone_success_chance_pct(&player, &boxer, 1, StrikeZone::Low);
        let palm_vs_boxer =
            krav_strike_success_chance_pct(&player, &boxer, 1, StrikeTechnique::PalmHeel);
        let groin_vs_boxer =
            krav_strike_success_chance_pct(&player, &boxer, 1, StrikeTechnique::GroinKick);
        assert!(high_vs_boxer < high_vs_thug);
        assert!(low_vs_boxer > high_vs_boxer);
        assert!(groin_vs_boxer > palm_vs_boxer);

        // Kickboxer checks low/push kicks better than Boxer and Thug.
        let groin_vs_kb =
            krav_strike_success_chance_pct(&player, &kickboxer, 1, StrikeTechnique::GroinKick);
        let push_vs_kb =
            krav_strike_success_chance_pct(&player, &kickboxer, 1, StrikeTechnique::PushKick);
        let push_vs_boxer =
            krav_strike_success_chance_pct(&player, &boxer, 1, StrikeTechnique::PushKick);
        assert!(groin_vs_kb < groin_vs_boxer);
        assert!(push_vs_kb < push_vs_boxer);

        // Grappler strongly resists grapple while being more open to stand-up strikes.
        let grapple_vs_thug = grapple_success_chance_pct(&player, &thug, 1);
        let grapple_vs_boxer = grapple_success_chance_pct(&player, &boxer, 1);
        let grapple_vs_grappler = grapple_success_chance_pct(&player, &grappler, 1);
        assert!(grapple_vs_grappler < grapple_vs_thug);
        assert!(grapple_vs_grappler < grapple_vs_boxer);

        // Mixed reduces both striking and grappling openings relative to Thug.
        assert!(
            strike_zone_success_chance_pct(&player, &mixed, 1, StrikeZone::Mid)
                < strike_zone_success_chance_pct(&player, &thug, 1, StrikeZone::Mid)
        );
        assert!(grapple_success_chance_pct(&player, &mixed, 1) < grapple_vs_thug);

        // SkillTier monotonically lowers player strike, grapple, and defense probabilities.
        let skill_enemies: Vec<Enemy> = SkillTier::ALL
            .iter()
            .map(|&skill| {
                duel_pair(
                    EnemyProfile::new(CombatStyle::Thug, skill, EnemyWeapon::Unarmed),
                    0.8,
                )
                .1
            })
            .collect();
        for pair in skill_enemies.windows(2) {
            assert!(
                strike_zone_success_chance_pct(&player, &pair[1], 1, StrikeZone::Mid)
                    < strike_zone_success_chance_pct(&player, &pair[0], 1, StrikeZone::Mid)
            );
            assert!(
                grapple_success_chance_pct(&player, &pair[1], 1)
                    < grapple_success_chance_pct(&player, &pair[0], 1)
            );
            assert!(
                defense_success_chance_pct(&player, &pair[1], 1)
                    < defense_success_chance_pct(&player, &pair[0], 1)
            );
        }

        // Damage & stagger weighting: Boxer rolls High better than Veteran/Untrained scaling;
        // Grappler mitigates grapple damage/stagger; Kickboxer reduces GroinKick guard penetration.
        let mut boxer_rec = boxer.clone();
        boxer_rec.state = EnemyState::Recover { remaining_ticks: 5 };
        let mut thug_rec = thug.clone();
        thug_rec.state = EnemyState::Recover { remaining_ticks: 5 };

        let res_high_boxer = resolve_player_strike(&player, &mut boxer_rec, StrikeZone::High, false);
        let res_high_thug = resolve_player_strike(&player, &mut thug_rec, StrikeZone::High, false);
        match (res_high_boxer, res_high_thug) {
            (
                StrikeResolution::Hit {
                    damage: d_b,
                    stagger_ticks: s_b,
                },
                StrikeResolution::Hit {
                    damage: d_t,
                    stagger_ticks: s_t,
                },
            ) => {
                assert!(d_b < d_t, "Boxer must mitigate head strike damage");
                assert!(s_b < s_t, "Boxer must mitigate head strike stagger");
            }
            other => panic!("expected Hit resolutions, got {other:?}"),
        }

        let mut grappler_g = grappler.clone();
        let mut boxer_g = boxer.clone();
        match (
            resolve_player_grapple(&player, &mut grappler_g),
            resolve_player_grapple(&player, &mut boxer_g),
        ) {
            (
                GrappleResolution::Clinched {
                    damage: d_g,
                    stagger_ticks: s_g,
                },
                GrappleResolution::Clinched {
                    damage: d_b,
                    stagger_ticks: s_b,
                },
            ) => {
                assert!(d_g < d_b && s_g < s_b);
            }
            other => panic!("expected Clinched resolutions, got {other:?}"),
        }

        let mut kb_guard = kickboxer.clone();
        kb_guard.state = EnemyState::Guard { remaining_ticks: 5 };
        let mut boxer_guard = boxer.clone();
        boxer_guard.state = EnemyState::Guard { remaining_ticks: 5 };
        match (
            resolve_player_krav_strike(&player, &mut kb_guard, StrikeTechnique::GroinKick, false),
            resolve_player_krav_strike(&player, &mut boxer_guard, StrikeTechnique::GroinKick, false),
        ) {
            (
                StrikeResolution::Guarded {
                    penetrated_stagger: pen_kb,
                },
                StrikeResolution::Guarded {
                    penetrated_stagger: pen_bx,
                },
            ) => {
                assert!(pen_kb > 0 && pen_bx > pen_kb);
            }
            other => panic!("expected Guarded resolutions, got {other:?}"),
        }
    }

    #[test]
    fn weapon_specs_defense_and_disarm_rules_match_armament_tiers() {
        let unarmed = EnemyWeapon::Unarmed.spec();
        let blunt = EnemyWeapon::Blunt.spec();
        let bladed = EnemyWeapon::Bladed.spec();
        let firearm = EnemyWeapon::Firearm.spec();

        assert!(firearm.attack_range_m > blunt.attack_range_m);
        assert!(blunt.attack_range_m > bladed.attack_range_m);
        assert!(bladed.attack_range_m > unarmed.attack_range_m);
        assert!(firearm.strike_damage > bladed.strike_damage);
        assert!(bladed.strike_damage > blunt.strike_damage);
        assert!(blunt.strike_damage > unarmed.strike_damage);
        assert!(unarmed.guardable && unarmed.guard_chip_damage == 0);
        assert!(blunt.guardable && blunt.guard_chip_damage > 0);
        assert!(bladed.guardable && bladed.guard_chip_damage > blunt.guard_chip_damage);
        assert!(!firearm.guardable && firearm.guard_chip_damage == 0);

        let (player, gunman) = duel_pair(
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
            1.2,
        );
        let (_, unarmed_enemy) = duel_pair(EnemyProfile::default(), 1.2);
        assert!(can_guard_attack(&player, &unarmed_enemy));
        assert!(!can_guard_attack(&player, &gunman));
        assert!(can_attempt_disarm(&player, &gunman));
        assert!(!can_attempt_disarm(&player, &unarmed_enemy));

        // Defense against armed enemies is harder than unarmed.
        assert!(
            defense_success_chance_pct(&player, &gunman, 1)
                < defense_success_chance_pct(&player, &unarmed_enemy, 1)
        );

        // Disarming a telegraphing or feinted enemy yields a higher success probability.
        let base_disarm = disarm_success_chance_pct(&player, &gunman, 1, false);
        let feint_disarm = disarm_success_chance_pct(&player, &gunman, 1, true);
        let mut tele_gunman = gunman.clone();
        tele_gunman.state = EnemyState::Telegraph { remaining_ticks: 4 };
        let tele_disarm = disarm_success_chance_pct(&player, &tele_gunman, 1, false);
        assert!(feint_disarm > base_disarm);
        assert!(tele_disarm > base_disarm);

        // Successful disarm switches enemy weapon to Unarmed and applies opening stagger.
        let res = resolve_player_disarm(&player, &mut tele_gunman);
        assert!(matches!(
            res,
            DisarmResolution::Disarmed {
                weapon: EnemyWeapon::Firearm,
                stagger_ticks
            } if stagger_ticks >= 10
        ));
        assert_eq!(tele_gunman.profile.weapon, EnemyWeapon::Unarmed);
        assert_eq!(
            resolve_player_disarm(&player, &mut tele_gunman),
            DisarmResolution::TargetUnarmed
        );
    }
}
