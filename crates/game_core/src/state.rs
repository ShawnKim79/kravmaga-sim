//! Player HFSM, Enemy FSM, roles, and spatial primitives.

use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};

pub type Tick = u64;
pub type EntityId = u32;

/// 2D world-space coordinate / vector in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    /// Returns a unit vector in the same direction as `self`, falling back to `+X` if near zero.
    pub fn normalize_or_x(self) -> Self {
        let len = self.length();
        if len > f32::EPSILON {
            Self {
                x: self.x / len,
                y: self.y / len,
            }
        } else {
            Self { x: 1.0, y: 0.0 }
        }
    }

    pub fn distance(self, other: Self) -> f32 {
        let dx = other.x - self.x;
        let dy = other.y - self.y;
        (dx * dx + dy * dy).sqrt()
    }

    /// Angle in degrees from `self` toward `other` in `[-180, 180]`.
    /// `0°` points along `+X`, `90°` along `+Y`.
    pub fn angle_to_deg(self, other: Self) -> f32 {
        let dx = other.x - self.x;
        let dy = other.y - self.y;
        dy.atan2(dx).to_degrees()
    }

    /// Moves `self` toward `target` by up to `step` meters.
    pub fn move_toward(self, target: Self, step: f32) -> Self {
        let dist = self.distance(target);
        if dist <= step || dist <= f32::EPSILON {
            return target;
        }
        let ratio = step / dist;
        Self {
            x: self.x + (target.x - self.x) * ratio,
            y: self.y + (target.y - self.y) * ratio,
        }
    }

    /// Moves `self` toward `target` by up to `step` meters without getting closer than `min_dist`.
    pub fn move_toward_min_dist(self, target: Self, step: f32, min_dist: f32) -> Self {
        let dist = self.distance(target);
        if dist <= min_dist {
            return self;
        }
        let allowed_step = step.min(dist - min_dist);
        self.move_toward(target, allowed_step)
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self::Output {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
        }
    }
}

impl MulAssign<f32> for Vec2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl Neg for Vec2 {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }
}

/// Physical momentum and directional impact data recorded on hit for action-reaction dynamics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactPhysics {
    /// Linear impulse magnitude (meters/tick initial velocity kick).
    pub impulse: f32,
    /// Impact elevation factor in `[-1.0, 1.0]` (`+1.0` High/PalmHeel, `0.0` Mid/PushKick/Elbow, `-1.0` Low/GroinKick).
    pub height_factor: f32,
    /// Signed lateral rotational torque in `[-1.0, 1.0]` from off-axis angle and hooking/slashing vectors.
    pub lateral_torque: f32,
    /// Normalized world-space impact direction from attacker toward target.
    pub dir_world: Vec2,
}

/// Tracks an active push-kick knockback slide that may culminate in a knockdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockbackSlide {
    /// Physical impulse magnitude delivered by the push kick.
    pub impulse: f32,
    /// Stability threshold required for the defender to stay on their feet.
    pub threshold: f32,
    /// Simulation ticks elapsed while sliding backward under knockback momentum.
    pub slide_ticks: u8,
    /// True if the initial impact push was already halted by a wall or another fighter.
    pub collided_on_impact: bool,
}

/// Relative direction for head turns, slips, and audio sectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Left,
    Right,
    Back,
    Front,
}

/// Krav Maga strike target zones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeZone {
    /// Face / neck
    High,
    /// Solar plexus / abdomen
    Mid,
    /// Groin / knee (50% stagger penetration through frontal guard)
    Low,
}

/// Signature Krav Maga striking techniques with distinct range, frame data, and physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeTechnique {
    /// Open-palm heel strike to chin/nose (1.5m, fast snap-back).
    PalmHeel,
    /// Front push kick / teep (1.6m, 0.80m knockback).
    PushKick,
    /// Snapping groin kick (1.4m, 50% guard stagger penetration).
    GroinKick,
    /// Close-range horizontal elbow slash (0.9m, heavy damage).
    Elbow,
    /// Downward hammer-fist smash to the exposed nape/occiput of an opponent doubled over
    /// (signature Krav Maga follow-up after a successful Groin Kick).
    HammerFist,
}

impl StrikeTechnique {
    pub const ALL: [Self; 5] = [
        Self::PalmHeel,
        Self::PushKick,
        Self::GroinKick,
        Self::Elbow,
        Self::HammerFist,
    ];

    /// Canonical state/pose label shared across `log.rs`, `replay.rs`, and `bevy_client`.
    pub const fn state_label(self) -> &'static str {
        match self {
            Self::PalmHeel => "STRIKE_PALM_HEEL",
            Self::PushKick => "STRIKE_PUSH_KICK",
            Self::GroinKick => "STRIKE_GROIN_KICK",
            Self::Elbow => "STRIKE_ELBOW",
            Self::HammerFist => "STRIKE_HAMMER_FIST",
        }
    }
}

/// Enemy hit-reaction posture when entering [`EnemyState::Stagger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HitReactionKind {
    /// High (face/neck) hit: head & torso snap backward.
    #[default]
    SnapBack,
    /// Mid (solar plexus/abdomen) hit: doubles over forward clutching torso.
    DoubleOver,
    /// Low (groin/knee) hit: buckles knees & drops hips clutching groin.
    GroinClutch,
    /// Push/slip/knockback reaction: pushed backward off-balance.
    Knockback,
    /// Frontal guard penetrated: brief guarded flinch.
    GuardFlinch,
}

/// Player Hierarchical Finite State Machine (HFSM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlayerState {
    /// Default hub: waiting or scanning surroundings.
    Observe,
    /// Turning head toward a direction (leaves frontal defense open).
    TurnHead {
        dir: Direction,
        remaining_ticks: u64,
    },
    /// Selecting or switching primary target among `IN_FOV` enemies.
    TargetSelect,
    /// Active engagement sub-states.
    Engaging(EngagingState),
    /// Post-action recovery (no defense/evasion allowed).
    Recovery { remaining_ticks: u64 },
    /// Hit-stun / stagger (no defense/evasion allowed).
    Stagger {
        remaining_ticks: u64,
        blind_hits_taken: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngagingState {
    Approach {
        target_id: EntityId,
        remaining_ticks: u64,
        /// When `true`, closes all the way into Elbow/Grapple clinch range (`CLINCH_APPROACH_DISTANCE_M`).
        close_in: bool,
    },
    Offense(OffenseState),
    Defense(DefenseState),
    /// Forced timeline pause when a third-party enemy (`Enemy_B`) intrudes.
    InterceptReact {
        intruder_id: EntityId,
        interrupted_target: Option<EntityId>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffenseState {
    Strike {
        target_id: EntityId,
        zone: StrikeZone,
        remaining_ticks: u64,
        after_feint: bool,
        /// Automatically appends a finishing Uppercut when initiated within Elbow range.
        close_uppercut: bool,
    },
    KravStrike {
        target_id: EntityId,
        technique: StrikeTechnique,
        remaining_ticks: u64,
        after_feint: bool,
    },
    Feint {
        target_id: EntityId,
        remaining_ticks: u64,
    },
    /// Close-quarters grapple/clinch available within `<= 0.5m`.
    Grapple {
        target_id: EntityId,
        remaining_ticks: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefenseState {
    GuardCounter {
        remaining_ticks: u64,
        counter_ready: bool,
    },
    ParrySlip {
        dir: Direction,
        remaining_ticks: u64,
    },
}

/// Physical attributes & endurance used for probabilistic combat resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FighterStats {
    /// Raw upper-body/core power (`1..=100`); strongly impacts `Grapple` and `PushKick`.
    pub strength: u8,
    /// Reflexes, balance, and technique execution (`1..=100`); impacts strikes, counters, and slips.
    pub physical: u8,
    /// Body mass in kilograms; determines knockback velocity resistance and knockdown threshold.
    pub weight_kg: u16,
    /// Current stamina (`0..=max_stamina`). Low stamina degrades technique success probability.
    pub stamina: u8,
    pub max_stamina: u8,
}

impl FighterStats {
    pub const fn player_default() -> Self {
        Self {
            strength: 62,
            physical: 68,
            weight_kg: 75,
            stamina: 100,
            max_stamina: 100,
        }
    }

    pub const fn for_enemy_role(role: EnemyRole) -> Self {
        match role {
            // Frontal brawler: heavier & stronger than player in raw strength, slightly slower reflexes
            EnemyRole::Engager => Self {
                strength: 74,
                physical: 60,
                weight_kg: 88,
                stamina: 100,
                max_stamina: 100,
            },
            // Agile flanker: lighter build, higher physicality
            EnemyRole::Flanker => Self {
                strength: 58,
                physical: 74,
                weight_kg: 68,
                stamina: 100,
                max_stamina: 100,
            },
            // Balanced circler
            EnemyRole::Circler => Self {
                strength: 64,
                physical: 64,
                weight_kg: 76,
                stamina: 100,
                max_stamina: 100,
            },
        }
    }

    pub fn stamina_ratio(self) -> f32 {
        if self.max_stamina == 0 {
            0.0
        } else {
            f32::from(self.stamina) / f32::from(self.max_stamina)
        }
    }

    pub fn spend_stamina(&mut self, cost: u8) {
        self.stamina = self.stamina.saturating_sub(cost);
    }

    pub fn recover_stamina(&mut self, amount: u8) {
        self.stamina = self.stamina.saturating_add(amount).min(self.max_stamina);
    }
}

/// Player entity state.
#[derive(Debug, Clone)]
pub struct Player {
    pub pos: Vec2,
    /// Facing angle in degrees (`0°` = +X).
    pub look_angle_deg: f32,
    pub hp: i32,
    pub max_hp: i32,
    pub stats: FighterStats,
    pub target_id: Option<EntityId>,
    pub state: PlayerState,
    /// True immediately after a completed `FEINT` so the next `STRIKE` bypasses guard.
    pub feint_primed: bool,
}

impl Player {
    pub fn new(pos: Vec2, look_angle_deg: f32, max_hp: i32) -> Self {
        Self {
            pos,
            look_angle_deg,
            hp: max_hp,
            max_hp,
            stats: FighterStats::player_default(),
            target_id: None,
            state: PlayerState::Observe,
            feint_primed: false,
        }
    }
}

/// 1:N AI role slots preventing unfair simultaneous dogpiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnemyRole {
    /// Max 1: frontal engagement.
    Engager,
    /// Max 1: flanks into `OUT_OF_FOV` to attempt `INTERCEPT`.
    Flanker,
    /// Remaining enemies: circle at mid-range waiting for openings.
    Circler,
}

/// Enemy Finite State Machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnemyState {
    Stalk,
    Advance { remaining_ticks: u64 },
    /// Defensive guard stance (adopted within 1.0m).
    Guard { remaining_ticks: u64 },
    /// Wind-up before strike; emits audio cue if `OUT_OF_FOV`.
    Telegraph { remaining_ticks: u64 },
    Strike { remaining_ticks: u64 },
    /// Close-quarters grapple attempt (within 0.5m).
    Grapple { remaining_ticks: u64 },
    Recover { remaining_ticks: u64 },
    Stagger {
        remaining_ticks: u64,
        reaction: HitReactionKind,
    },
    /// Knocked off feet onto the dojo mat after excessive knockback impulse; gets back up after `remaining_ticks`.
    Knockdown { remaining_ticks: u64 },
    /// Occluded behind another enemy (Body Block rule).
    Blocked,
    /// Permanently neutralized (`HP <= 0`).
    Neutralized,
}

/// Enemy entity state.
#[derive(Debug, Clone)]
pub struct Enemy {
    pub id: EntityId,
    pub name: String,
    pub pos: Vec2,
    /// Ground-plane knockback/momentum velocity (meters/tick), integrated and damped each tick.
    pub vel: Vec2,
    /// Most recent physical impact received for momentum & 3D action-reaction hit modulation.
    pub last_impact: Option<ImpactPhysics>,
    /// Active push-kick slide state evaluated over subsequent ticks for knockdown or collision trip.
    pub knockback_slide: Option<KnockbackSlide>,
    pub hp: i32,
    pub max_hp: i32,
    pub stats: FighterStats,
    pub role: EnemyRole,
    pub state: EnemyState,
    /// Last known position/velocity remembered by the player before leaving FOV.
    pub last_seen_pos: Option<Vec2>,
}

impl Enemy {
    pub fn new(
        id: EntityId,
        name: impl Into<String>,
        pos: Vec2,
        max_hp: i32,
        role: EnemyRole,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            pos,
            vel: Vec2::ZERO,
            last_impact: None,
            knockback_slide: None,
            hp: max_hp,
            max_hp,
            stats: FighterStats::for_enemy_role(role),
            role,
            state: EnemyState::Stalk,
            last_seen_pos: None,
        }
    }

    pub fn is_active(&self) -> bool {
        self.hp > 0 && !matches!(self.state, EnemyState::Neutralized)
    }

    pub fn is_downed(&self) -> bool {
        matches!(
            self.state,
            EnemyState::Knockdown { .. } | EnemyState::Neutralized
        )
    }

    pub fn stagger_remaining(&self) -> u64 {
        match self.state {
            EnemyState::Stagger {
                remaining_ticks, ..
            } => remaining_ticks,
            _ => 0,
        }
    }
}
