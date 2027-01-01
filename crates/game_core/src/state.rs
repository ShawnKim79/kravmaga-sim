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
    /// Moving toward a discovered terrain exit zone (subject to obstacle & enemy path blocking).
    MoveTowardExit {
        exit_id: u32,
        remaining_ticks: u64,
    },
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
    /// Close-quarters weapon disarm attempt against an armed enemy.
    Disarm {
        target_id: EntityId,
        remaining_ticks: u64,
        after_feint: bool,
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

    /// Computes enemy physical attributes from tactical [`EnemyRole`] and combat [`EnemyProfile`].
    ///
    /// For the default profile (`Thug` / `Novice` / `Unarmed`), all deltas are zero so
    /// baseline role stats match [`FighterStats::for_enemy_role`] identically.
    pub const fn for_enemy_role_and_profile(role: EnemyRole, profile: EnemyProfile) -> Self {
        let base = Self::for_enemy_role(role);
        let (style_str, style_phy, style_wt, style_stam): (i16, i16, i16, i16) = match profile.style
        {
            CombatStyle::Thug => (0, 0, 0, 0),
            CombatStyle::Boxer => (-2, 8, -2, 5),
            CombatStyle::Kickboxer => (2, 6, 0, 8),
            CombatStyle::Grappler => (10, 2, 6, 10),
            CombatStyle::Mixed => (5, 7, 2, 10),
        };
        let (skill_str, skill_phy, skill_stam): (i16, i16, i16) = match profile.skill {
            SkillTier::Untrained => (-8, -10, -15),
            SkillTier::Novice => (0, 0, 0),
            SkillTier::Trained => (6, 8, 10),
            SkillTier::Veteran => (12, 15, 20),
        };

        let strength = clamp_i16(base.strength as i16 + style_str + skill_str, 15, 98) as u8;
        let physical = clamp_i16(base.physical as i16 + style_phy + skill_phy, 15, 98) as u8;
        let weight_kg = clamp_i16(base.weight_kg as i16 + style_wt, 50, 130) as u16;
        let max_stamina =
            clamp_i16(base.max_stamina as i16 + style_stam + skill_stam, 60, 150) as u8;

        Self {
            strength,
            physical,
            weight_kg,
            stamina: max_stamina,
            max_stamina,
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

/// Combat background / fighting discipline of an enemy fighter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CombatStyle {
    /// Untrained street brawler / robber: wide swings, undisciplined guard & footwork.
    #[default]
    Thug,
    /// Boxing background: tight high guard, head movement, crisp punch counters; exposed to low kicks/clinch.
    Boxer,
    /// Kickboxing / Muay Thai: strong low/mid kick checks and stand-up range control.
    Kickboxer,
    /// Wrestling / Judo / BJJ: strong clinch/grapple resistance and takedown pressure.
    Grappler,
    /// Mixed martial arts: balanced striking and grappling defense across all zones.
    Mixed,
}

impl CombatStyle {
    pub const ALL: [Self; 5] = [
        Self::Thug,
        Self::Boxer,
        Self::Kickboxer,
        Self::Grappler,
        Self::Mixed,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Thug => "THUG",
            Self::Boxer => "BOXER",
            Self::Kickboxer => "KICKBOXER",
            Self::Grappler => "GRAPPLER",
            Self::Mixed => "MIXED",
        }
    }
}

/// Training proficiency tier affecting physical stats, telegraph speed, and defensive reactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum SkillTier {
    Untrained,
    #[default]
    Novice,
    Trained,
    Veteran,
}

impl SkillTier {
    pub const ALL: [Self; 4] = [
        Self::Untrained,
        Self::Novice,
        Self::Trained,
        Self::Veteran,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Untrained => "UNTRAINED",
            Self::Novice => "NOVICE",
            Self::Trained => "TRAINED",
            Self::Veteran => "VETERAN",
        }
    }
}

/// Weapon currently carried by an enemy fighter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnemyWeapon {
    /// Empty-handed combatant.
    #[default]
    Unarmed,
    /// Bat, pipe, or baton: extended strike reach and heavy concussive stagger.
    Blunt,
    /// Knife or edged weapon: lethal damage and high frontal-guard penetration danger.
    Bladed,
    /// Handgun: ranged aiming threat and lethal shot unless interrupted, slipped, or disarmed.
    Firearm,
}

impl EnemyWeapon {
    pub const ALL: [Self; 4] = [Self::Unarmed, Self::Blunt, Self::Bladed, Self::Firearm];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Unarmed => "UNARMED",
            Self::Blunt => "BLUNT",
            Self::Bladed => "BLADED",
            Self::Firearm => "FIREARM",
        }
    }

    pub const fn is_armed(self) -> bool {
        !matches!(self, Self::Unarmed)
    }
}

/// Composite enemy combat profile combining discipline, training tier, and armament.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EnemyProfile {
    pub style: CombatStyle,
    pub skill: SkillTier,
    pub weapon: EnemyWeapon,
}

impl EnemyProfile {
    pub const fn new(style: CombatStyle, skill: SkillTier, weapon: EnemyWeapon) -> Self {
        Self {
            style,
            skill,
            weapon,
        }
    }

    pub const fn with_style(mut self, style: CombatStyle) -> Self {
        self.style = style;
        self
    }

    pub const fn with_skill(mut self, skill: SkillTier) -> Self {
        self.skill = skill;
        self
    }

    pub const fn with_weapon(mut self, weapon: EnemyWeapon) -> Self {
        self.weapon = weapon;
        self
    }

    pub const fn is_armed(self) -> bool {
        self.weapon.is_armed()
    }

    /// Returns true when this profile matches the legacy baseline (`Thug`, `Novice`, `Unarmed`).
    pub const fn is_default_baseline(self) -> bool {
        matches!(self.style, CombatStyle::Thug)
            && matches!(self.skill, SkillTier::Novice)
            && matches!(self.weapon, EnemyWeapon::Unarmed)
    }

    /// Attack wind-up (`TELEGRAPH`) duration in ticks.
    ///
    /// Baseline (`Thug` / `Novice` / `Unarmed`) yields `4` ticks in close range and `5` ticks
    /// at standard melee range; higher [`SkillTier`] shortens wind-up while heavy weapons
    /// (`Blunt`, `Firearm` aiming) add wind-up frames.
    pub const fn telegraph_ticks(self, close_range: bool) -> u64 {
        let base: i16 = if close_range { 4 } else { 5 };
        let skill_delta: i16 = match self.skill {
            SkillTier::Untrained => 2,
            SkillTier::Novice => 0,
            SkillTier::Trained => -1,
            SkillTier::Veteran => -2,
        };
        let style_delta: i16 = match self.style {
            CombatStyle::Boxer => -1,
            _ => 0,
        };
        let weapon_delta: i16 = match self.weapon {
            EnemyWeapon::Unarmed | EnemyWeapon::Bladed => 0,
            EnemyWeapon::Blunt | EnemyWeapon::Firearm => 1,
        };
        clamp_i16(base + skill_delta + style_delta + weapon_delta, 2, 9) as u64
    }

    /// Defensive `GUARD` stance duration in ticks (baseline `4` for `Thug` / `Novice` / `Unarmed`).
    pub const fn guard_duration_ticks(self) -> u64 {
        let base: i16 = 4;
        let skill_delta: i16 = match self.skill {
            SkillTier::Untrained => -1,
            SkillTier::Novice => 0,
            SkillTier::Trained => 1,
            SkillTier::Veteran => 2,
        };
        let style_delta: i16 = match self.style {
            CombatStyle::Boxer | CombatStyle::Mixed => 1,
            _ => 0,
        };
        let weapon_delta: i16 = match self.weapon {
            EnemyWeapon::Firearm => -1,
            _ => 0,
        };
        clamp_i16(base + skill_delta + style_delta + weapon_delta, 2, 8) as u64
    }

    /// Post-attack `RECOVER` duration in ticks (baseline `6` for `Thug` / `Novice` / `Unarmed`).
    pub const fn recover_ticks(self) -> u64 {
        let base: i16 = match self.skill {
            SkillTier::Untrained => 8,
            SkillTier::Novice => 6,
            SkillTier::Trained => 5,
            SkillTier::Veteran => 4,
        };
        let weapon_delta: i16 = match self.weapon {
            EnemyWeapon::Blunt => 1,
            _ => 0,
        };
        clamp_i16(base + weapon_delta, 3, 9) as u64
    }

    /// Defensive reaction / guard-evade speed modifier (percentage points).
    /// Positive values mean sharper enemy reactions that make player attacks harder to land cleanly.
    pub const fn defense_reaction_bonus_pct(self) -> i32 {
        let skill = match self.skill {
            SkillTier::Untrained => -8,
            SkillTier::Novice => 0,
            SkillTier::Trained => 8,
            SkillTier::Veteran => 15,
        };
        let style = match self.style {
            CombatStyle::Thug => 0,
            CombatStyle::Boxer => 4,
            CombatStyle::Kickboxer => 3,
            CombatStyle::Grappler => 2,
            CombatStyle::Mixed => 5,
        };
        skill + style
    }

    /// Counter-attack / pressure modifier (percentage points) lowering player defensive margin.
    pub const fn counter_threat_bonus_pct(self) -> i32 {
        let skill = match self.skill {
            SkillTier::Untrained => -6,
            SkillTier::Novice => 0,
            SkillTier::Trained => 7,
            SkillTier::Veteran => 14,
        };
        let style = match self.style {
            CombatStyle::Thug => 0,
            CombatStyle::Boxer => 5,
            CombatStyle::Kickboxer => 4,
            CombatStyle::Grappler => 3,
            CombatStyle::Mixed => 5,
        };
        skill + style
    }
}

const fn clamp_i16(val: i16, min: i16, max: i16) -> i16 {
    if val < min {
        min
    } else if val > max {
        max
    } else {
        val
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
    pub profile: EnemyProfile,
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
        Self::new_with_profile(id, name, pos, max_hp, role, EnemyProfile::default())
    }

    pub fn new_with_profile(
        id: EntityId,
        name: impl Into<String>,
        pos: Vec2,
        max_hp: i32,
        role: EnemyRole,
        profile: EnemyProfile,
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
            stats: FighterStats::for_enemy_role_and_profile(role, profile),
            role,
            profile,
            state: EnemyState::Stalk,
            last_seen_pos: None,
        }
    }

    /// Replaces this enemy's [`EnemyProfile`] and recalculates role+profile [`FighterStats`].
    pub fn with_profile(mut self, profile: EnemyProfile) -> Self {
        self.profile = profile;
        self.stats = FighterStats::for_enemy_role_and_profile(self.role, profile);
        self
    }

    /// Updates only the carried weapon (e.g., stripping a weapon via `Disarm`).
    pub fn set_weapon(&mut self, weapon: EnemyWeapon) {
        self.profile.weapon = weapon;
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
