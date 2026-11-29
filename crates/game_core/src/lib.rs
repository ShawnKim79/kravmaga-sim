//! `game_core`: Pure deterministic simulation core for the 1st-person Krav Maga
//! tactical timeline combat prototype.
//!
//! Designed with zero rendering or engine dependencies so it can drive a
//! terminal prototype (`tui_client`) and later be embedded in Bevy or Godot.

pub mod combat;
pub mod fov;
pub mod replay;
pub mod state;
pub mod timeline;

use combat::{can_escape, enforce_min_separation, evaluate_outcome, GameOutcome};
use fov::{classify_fov, is_body_blocked, BlindSpotCue, FovVisibility};
use replay::ReplayBuffer;
use state::{Enemy, EnemyRole, EnemyState, Player, PlayerState, Tick, Vec2};
use timeline::{DecisionPoint, PlayerCommand, TickStepResult};

/// Default occlusion half-angle (degrees) used for the Body Block rule.
pub const BODY_BLOCK_HALF_ANGLE_DEG: f32 = 15.0;

/// Root simulation state containing the player, enemies, tick clock, and replay log.
#[derive(Debug, Clone)]
pub struct SimulationWorld {
    pub tick: Tick,
    pub player: Player,
    pub enemies: Vec<Enemy>,
    pub replay: ReplayBuffer,
    pub pending_cues: Vec<BlindSpotCue>,
    pub outcome: GameOutcome,
}

impl SimulationWorld {
    /// Creates a new scenario with the given player and enemy initial states.
    pub fn new(player: Player, mut enemies: Vec<Enemy>) -> Self {
        enforce_min_separation(player.pos, &mut enemies);
        let mut world = Self {
            tick: 0,
            player,
            enemies,
            replay: ReplayBuffer::new(),
            pending_cues: Vec::new(),
            outcome: GameOutcome::Ongoing,
        };
        world.replay.record(world.tick, &world.player, &world.enemies);
        world
    }

    /// Creates a default 1v3 Krav Maga prototype scenario for quick testing.
    pub fn default_1v3_scenario() -> Self {
        let player = Player::new(Vec2::new(0.0, 0.0), 0.0, 100);
        let enemies = vec![
            Enemy::new(1, "Engager", Vec2::new(2.2, 0.2), 80, EnemyRole::Engager),
            Enemy::new(2, "Flanker", Vec2::new(1.5, 2.4), 70, EnemyRole::Flanker),
            Enemy::new(3, "Circler", Vec2::new(3.2, -1.8), 75, EnemyRole::Circler),
        ];
        Self::new(player, enemies)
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

        for enemy in &mut self.enemies {
            if !enemy.is_active() {
                continue;
            }
            let blocked_by_other = positions.iter().any(|&(other_id, other_pos, other_active)| {
                other_id != enemy.id
                    && other_active
                    && is_body_blocked(
                        self.player.pos,
                        other_pos,
                        enemy.pos,
                        BODY_BLOCK_HALF_ANGLE_DEG,
                    )
            });

            if blocked_by_other && !matches!(enemy.state, EnemyState::Stagger { .. } | EnemyState::Neutralized) {
                enemy.state = EnemyState::Blocked;
            } else if matches!(enemy.state, EnemyState::Blocked) && !blocked_by_other {
                enemy.state = EnemyState::Stalk;
            }
        }
    }

    /// Applies a player command at a Decision Point.
    pub fn apply_command(&mut self, cmd: PlayerCommand) {
        timeline::apply_player_command(self, cmd);
    }

    /// Advances the simulation by a single tick and checks for Decision Points.
    pub fn step_tick(&mut self) -> TickStepResult {
        if self.outcome != GameOutcome::Ongoing {
            return TickStepResult {
                tick: self.tick,
                paused_at: None,
                outcome: self.outcome,
            };
        }

        self.tick += 1;
        self.pending_cues.clear();
        self.update_body_blocks();

        let paused_at = timeline::advance_one_tick(self);
        self.outcome = evaluate_outcome(&self.player, &self.enemies);
        self.replay.record(self.tick, &self.player, &self.enemies);

        TickStepResult {
            tick: self.tick,
            paused_at,
            outcome: self.outcome,
        }
    }

    /// Runs ticks until a Decision Point is reached or the match ends.
    pub fn run_until_decision(&mut self, max_ticks: u64) -> TickStepResult {
        for _ in 0..max_ticks {
            let res = self.step_tick();
            if res.paused_at.is_some() || res.outcome != GameOutcome::Ongoing {
                return res;
            }
        }
        TickStepResult {
            tick: self.tick,
            paused_at: Some(DecisionPoint::PlayerActionComplete),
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
