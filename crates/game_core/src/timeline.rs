//! Continuous real-time tick loop with melee-range Active-Pause Decision Points and command dispatch.

use crate::combat::{
    can_escape, can_guard_attack, enforce_min_separation, move_with_collision, GameOutcome,
    GrappleResolution, StrikeResolution, CLOSE_COMBAT_RANGE_M, ENEMY_MIN_APPROACH_DISTANCE_M,
    GRAPPLE_RANGE_M, GRAPPLE_RECOVERY_TICKS, GRAPPLE_WINDUP_TICKS, GUARDED_STRIKE_RECOVERY_TICKS,
    MELEE_RANGE_M, MIN_COMBAT_DISTANCE_M, PARRY_SLIP_DISTANCE_M, PARRY_SLIP_ENEMY_STAGGER_TICKS,
    STRIKE_APPROACH_DISTANCE_M,
};
use crate::fov::{audio_sector, classify_fov, BlindSpotCue, FovVisibility};
use crate::log::{
    enemy_state_label, player_state_label, CombatEvent, EnemyAttackKind, EnemyAttackOutcome,
};
use crate::state::{
    DefenseState, Direction, Enemy, EnemyRole, EnemyState, EngagingState, EntityId,
    HitReactionKind, OffenseState, PlayerState, StrikeTechnique, StrikeZone, Tick, Vec2,
};
use crate::SimulationWorld;

/// Simulation tick rate (`10 ticks = 1.0 second`).
pub const TICKS_PER_SECOND: u64 = 10;

/// Automatic pause triggers for tactical decision interrupts.
///
/// `PlayerActionComplete` is retained for client enum compatibility, while continuous
/// real-time progression pauses only on melee-range entry/engagement, close-range
/// windups, blind-spot cues, and third-party intercepts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecisionPoint {
    PlayerActionComplete,
    InFovThreatStarted { enemy_id: EntityId },
    BlindSpotAudioCue { enemy_id: EntityId },
    ThirdPartyIntercept { intruder_id: EntityId },
}

/// Output of advancing a single tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickStepResult {
    pub tick: Tick,
    pub paused_at: Option<DecisionPoint>,
    pub outcome: GameOutcome,
}

/// Commands the player can issue at a Decision Point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlayerCommand {
    Continue,
    Wait { ticks: u64 },
    TurnHead { dir: Direction },
    SelectTarget { target_id: EntityId },
    Approach { target_id: EntityId },
    Strike { target_id: EntityId, zone: StrikeZone },
    KravStrike {
        target_id: EntityId,
        technique: StrikeTechnique,
    },
    Feint { target_id: EntityId },
    Grapple { target_id: EntityId },
    GuardCounter,
    ParrySlip { dir: Direction },
    SwitchToDefend { intruder_id: EntityId },
    CommitOriginal,
    Disengage,
    Escape,
}

/// Lists valid commands for the current player state.
pub fn available_commands(world: &SimulationWorld) -> Vec<PlayerCommand> {
    if world.player.hp <= 0 {
        return Vec::new();
    }
    if let PlayerState::Stagger {
        blind_hits_taken, ..
    } = world.player.state
    {
        if blind_hits_taken >= 2 {
            return Vec::new();
        }
    }

    let mut cmds = Vec::new();

    if can_escape(&world.player, &world.enemies) {
        cmds.push(PlayerCommand::Escape);
    }

    match &world.player.state {
        PlayerState::Observe | PlayerState::TargetSelect => {
            cmds.push(PlayerCommand::TurnHead {
                dir: Direction::Left,
            });
            cmds.push(PlayerCommand::TurnHead {
                dir: Direction::Right,
            });
            cmds.push(PlayerCommand::TurnHead {
                dir: Direction::Back,
            });

            for enemy in &world.enemies {
                if enemy.is_active()
                    && classify_fov(world.player.pos, world.player.look_angle_deg, enemy.pos)
                        == FovVisibility::InFov
                {
                    cmds.push(PlayerCommand::SelectTarget {
                        target_id: enemy.id,
                    });
                }
            }

            if let Some(target_id) = world.player.target_id {
                if let Some(target) = world
                    .enemies
                    .iter()
                    .find(|e| e.id == target_id && e.is_active())
                {
                    let target_dist = world.player.pos.distance(target.pos);
                    if target_dist > STRIKE_APPROACH_DISTANCE_M + 0.05 {
                        cmds.push(PlayerCommand::Approach { target_id });
                    }
                    if target_dist <= MELEE_RANGE_M {
                        cmds.push(PlayerCommand::Strike {
                            target_id,
                            zone: StrikeZone::High,
                        });
                        cmds.push(PlayerCommand::Strike {
                            target_id,
                            zone: StrikeZone::Mid,
                        });
                        cmds.push(PlayerCommand::Strike {
                            target_id,
                            zone: StrikeZone::Low,
                        });
                        cmds.push(PlayerCommand::Feint { target_id });
                    }
                    for technique in StrikeTechnique::ALL {
                        if target_dist <= technique.range_m() {
                            cmds.push(PlayerCommand::KravStrike {
                                target_id,
                                technique,
                            });
                        }
                    }
                    if target_dist <= GRAPPLE_RANGE_M {
                        cmds.push(PlayerCommand::Grapple { target_id });
                    }
                }
            }

            let has_close_threat = world.enemies.iter().any(|e| {
                e.is_active() && world.player.pos.distance(e.pos) <= CLOSE_COMBAT_RANGE_M + 1.0
            });
            if has_close_threat {
                cmds.push(PlayerCommand::GuardCounter);
                cmds.push(PlayerCommand::ParrySlip {
                    dir: Direction::Left,
                });
                cmds.push(PlayerCommand::ParrySlip {
                    dir: Direction::Right,
                });
            }
        }
        PlayerState::Engaging(EngagingState::InterceptReact { intruder_id, .. }) => {
            cmds.push(PlayerCommand::SwitchToDefend {
                intruder_id: *intruder_id,
            });
            cmds.push(PlayerCommand::CommitOriginal);
            cmds.push(PlayerCommand::Disengage);
        }
        PlayerState::TurnHead { .. } | PlayerState::Engaging(EngagingState::Approach { .. }) => {
            cmds.push(PlayerCommand::GuardCounter);
            cmds.push(PlayerCommand::ParrySlip {
                dir: Direction::Left,
            });
            cmds.push(PlayerCommand::ParrySlip {
                dir: Direction::Right,
            });
            cmds.push(PlayerCommand::Disengage);
        }
        PlayerState::Engaging(EngagingState::Offense(_))
        | PlayerState::Engaging(EngagingState::Defense(_))
        | PlayerState::Recovery { .. }
        | PlayerState::Stagger { .. } => {
            cmds.push(PlayerCommand::Continue);
        }
    }

    cmds
}

/// Applies a player command to transition the HFSM and records structured combat logs.
pub fn apply_player_command(world: &mut SimulationWorld, cmd: PlayerCommand) {
    world.audit_anomalies();

    let available_command_count = available_commands(world).len();
    let prev_player_state = player_state_label(&world.player.state);
    let prev_outcome = world.outcome;

    match cmd.clone() {
        PlayerCommand::Continue => {}
        PlayerCommand::Wait { ticks } => {
            world.player.state = PlayerState::Recovery {
                remaining_ticks: ticks.max(1),
            };
        }
        PlayerCommand::TurnHead { dir } => {
            world.player.state = PlayerState::TurnHead {
                dir,
                remaining_ticks: 3,
            };
        }
        PlayerCommand::SelectTarget { target_id } => {
            world.player.target_id = Some(target_id);
            if let Some(target) = world
                .enemies
                .iter()
                .find(|e| e.id == target_id && e.is_active())
            {
                world.player.look_angle_deg = world.player.pos.angle_to_deg(target.pos);
            }
            world.player.state = PlayerState::Observe;
        }
        PlayerCommand::Approach { target_id } => {
            world.player.target_id = Some(target_id);
            if let Some(target) = world
                .enemies
                .iter()
                .find(|e| e.id == target_id && e.is_active())
            {
                world.player.look_angle_deg = world.player.pos.angle_to_deg(target.pos);
            }
            world.player.state = PlayerState::Engaging(EngagingState::Approach {
                target_id,
                remaining_ticks: 4,
            });
        }
        PlayerCommand::Strike { target_id, zone } => {
            let after_feint = world.player.feint_primed;
            world.player.feint_primed = false;
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                    target_id,
                    zone,
                    remaining_ticks: zone.spec().windup_ticks,
                    after_feint,
                }));
        }
        PlayerCommand::KravStrike {
            target_id,
            technique,
        } => {
            let after_feint = world.player.feint_primed;
            world.player.feint_primed = false;
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
                    target_id,
                    technique,
                    remaining_ticks: technique.spec().windup_ticks,
                    after_feint,
                }));
        }
        PlayerCommand::Feint { target_id } => {
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
                    target_id,
                    remaining_ticks: 3,
                }));
        }
        PlayerCommand::Grapple { target_id } => {
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple {
                    target_id,
                    remaining_ticks: GRAPPLE_WINDUP_TICKS,
                }));
        }
        PlayerCommand::GuardCounter => {
            world.player.state =
                PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                    remaining_ticks: 6,
                    counter_ready: false,
                }));
        }
        PlayerCommand::ParrySlip { dir } => {
            world.player.state =
                PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                    dir,
                    remaining_ticks: 4,
                }));
        }
        PlayerCommand::SwitchToDefend { intruder_id } => {
            world.player.target_id = Some(intruder_id);
            world.player.state =
                PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                    remaining_ticks: 5,
                    counter_ready: false,
                }));
        }
        PlayerCommand::CommitOriginal => {
            if let Some(target_id) = world.player.target_id {
                world.player.state = PlayerState::Engaging(EngagingState::Approach {
                    target_id,
                    remaining_ticks: 2,
                });
            } else {
                world.player.state = PlayerState::Observe;
            }
        }
        PlayerCommand::Disengage => {
            let rad = world.player.look_angle_deg.to_radians();
            let desired = Vec2::new(
                world.player.pos.x - rad.cos() * 1.0,
                world.player.pos.y - rad.sin() * 1.0,
            );
            let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
            world.player.pos = move_with_collision(
                world.player.pos,
                desired,
                &obstacles,
                MIN_COMBAT_DISTANCE_M,
            );
            enforce_min_separation(&mut world.player.pos, &mut world.enemies);
            world.player.state = PlayerState::Observe;
        }
        PlayerCommand::Escape => {
            if can_escape(&world.player, &world.enemies) {
                world.outcome = GameOutcome::VictoryEscape;
            }
        }
    }

    let next_player_state = player_state_label(&world.player.state);
    world.push_log(CombatEvent::CommandApplied {
        command: cmd,
        prev_player_state: prev_player_state.to_string(),
        next_player_state: next_player_state.to_string(),
        available_command_count,
    });

    if prev_player_state != next_player_state {
        world.push_log(CombatEvent::PlayerStateChanged {
            from: prev_player_state.to_string(),
            to: next_player_state.to_string(),
        });
    }

    if prev_outcome != world.outcome {
        world.push_log(CombatEvent::OutcomeChanged {
            from: prev_outcome,
            to: world.outcome,
        });
    }

    world.audit_anomalies();
}

/// Returns `true` when the player is in a state that can immediately act on a threat interrupt
/// without being locked inside an un-cancellable animation, recovery, or stagger.
fn player_can_react_to_threat(state: &PlayerState) -> bool {
    matches!(
        state,
        PlayerState::Observe
            | PlayerState::TargetSelect
            | PlayerState::TurnHead { .. }
            | PlayerState::Engaging(EngagingState::Approach { .. })
    )
}

/// Emits blind-spot telegraph audio cues (when `OutOfFov`) and sets a melee threat Decision Point
/// if the player can currently react and no higher-priority interrupt is already active.
fn notify_melee_windup(
    world: &mut SimulationWorld,
    player_pos: Vec2,
    look_angle: f32,
    enemy_id: EntityId,
    enemy_pos: Vec2,
    pause_reason: &mut Option<DecisionPoint>,
) {
    let vis = classify_fov(player_pos, look_angle, enemy_pos);
    if vis == FovVisibility::InFov {
        if player_can_react_to_threat(&world.player.state) && pause_reason.is_none() {
            *pause_reason = Some(DecisionPoint::InFovThreatStarted { enemy_id });
        }
    } else {
        let sector = audio_sector(player_pos, look_angle, enemy_pos);
        world.pending_cues.push(BlindSpotCue::TelegraphAudio {
            enemy_id,
            sector,
        });
        if player_can_react_to_threat(&world.player.state) && pause_reason.is_none() {
            *pause_reason = Some(DecisionPoint::BlindSpotAudioCue { enemy_id });
        }
    }
}

/// Advances player and enemy timers by 1 tick and returns any triggered Decision Point.
pub fn advance_one_tick(world: &mut SimulationWorld) -> Option<DecisionPoint> {
    let mut pause_reason: Option<DecisionPoint> = None;
    let prev_in_melee: Vec<(EntityId, bool)> = world
        .enemies
        .iter()
        .map(|e| (e.id, e.is_active() && world.player.pos.distance(e.pos) <= MELEE_RANGE_M))
        .collect();
    let mut player_returned_to_observe = false;

    // 1. Advance player state timers
    if matches!(world.player.state, PlayerState::Observe | PlayerState::TargetSelect) {
        world.player.stats.recover_stamina(2);
    }
    let prev_player_label = player_state_label(&world.player.state);
    let next_player_state = match world.player.state.clone() {
        PlayerState::TurnHead {
            dir,
            remaining_ticks,
        } => {
            if remaining_ticks <= 1 {
                let delta = match dir {
                    Direction::Left => 75.0,
                    Direction::Right => -75.0,
                    Direction::Back => 180.0,
                    Direction::Front => 0.0,
                };
                world.player.look_angle_deg += delta;
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::TurnHead {
                    dir,
                    remaining_ticks: remaining_ticks - 1,
                }
            }
        }
        PlayerState::Recovery { remaining_ticks } => {
            if remaining_ticks <= 1 {
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Recovery {
                    remaining_ticks: remaining_ticks - 1,
                }
            }
        }
        PlayerState::Stagger {
            remaining_ticks,
            blind_hits_taken,
        } => {
            if remaining_ticks <= 1 {
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Stagger {
                    remaining_ticks: remaining_ticks - 1,
                    blind_hits_taken,
                }
            }
        }
        PlayerState::Engaging(EngagingState::Approach {
            target_id,
            remaining_ticks,
        }) => {
            let reached_strike_range = if let Some(target_pos) = world
                .enemies
                .iter()
                .find(|e| e.id == target_id && e.is_active())
                .map(|e| e.pos)
            {
                let desired = world.player.pos.move_toward_min_dist(
                    target_pos,
                    0.38,
                    STRIKE_APPROACH_DISTANCE_M,
                );
                let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
                world.player.pos = move_with_collision(
                    world.player.pos,
                    desired,
                    &obstacles,
                    MIN_COMBAT_DISTANCE_M,
                );
                enforce_min_separation(&mut world.player.pos, &mut world.enemies);
                world.player.pos.distance(target_pos) <= STRIKE_APPROACH_DISTANCE_M + 1e-3
            } else {
                true
            };
            if remaining_ticks <= 1 || reached_strike_range {
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Engaging(EngagingState::Approach {
                    target_id,
                    remaining_ticks: remaining_ticks - 1,
                })
            }
        }
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
            target_id: _,
            remaining_ticks,
        })) => {
            if remaining_ticks <= 1 {
                world.player.feint_primed = true;
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
                    target_id: world.player.target_id.unwrap_or(0),
                    remaining_ticks: remaining_ticks - 1,
                }))
            }
        }
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
            target_id,
            zone,
            remaining_ticks,
            after_feint,
        })) => {
            if remaining_ticks <= 1 {
                world.player.stats.spend_stamina(8);
                let mut recovery = zone.spec().recovery_ticks;
                match world.resolve_player_strike_probabilistic(target_id, zone, after_feint) {
                    StrikeResolution::Guarded { .. } => {
                        recovery = GUARDED_STRIKE_RECOVERY_TICKS;
                    }
                    StrikeResolution::Evaded => {
                        recovery = 4;
                    }
                    _ => {}
                }
                PlayerState::Recovery {
                    remaining_ticks: recovery,
                }
            } else {
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                    target_id,
                    zone,
                    remaining_ticks: remaining_ticks - 1,
                    after_feint,
                }))
            }
        }
        PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
            target_id,
            technique,
            remaining_ticks,
            after_feint,
        })) => {
            if remaining_ticks <= 1 {
                world.player.stats.spend_stamina(10);
                let mut recovery = technique.spec().recovery_ticks;
                match world.resolve_player_krav_strike_probabilistic(
                    target_id,
                    technique,
                    after_feint,
                ) {
                    StrikeResolution::Guarded { .. } => {
                        recovery = GUARDED_STRIKE_RECOVERY_TICKS;
                    }
                    StrikeResolution::Evaded => {
                        recovery = 4;
                    }
                    _ => {}
                }
                PlayerState::Recovery {
                    remaining_ticks: recovery,
                }
            } else {
                PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
                    target_id,
                    technique,
                    remaining_ticks: remaining_ticks - 1,
                    after_feint,
                }))
            }
        }
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple {
            target_id,
            remaining_ticks,
        })) => {
            if remaining_ticks <= 1 {
                world.player.stats.spend_stamina(14);
                let recovery = match world.resolve_player_grapple_probabilistic(target_id) {
                    GrappleResolution::Resisted => 5,
                    _ => GRAPPLE_RECOVERY_TICKS,
                };
                PlayerState::Recovery {
                    remaining_ticks: recovery,
                }
            } else {
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple {
                    target_id,
                    remaining_ticks: remaining_ticks - 1,
                }))
            }
        }
        PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
            remaining_ticks,
            counter_ready,
        })) => {
            if remaining_ticks <= 1 {
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                    remaining_ticks: remaining_ticks - 1,
                    counter_ready,
                }))
            }
        }
        PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
            dir,
            remaining_ticks,
        })) => {
            if remaining_ticks <= 1 {
                let side_angle = match dir {
                    Direction::Left => world.player.look_angle_deg + 90.0,
                    Direction::Right => world.player.look_angle_deg - 90.0,
                    Direction::Back => world.player.look_angle_deg + 180.0,
                    Direction::Front => world.player.look_angle_deg,
                }
                .to_radians();
                let desired = Vec2::new(
                    world.player.pos.x + side_angle.cos() * PARRY_SLIP_DISTANCE_M,
                    world.player.pos.y + side_angle.sin() * PARRY_SLIP_DISTANCE_M,
                );
                let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
                world.player.pos = move_with_collision(
                    world.player.pos,
                    desired,
                    &obstacles,
                    MIN_COMBAT_DISTANCE_M,
                );
                enforce_min_separation(&mut world.player.pos, &mut world.enemies);
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                    dir,
                    remaining_ticks: remaining_ticks - 1,
                }))
            }
        }
        other => other,
    };
    world.player.state = next_player_state;
    let next_player_label = player_state_label(&world.player.state);
    if next_player_label != prev_player_label {
        world.push_log(CombatEvent::PlayerStateChanged {
            from: prev_player_label.to_string(),
            to: next_player_label.to_string(),
        });
    }

    // 1b. Integrate enemy knockback momentum with ground friction damping and swept-circle collision
    for idx in 0..world.enemies.len() {
        if !world.enemies[idx].is_active() {
            world.enemies[idx].vel = Vec2::ZERO;
            continue;
        }
        let speed = world.enemies[idx].vel.length();
        if speed < crate::combat::ENEMY_VEL_STOP_EPSILON {
            world.enemies[idx].vel = Vec2::ZERO;
            continue;
        }
        let start = world.enemies[idx].pos;
        let desired = start + world.enemies[idx].vel;
        let mut obstacles: Vec<Vec2> = world
            .enemies
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(_, e)| e.pos)
            .collect();
        obstacles.push(world.player.pos);
        let next_pos = move_with_collision(start, desired, &obstacles, MIN_COMBAT_DISTANCE_M);
        world.enemies[idx].pos = next_pos;

        let moved = next_pos - start;
        let damped = if moved.length() < speed * 0.25 {
            moved * crate::combat::ENEMY_VEL_FRICTION_DAMPING
        } else {
            world.enemies[idx].vel * crate::combat::ENEMY_VEL_FRICTION_DAMPING
        };
        world.enemies[idx].vel = if damped.length() < crate::combat::ENEMY_VEL_STOP_EPSILON {
            Vec2::ZERO
        } else {
            damped
        };
    }

    // 2. Advance enemy AI timers & check threat / blind-spot / intercept triggers
    let player_pos = world.player.pos;
    let look_angle = world.player.look_angle_deg;
    let current_tick = world.tick;

    for idx in 0..world.enemies.len() {
        if !world.enemies[idx].is_active() {
            continue;
        }

        let enemy_id = world.enemies[idx].id;
        let enemy_role = world.enemies[idx].role;
        let prev_enemy_label = enemy_state_label(&world.enemies[idx].state);
        let prev_player_label_in_loop = player_state_label(&world.player.state);
        let player_hp_before = world.player.hp;

        let vis = classify_fov(player_pos, look_angle, world.enemies[idx].pos);
        if vis == FovVisibility::InFov {
            world.enemies[idx].last_seen_pos = Some(world.enemies[idx].pos);
        }
        let dist = world.enemies[idx].pos.distance(player_pos);

        let mut enemy_attack_log: Option<(EnemyAttackKind, f32, EnemyAttackOutcome)> = None;

        match world.enemies[idx].state.clone() {
            EnemyState::Stagger {
                remaining_ticks,
                reaction,
            } => {
                if remaining_ticks <= 1 {
                    world.enemies[idx].state = EnemyState::Stalk;
                    world.enemies[idx].last_impact = None;
                } else {
                    world.enemies[idx].state = EnemyState::Stagger {
                        remaining_ticks: remaining_ticks - 1,
                        reaction,
                    };
                }
            }
            EnemyState::Recover { remaining_ticks } => {
                world.enemies[idx].state = if remaining_ticks <= 1 {
                    EnemyState::Stalk
                } else {
                    EnemyState::Recover {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Guard { remaining_ticks } => {
                world.enemies[idx].state = if remaining_ticks <= 1 {
                    EnemyState::Stalk
                } else {
                    EnemyState::Guard {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Stalk => {
                if dist <= CLOSE_COMBAT_RANGE_M {
                    let next_state = choose_close_combat_state(enemy_id, current_tick, dist);
                    let is_attack_windup = matches!(
                        next_state,
                        EnemyState::Telegraph { .. } | EnemyState::Grapple { .. }
                    );
                    world.enemies[idx].state = next_state;
                    if is_attack_windup {
                        let enemy_pos = world.enemies[idx].pos;
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            enemy_pos,
                            &mut pause_reason,
                        );
                    }
                } else if enemy_role == EnemyRole::Engager && dist > MELEE_RANGE_M {
                    world.enemies[idx].state = EnemyState::Advance { remaining_ticks: 4 };
                } else if enemy_role == EnemyRole::Engager && dist <= MELEE_RANGE_M {
                    world.enemies[idx].state = EnemyState::Telegraph { remaining_ticks: 5 };
                    let enemy_pos = world.enemies[idx].pos;
                    notify_melee_windup(
                        world,
                        player_pos,
                        look_angle,
                        enemy_id,
                        enemy_pos,
                        &mut pause_reason,
                    );
                } else if enemy_role == EnemyRole::Flanker {
                    move_enemy_toward_player(&mut world.enemies, idx, player_pos, 0.18);
                    let new_pos = world.enemies[idx].pos;
                    let new_dist = new_pos.distance(player_pos);
                    let new_vis = classify_fov(player_pos, look_angle, new_pos);
                    if new_vis == FovVisibility::OutOfFov && new_dist <= 2.2 {
                        let sector = audio_sector(player_pos, look_angle, new_pos);
                        world.pending_cues.push(BlindSpotCue::Footstep {
                            enemy_id,
                            sector,
                            approaching_fast: true,
                        });
                        if matches!(
                            world.player.state,
                            PlayerState::Engaging(EngagingState::Approach { .. })
                                | PlayerState::Engaging(EngagingState::Defense(_))
                        ) {
                            world.player.state =
                                PlayerState::Engaging(EngagingState::InterceptReact {
                                    intruder_id: enemy_id,
                                    interrupted_target: world.player.target_id,
                                });
                            pause_reason = Some(DecisionPoint::ThirdPartyIntercept {
                                intruder_id: enemy_id,
                            });
                        }
                    }
                }
            }
            EnemyState::Advance { remaining_ticks } => {
                move_enemy_toward_player(&mut world.enemies, idx, player_pos, 0.25);
                let new_pos = world.enemies[idx].pos;
                let new_dist = new_pos.distance(player_pos);
                if new_dist <= GRAPPLE_RANGE_M
                    || (new_dist <= CLOSE_COMBAT_RANGE_M && remaining_ticks <= 1)
                {
                    let next_state = choose_close_combat_state(enemy_id, current_tick, new_dist);
                    let is_attack_windup = matches!(
                        next_state,
                        EnemyState::Telegraph { .. } | EnemyState::Grapple { .. }
                    );
                    world.enemies[idx].state = next_state;
                    if is_attack_windup {
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            new_pos,
                            &mut pause_reason,
                        );
                    }
                } else if new_dist <= MELEE_RANGE_M {
                    if remaining_ticks <= 1 {
                        world.enemies[idx].state = EnemyState::Telegraph { remaining_ticks: 5 };
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            new_pos,
                            &mut pause_reason,
                        );
                    } else {
                        world.enemies[idx].state = EnemyState::Advance {
                            remaining_ticks: remaining_ticks - 1,
                        };
                    }
                } else {
                    world.enemies[idx].state = if remaining_ticks <= 1 {
                        EnemyState::Advance { remaining_ticks: 4 }
                    } else {
                        EnemyState::Advance {
                            remaining_ticks: remaining_ticks - 1,
                        }
                    };
                }
            }
            EnemyState::Telegraph { remaining_ticks } => {
                world.enemies[idx].state = if remaining_ticks <= 1 {
                    EnemyState::Strike { remaining_ticks: 1 }
                } else {
                    EnemyState::Telegraph {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Strike { .. } => {
                let strike_dist = world.enemies[idx].pos.distance(player_pos);
                let in_range = strike_dist <= 1.6;
                if in_range {
                    let guarded = matches!(
                        world.player.state,
                        PlayerState::Engaging(EngagingState::Defense(
                            DefenseState::GuardCounter { .. }
                        ))
                    ) && can_guard_attack(&world.player, &world.enemies[idx]);

                    if matches!(
                        world.player.state,
                        PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                            ..
                        }))
                    ) {
                        world.enemies[idx].state = EnemyState::Stagger {
                            remaining_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                            reaction: HitReactionKind::Knockback,
                        };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Strike,
                            strike_dist,
                            EnemyAttackOutcome::SlippedByPlayer {
                                enemy_stagger_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                            },
                        ));
                    } else if guarded {
                        world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 6 };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Strike,
                            strike_dist,
                            EnemyAttackOutcome::GuardedByPlayer,
                        ));
                    } else {
                        world.player.hp = (world.player.hp - 18).max(0);
                        let prev_blind = match world.player.state {
                            PlayerState::Stagger {
                                blind_hits_taken, ..
                            } => blind_hits_taken,
                            _ => 0,
                        };
                        let blind_spot = vis == FovVisibility::OutOfFov;
                        let added_blind = u32::from(blind_spot);
                        world.player.state = PlayerState::Stagger {
                            remaining_ticks: 5,
                            blind_hits_taken: prev_blind + added_blind,
                        };
                        world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 6 };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Strike,
                            strike_dist,
                            EnemyAttackOutcome::HitPlayer {
                                damage: 18,
                                blind_spot,
                            },
                        ));
                    }
                } else {
                    world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 6 };
                    enemy_attack_log = Some((
                        EnemyAttackKind::Strike,
                        strike_dist,
                        EnemyAttackOutcome::MissedOutOfRange,
                    ));
                }
            }
            EnemyState::Grapple { remaining_ticks } => {
                if remaining_ticks <= 1 {
                    if dist <= GRAPPLE_RANGE_M + 0.15 {
                        if matches!(
                            world.player.state,
                            PlayerState::Engaging(EngagingState::Defense(
                                DefenseState::ParrySlip { .. }
                            ))
                        ) {
                            world.enemies[idx].state = EnemyState::Stagger {
                                remaining_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                reaction: HitReactionKind::Knockback,
                            };
                            enemy_attack_log = Some((
                                EnemyAttackKind::Grapple,
                                dist,
                                EnemyAttackOutcome::SlippedByPlayer {
                                    enemy_stagger_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                },
                            ));
                        } else {
                            world.player.hp = (world.player.hp - 12).max(0);
                            let prev_blind = match world.player.state {
                                PlayerState::Stagger {
                                    blind_hits_taken, ..
                                } => blind_hits_taken,
                                _ => 0,
                            };
                            let blind_spot = vis == FovVisibility::OutOfFov;
                            let added_blind = u32::from(blind_spot);
                            world.player.state = PlayerState::Stagger {
                                remaining_ticks: 6,
                                blind_hits_taken: prev_blind + added_blind,
                            };
                            world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 6 };
                            enemy_attack_log = Some((
                                EnemyAttackKind::Grapple,
                                dist,
                                EnemyAttackOutcome::HitPlayer {
                                    damage: 12,
                                    blind_spot,
                                },
                            ));
                        }
                    } else {
                        world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 6 };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Grapple,
                            dist,
                            EnemyAttackOutcome::MissedOutOfRange,
                        ));
                    }
                } else {
                    world.enemies[idx].state = EnemyState::Grapple {
                        remaining_ticks: remaining_ticks - 1,
                    };
                }
            }
            EnemyState::Blocked | EnemyState::Neutralized => {}
        }

        if let Some((kind, attack_dist, outcome)) = enemy_attack_log {
            world.push_log(CombatEvent::EnemyAttackResolved {
                enemy_id,
                kind,
                distance_m: attack_dist,
                outcome,
                player_hp_before,
                player_hp_after: world.player.hp,
            });
        }

        let after_player_label = player_state_label(&world.player.state);
        if after_player_label != prev_player_label_in_loop {
            world.push_log(CombatEvent::PlayerStateChanged {
                from: prev_player_label_in_loop.to_string(),
                to: after_player_label.to_string(),
            });
        }

        let after_enemy_label = enemy_state_label(&world.enemies[idx].state);
        if after_enemy_label != prev_enemy_label {
            let dist_after = world.player.pos.distance(world.enemies[idx].pos);
            world.push_log(CombatEvent::EnemyStateChanged {
                enemy_id,
                from: prev_enemy_label.to_string(),
                to: after_enemy_label.to_string(),
                distance_m: dist_after,
            });
        }
    }

    enforce_min_separation(&mut world.player.pos, &mut world.enemies);

    // Clear any threat pause if the player became locked in an un-cancellable state
    // (e.g. staggered by another enemy later in the same tick) rather than InterceptReact.
    let can_pause_now = player_can_react_to_threat(&world.player.state)
        || matches!(
            world.player.state,
            PlayerState::Engaging(EngagingState::InterceptReact { .. })
        );
    if !can_pause_now {
        pause_reason = None;
    }

    // 3. Melee-range entry & post-action Observe re-evaluation interrupt:
    // Pause when an active enemy newly crosses into `MELEE_RANGE_M`, or when the player
    // finishes an action and returns to `Observe` with an active enemy already in `MELEE_RANGE_M`.
    if pause_reason.is_none()
        && matches!(
            world.player.state,
            PlayerState::Observe | PlayerState::TargetSelect
        )
    {
        let was_in_melee = |id: EntityId| -> bool {
            prev_in_melee
                .iter()
                .find(|(eid, _)| *eid == id)
                .map(|(_, in_range)| *in_range)
                .unwrap_or(false)
        };

        let trigger_enemy = world
            .enemies
            .iter()
            .filter(|e| {
                if !e.is_active() {
                    return false;
                }
                let dist_now = world.player.pos.distance(e.pos);
                dist_now <= MELEE_RANGE_M && (!was_in_melee(e.id) || player_returned_to_observe)
            })
            .min_by(|a, b| {
                let da = world.player.pos.distance(a.pos);
                let db = world.player.pos.distance(b.pos);
                da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
            })
            .map(|e| (e.id, e.pos));

        if let Some((enemy_id, enemy_pos)) = trigger_enemy {
            let cur_vis = classify_fov(world.player.pos, world.player.look_angle_deg, enemy_pos);
            if cur_vis == FovVisibility::InFov {
                pause_reason = Some(DecisionPoint::InFovThreatStarted { enemy_id });
            } else {
                let has_cue_for_enemy = world.pending_cues.iter().any(|cue| match cue {
                    BlindSpotCue::Footstep { enemy_id: id, .. }
                    | BlindSpotCue::TelegraphAudio { enemy_id: id, .. }
                    | BlindSpotCue::InterceptWarning { enemy_id: id, .. } => *id == enemy_id,
                });
                if !has_cue_for_enemy {
                    let sector =
                        audio_sector(world.player.pos, world.player.look_angle_deg, enemy_pos);
                    world.pending_cues.push(BlindSpotCue::Footstep {
                        enemy_id,
                        sector,
                        approaching_fast: true,
                    });
                }
                pause_reason = Some(DecisionPoint::BlindSpotAudioCue { enemy_id });
            }
        }
    }

    pause_reason
}

/// Moves enemy `idx` toward `player_pos` by up to `step_m` while colliding with the player and
/// all other enemies (including neutralized ones).
fn move_enemy_toward_player(enemies: &mut [Enemy], idx: usize, player_pos: Vec2, step_m: f32) {
    let start = enemies[idx].pos;
    let desired =
        start.move_toward_min_dist(player_pos, step_m, ENEMY_MIN_APPROACH_DISTANCE_M);
    let mut obstacles: Vec<Vec2> = enemies
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, e)| e.pos)
        .collect();
    obstacles.push(player_pos);
    enemies[idx].pos = move_with_collision(start, desired, &obstacles, MIN_COMBAT_DISTANCE_M);
}

/// Deterministic close-combat decision:
/// - `<= 0.5m`: attack (`Telegraph`), defend (`Guard`), or grapple (`Grapple`).
/// - `<= 1.0m`: attack (`Telegraph`) or defend (`Guard`).
fn choose_close_combat_state(enemy_id: EntityId, tick: Tick, dist: f32) -> EnemyState {
    let selector = (tick + u64::from(enemy_id)) % 3;
    if dist <= GRAPPLE_RANGE_M {
        match selector {
            0 => EnemyState::Telegraph { remaining_ticks: 4 },
            1 => EnemyState::Guard { remaining_ticks: 4 },
            _ => EnemyState::Grapple { remaining_ticks: 4 },
        }
    } else if (tick + u64::from(enemy_id)) % 2 == 0 {
        EnemyState::Telegraph { remaining_ticks: 4 }
    } else {
        EnemyState::Guard { remaining_ticks: 4 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_commands_never_empty_after_decision_pause() {
        let mut world = SimulationWorld::default_1v3_scenario();
        for _ in 0..10 {
            if world.outcome != GameOutcome::Ongoing {
                break;
            }
            let cmds = world.available_commands();
            assert!(!cmds.is_empty(), "commands must not be empty at tick {}", world.tick);
            assert!(
                !cmds.iter().any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)),
                "decision pause must not depend on Wait/Continue, got {cmds:?}"
            );
            world.apply_command(cmds[0].clone());
            let res = world.run_until_decision(40);
            if res.paused_at.is_some() && res.outcome == GameOutcome::Ongoing {
                let paused_cmds = world.available_commands();
                assert!(!paused_cmds.is_empty());
                assert!(
                    !paused_cmds
                        .iter()
                        .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)),
                    "paused decision point at tick {} offered turn-based Wait/Continue: {paused_cmds:?}",
                    world.tick
                );
            }
        }
        assert!(world.is_healthy());
    }

    #[test]
    fn min_separation_prevents_zero_distance() {
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let enemy = crate::state::Enemy::new(1, "Overlap", Vec2::ZERO, 80, EnemyRole::Engager);
        let world = SimulationWorld::new(player, vec![enemy]);
        assert!(world.player.pos.distance(world.enemies[0].pos) >= MIN_COMBAT_DISTANCE_M);
    }

    #[test]
    fn enemy_within_1m_attacks_or_guards() {
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let enemy = crate::state::Enemy::new(1, "Close", Vec2::new(0.95, 0.0), 80, EnemyRole::Circler);
        let mut world = SimulationWorld::new(player, vec![enemy]);
        world.step_tick();
        assert!(matches!(
            world.enemies[0].state,
            EnemyState::Telegraph { .. } | EnemyState::Guard { .. }
        ));
    }

    #[test]
    fn grapple_unlocked_only_within_grapple_range() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let far_enemy = crate::state::Enemy::new(
            1,
            "Far",
            Vec2::new(GRAPPLE_RANGE_M + 0.10, 0.0),
            80,
            EnemyRole::Engager,
        );
        let world_far = SimulationWorld::new(player.clone(), vec![far_enemy]);
        assert!(!world_far
            .available_commands()
            .iter()
            .any(|c| matches!(c, PlayerCommand::Grapple { .. })));

        let close_enemy = crate::state::Enemy::new(
            1,
            "Close",
            Vec2::new((MIN_COMBAT_DISTANCE_M + GRAPPLE_RANGE_M) * 0.5, 0.0),
            80,
            EnemyRole::Engager,
        );
        let world_close = SimulationWorld::new(player, vec![close_enemy]);
        assert!(world_close
            .available_commands()
            .iter()
            .any(|c| matches!(c, PlayerCommand::Grapple { target_id: 1 })));
    }

    #[test]
    fn strike_feint_and_approach_filtered_by_distance() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);

        // > 1.5m: Approach included, Strike / Feint / Grapple excluded.
        let far_enemy = crate::state::Enemy::new(1, "Far", Vec2::new(1.8, 0.0), 80, EnemyRole::Engager);
        let world_far = SimulationWorld::new(player.clone(), vec![far_enemy]);
        let far_cmds = world_far.available_commands();
        assert!(far_cmds.contains(&PlayerCommand::Approach { target_id: 1 }));
        assert!(!far_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Strike { .. } | PlayerCommand::Feint { .. })));
        assert!(!far_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Grapple { .. })));

        // (0.5m, 1.5m]: Approach, Strike (High/Mid/Low), and Feint included; Grapple excluded.
        let melee_enemy = crate::state::Enemy::new(1, "Melee", Vec2::new(1.5, 0.0), 80, EnemyRole::Engager);
        let world_melee = SimulationWorld::new(player.clone(), vec![melee_enemy]);
        let melee_cmds = world_melee.available_commands();
        assert!(melee_cmds.contains(&PlayerCommand::Approach { target_id: 1 }));
        assert!(melee_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        }));
        assert!(melee_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::Mid,
        }));
        assert!(melee_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::Low,
        }));
        assert!(melee_cmds.contains(&PlayerCommand::Feint { target_id: 1 }));
        assert!(!melee_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Grapple { .. })));

        // <= STRIKE_APPROACH_DISTANCE_M (e.g. 0.70m <= GRAPPLE_RANGE_M): already in strike/clinch range,
        // so Approach is excluded while Strike, Feint, and Grapple are included.
        let clinch_enemy = crate::state::Enemy::new(1, "Clinch", Vec2::new(0.70, 0.0), 80, EnemyRole::Engager);
        let world_clinch = SimulationWorld::new(player.clone(), vec![clinch_enemy]);
        let clinch_cmds = world_clinch.available_commands();
        assert!(!clinch_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Approach { .. })));
        assert!(clinch_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        }));
        assert!(clinch_cmds.contains(&PlayerCommand::Feint { target_id: 1 }));
        assert!(clinch_cmds.contains(&PlayerCommand::Grapple { target_id: 1 }));

        // At strike approach standoff (1.30m): Approach excluded, all standard Strikes & GroinKick unlocked.
        let strike_standoff_enemy = crate::state::Enemy::new(
            1,
            "StrikeStandoff",
            Vec2::new(STRIKE_APPROACH_DISTANCE_M, 0.0),
            80,
            EnemyRole::Circler,
        );
        let world_standoff = SimulationWorld::new(player.clone(), vec![strike_standoff_enemy]);
        let standoff_cmds = world_standoff.available_commands();
        assert!(!standoff_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Approach { .. })));
        assert!(standoff_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        }));
        assert!(standoff_cmds.contains(&PlayerCommand::KravStrike {
            target_id: 1,
            technique: StrikeTechnique::GroinKick,
        }));

        // Verify Approach stops cleanly at STRIKE_APPROACH_DISTANCE_M (1.30m) instead of over-closing to 0.60m.
        let stationary_target =
            crate::state::Enemy::new(1, "Stationary", Vec2::new(2.10, 0.0), 80, EnemyRole::Circler);
        let mut world_approach = SimulationWorld::new(player.clone(), vec![stationary_target]);
        world_approach.apply_command(PlayerCommand::Approach { target_id: 1 });
        world_approach.run_until_decision(10);
        let final_dist = world_approach.player.pos.distance(world_approach.enemies[0].pos);
        assert!(
            (final_dist - STRIKE_APPROACH_DISTANCE_M).abs() < 1e-3,
            "Approach must stop at strikeable distance ({STRIKE_APPROACH_DISTANCE_M:.2}m), got {final_dist:.3}m"
        );
        assert_eq!(world_approach.player.state, PlayerState::Observe);
        assert!(!world_approach
            .available_commands()
            .iter()
            .any(|c| matches!(c, PlayerCommand::Approach { .. })));

        // At minimum separation (0.60m <= MIN_COMBAT_DISTANCE_M + 0.05): Approach excluded.
        let min_sep_enemy = crate::state::Enemy::new(
            1,
            "MinSep",
            Vec2::new(MIN_COMBAT_DISTANCE_M, 0.0),
            80,
            EnemyRole::Engager,
        );
        let world_min_sep = SimulationWorld::new(player, vec![min_sep_enemy]);
        let min_sep_cmds = world_min_sep.available_commands();
        assert!(!min_sep_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Approach { .. })));
        assert!(min_sep_cmds.contains(&PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::Mid,
        }));
        assert!(min_sep_cmds.contains(&PlayerCommand::Grapple { target_id: 1 }));
    }

    #[test]
    fn defense_commands_filtered_by_threat_distance_in_observe() {
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);

        // All active enemies > 2.0m (and one neutralized enemy close by): defense commands excluded.
        let far_enemy = crate::state::Enemy::new(1, "Far", Vec2::new(2.5, 0.0), 80, EnemyRole::Engager);
        let mut neutralized_close =
            crate::state::Enemy::new(2, "Down", Vec2::new(0.8, 0.0), 0, EnemyRole::Circler);
        neutralized_close.state = EnemyState::Neutralized;
        let world_far = SimulationWorld::new(player.clone(), vec![far_enemy, neutralized_close]);
        let far_cmds = world_far.available_commands();
        assert!(!far_cmds.is_empty());
        assert!(!far_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::GuardCounter | PlayerCommand::ParrySlip { .. })));

        // An active enemy within threat range (<= 2.0m): defense commands included.
        let threat_enemy = crate::state::Enemy::new(1, "Threat", Vec2::new(2.0, 0.0), 80, EnemyRole::Engager);
        let world_threat = SimulationWorld::new(player, vec![threat_enemy]);
        let threat_cmds = world_threat.available_commands();
        assert!(threat_cmds.contains(&PlayerCommand::GuardCounter));
        assert!(threat_cmds.contains(&PlayerCommand::ParrySlip {
            dir: Direction::Left,
        }));
        assert!(threat_cmds.contains(&PlayerCommand::ParrySlip {
            dir: Direction::Right,
        }));
    }

    #[test]
    fn krav_strike_techniques_gated_by_distance() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);

        let check = |dist: f32, expected: &[StrikeTechnique]| {
            let enemy = crate::state::Enemy::new(1, "Range", Vec2::new(dist, 0.0), 80, EnemyRole::Engager);
            let world = SimulationWorld::new(player.clone(), vec![enemy]);
            let cmds = world.available_commands();
            for tech in StrikeTechnique::ALL {
                let present = cmds.contains(&PlayerCommand::KravStrike {
                    target_id: 1,
                    technique: tech,
                });
                assert_eq!(
                    present,
                    expected.contains(&tech),
                    "at dist={dist:.2}m expected {tech:?} present={}",
                    expected.contains(&tech)
                );
            }
        };

        check(1.65, &[]);
        check(1.60, &[StrikeTechnique::PushKick]);
        check(1.50, &[StrikeTechnique::PushKick, StrikeTechnique::PalmHeel]);
        check(
            1.40,
            &[
                StrikeTechnique::PushKick,
                StrikeTechnique::PalmHeel,
                StrikeTechnique::GroinKick,
            ],
        );
        check(0.90, &StrikeTechnique::ALL);
    }

    #[test]
    fn push_kick_knocks_enemy_back_clamps_bounds_and_triggers_body_block() {
        use crate::combat::{resolve_player_krav_strike, ARENA_HALF_EXTENT_M};

        // Normal hit pushes enemy 0.80m away along player->enemy vector
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut enemy = crate::state::Enemy::new(1, "Target", Vec2::new(1.0, 0.0), 80, EnemyRole::Engager);
        enemy.state = EnemyState::Recover { remaining_ticks: 4 };
        let res = resolve_player_krav_strike(&player, &mut enemy, StrikeTechnique::PushKick, false);
        assert_eq!(
            res,
            StrikeResolution::Hit {
                damage: 18,
                stagger_ticks: 20,
            }
        );
        assert_eq!(enemy.hp, 62);
        assert!(matches!(
            enemy.state,
            EnemyState::Stagger {
                reaction: HitReactionKind::Knockback,
                ..
            }
        ));
        assert!(
            (player.pos.distance(enemy.pos) - 1.80).abs() < 1e-4,
            "PushKick must push enemy from 1.0m to 1.80m, got {:.4}m",
            player.pos.distance(enemy.pos)
        );

        // Arena bounds clamping: enemy near +X edge cannot exceed ARENA_HALF_EXTENT_M
        let edge_player = crate::state::Player::new(Vec2::new(ARENA_HALF_EXTENT_M - 1.0, 0.0), 0.0, 100);
        let mut edge_enemy = crate::state::Enemy::new(
            2,
            "Edge",
            Vec2::new(ARENA_HALF_EXTENT_M - 0.2, 0.0),
            80,
            EnemyRole::Engager,
        );
        edge_enemy.state = EnemyState::Recover { remaining_ticks: 3 };
        resolve_player_krav_strike(&edge_player, &mut edge_enemy, StrikeTechnique::PushKick, false);
        assert!(
            edge_enemy.pos.x <= ARENA_HALF_EXTENT_M + 1e-5,
            "knockback must respect arena bounds, got x={}",
            edge_enemy.pos.x
        );

        // Body Block triggered when PushKick pushes enemy #1 toward enemy #2;
        // #1 stops before overlapping #2 (2.2 - MIN_COMBAT_DISTANCE_M = 1.60m) and blocks #2's line of sight.
        let mut front = crate::state::Enemy::new(1, "Front", Vec2::new(1.0, 0.0), 80, EnemyRole::Engager);
        front.state = EnemyState::Recover { remaining_ticks: 5 };
        let rear = crate::state::Enemy::new(2, "Rear", Vec2::new(2.2, 0.0), 80, EnemyRole::Circler);
        let mut world = SimulationWorld::new(player, vec![front, rear]);
        world.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(
            (world.enemies[0].pos.x - (2.2 - MIN_COMBAT_DISTANCE_M)).abs() < 1e-4,
            "expected PushKick to stop at {:.2}m before rear enemy, got {:.4}m",
            2.2 - MIN_COMBAT_DISTANCE_M,
            world.enemies[0].pos.x
        );
        assert_eq!(world.enemies[1].state, EnemyState::Blocked);
        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerKravStrikeResolved {
                target_id: 1,
                technique: StrikeTechnique::PushKick,
                ..
            }
        )));
    }

    #[test]
    fn palm_heel_elbow_and_groin_kick_specs_and_guard_penetration() {
        use crate::combat::resolve_player_krav_strike;

        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);

        // PalmHeel: 26 dmg, 22t stagger, SnapBack, 0.0m knockback
        let mut palm_target = crate::state::Enemy::new(1, "Palm", Vec2::new(1.5, 0.0), 80, EnemyRole::Engager);
        palm_target.state = EnemyState::Recover { remaining_ticks: 3 };
        let palm_res = resolve_player_krav_strike(&player, &mut palm_target, StrikeTechnique::PalmHeel, false);
        assert_eq!(
            palm_res,
            StrikeResolution::Hit {
                damage: 26,
                stagger_ticks: 22,
            }
        );
        assert_eq!(palm_target.hp, 54);
        assert!(matches!(
            palm_target.state,
            EnemyState::Stagger {
                reaction: HitReactionKind::SnapBack,
                ..
            }
        ));
        assert!((palm_target.pos.x - 1.5).abs() < 1e-5);

        // Elbow: close-range only (0.9m), 32 dmg, 24t stagger, SnapBack
        let mut far_elbow = crate::state::Enemy::new(2, "FarElbow", Vec2::new(1.1, 0.0), 80, EnemyRole::Engager);
        far_elbow.state = EnemyState::Recover { remaining_ticks: 3 };
        assert_eq!(
            resolve_player_krav_strike(&player, &mut far_elbow, StrikeTechnique::Elbow, false),
            StrikeResolution::OutOfRange
        );
        let mut close_elbow = crate::state::Enemy::new(2, "CloseElbow", Vec2::new(0.85, 0.0), 80, EnemyRole::Engager);
        close_elbow.state = EnemyState::Recover { remaining_ticks: 3 };
        let elbow_res = resolve_player_krav_strike(&player, &mut close_elbow, StrikeTechnique::Elbow, false);
        assert_eq!(
            elbow_res,
            StrikeResolution::Hit {
                damage: 32,
                stagger_ticks: 24,
            }
        );
        assert_eq!(close_elbow.hp, 48);
        assert!(matches!(
            close_elbow.state,
            EnemyState::Stagger {
                reaction: HitReactionKind::SnapBack,
                ..
            }
        ));

        // GroinKick: 50% guard stagger penetration (GuardFlinch if guarded, GroinClutch if unguarded)
        let mut guarded = crate::state::Enemy::new(3, "Guarded", Vec2::new(1.2, 0.0), 80, EnemyRole::Engager);
        guarded.state = EnemyState::Guard { remaining_ticks: 5 };
        let guard_res = resolve_player_krav_strike(&player, &mut guarded, StrikeTechnique::GroinKick, false);
        assert_eq!(
            guard_res,
            StrikeResolution::Guarded {
                penetrated_stagger: 14,
            }
        );
        assert_eq!(guarded.hp, 80);
        assert_eq!(
            guarded.state,
            EnemyState::Stagger {
                remaining_ticks: 14,
                reaction: HitReactionKind::GuardFlinch,
            }
        );

        let mut open = crate::state::Enemy::new(4, "Open", Vec2::new(1.2, 0.0), 80, EnemyRole::Engager);
        open.state = EnemyState::Recover { remaining_ticks: 4 };
        let open_res = resolve_player_krav_strike(&player, &mut open, StrikeTechnique::GroinKick, false);
        assert_eq!(
            open_res,
            StrikeResolution::Hit {
                damage: 24,
                stagger_ticks: 28,
            }
        );
        assert_eq!(open.hp, 56);
        assert_eq!(
            open.state,
            EnemyState::Stagger {
                remaining_ticks: 28,
                reaction: HitReactionKind::GroinClutch,
            }
        );
    }

    #[test]
    fn select_target_aligns_look_angle_to_zero_relative_bearing() {
        use crate::fov::relative_bearing_deg;

        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let e1 = crate::state::Enemy::new(1, "Alpha", Vec2::new(2.0, 0.0), 80, EnemyRole::Engager);
        let e2 = crate::state::Enemy::new(2, "Bravo", Vec2::new(1.5, 1.5), 80, EnemyRole::Flanker);
        let mut dead = crate::state::Enemy::new(3, "Down", Vec2::new(0.0, -2.0), 0, EnemyRole::Circler);
        dead.state = EnemyState::Neutralized;
        let mut world = SimulationWorld::new(player, vec![e1, e2, dead]);

        // Selecting active enemy #2 at (1.5, 1.5) sets look_angle_deg to +45° (0° relative bearing).
        world.apply_command(PlayerCommand::SelectTarget { target_id: 2 });
        assert_eq!(world.player.target_id, Some(2));
        let bearing = relative_bearing_deg(
            world.player.pos,
            world.player.look_angle_deg,
            world.enemies[1].pos,
        );
        assert!(
            bearing.abs() < 1e-4,
            "SelectTarget must align relative bearing to 0°, got {bearing:.5}°"
        );
        assert!((world.player.look_angle_deg - 45.0).abs() < 1e-4);

        // Selecting an inactive enemy must not alter look_angle_deg.
        let prev_angle = world.player.look_angle_deg;
        world.apply_command(PlayerCommand::SelectTarget { target_id: 3 });
        assert!((world.player.look_angle_deg - prev_angle).abs() < 1e-5);
    }

    #[test]
    fn parry_slip_does_not_pass_through_enemy() {
        // Player looks along +X (0 deg); ParrySlip Left moves toward +Y (1.2m).
        // An enemy standing directly at (0.0, 0.7) blocks the slip path.
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let blocker = crate::state::Enemy::new(1, "Blocker", Vec2::new(0.0, 0.7), 80, EnemyRole::Circler);
        let mut world = SimulationWorld::new(player, vec![blocker]);
        world.apply_command(PlayerCommand::ParrySlip {
            dir: Direction::Left,
        });
        world.run_until_decision(10);

        // Player must NOT jump past y = 0.7 to y = 1.2; must stop before blocker (y <= 0.7 - MIN_COMBAT_DISTANCE_M).
        assert!(
            world.player.pos.y <= 0.7 - MIN_COMBAT_DISTANCE_M + 1e-3,
            "ParrySlip tunneled past enemy: player.pos = {:?}",
            world.player.pos
        );
        assert!(
            world.player.pos.distance(world.enemies[0].pos) >= MIN_COMBAT_DISTANCE_M - 1e-3
        );
    }

    #[test]
    fn disengage_does_not_pass_through_neutralized_enemy_behind() {
        // Player looks along +X (0 deg); Disengage moves -X by 1.0m.
        // A neutralized enemy lying at (-0.7, 0.0) must still block the player.
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut fallen =
            crate::state::Enemy::new(1, "Fallen", Vec2::new(-0.7, 0.0), 80, EnemyRole::Circler);
        fallen.hp = 0;
        fallen.state = EnemyState::Neutralized;
        let mut world = SimulationWorld::new(player, vec![fallen]);
        world.apply_command(PlayerCommand::Disengage);

        assert!(
            world.player.pos.x >= -0.7 + MIN_COMBAT_DISTANCE_M - 1e-3,
            "Disengage passed through fallen enemy: player.pos = {:?}",
            world.player.pos
        );
        // Fallen enemy must remain stationary
        assert!((world.enemies[0].pos.x - (-0.7)).abs() < 1e-5);
        assert!(world.is_healthy());
    }

    #[test]
    fn approach_blocked_by_intervening_or_neutralized_enemy() {
        // Player at (0,0) targets #2 at (2.0, 0.0), while #1 (neutralized) lies directly in the path at (0.8, 0.0).
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(2);
        let mut fallen =
            crate::state::Enemy::new(1, "Fallen", Vec2::new(0.8, 0.0), 80, EnemyRole::Circler);
        fallen.hp = 0;
        fallen.state = EnemyState::Neutralized;
        let target = crate::state::Enemy::new(2, "Target", Vec2::new(2.0, 0.0), 80, EnemyRole::Circler);
        let mut world = SimulationWorld::new(player, vec![fallen, target]);

        for _ in 0..5 {
            world.apply_command(PlayerCommand::Approach { target_id: 2 });
            world.run_until_decision(10);
        }

        assert!(
            world.player.pos.x <= 0.8 - MIN_COMBAT_DISTANCE_M + 1e-3,
            "Approach tunneled through fallen enemy: player.pos = {:?}",
            world.player.pos
        );
        assert!(world.is_healthy());
    }

    #[test]
    fn enemies_do_not_overlap_each_other_during_movement() {
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let e1 = crate::state::Enemy::new(1, "E1", Vec2::new(1.5, 0.0), 80, EnemyRole::Engager);
        let e2 = crate::state::Enemy::new(2, "E2", Vec2::new(1.5, 0.1), 80, EnemyRole::Flanker);
        let mut world = SimulationWorld::new(player, vec![e1, e2]);
        assert!(world.enemies[0].pos.distance(world.enemies[1].pos) >= MIN_COMBAT_DISTANCE_M - 1e-4);

        for _ in 0..10 {
            world.step_tick();
            assert!(
                world.enemies[0].pos.distance(world.enemies[1].pos)
                    >= MIN_COMBAT_DISTANCE_M - 1e-4
            );
            for enemy in &world.enemies {
                assert!(world.player.pos.distance(enemy.pos) >= MIN_COMBAT_DISTANCE_M - 1e-4);
            }
        }
        assert!(world.is_healthy());
    }

    #[test]
    fn simulated_1v1_1v2_1v3_combat_validates_grapple_unlock_and_zero_pass_through() {
        for enemy_count in [1, 2, 3] {
            for clinch_first in [false, true] {
                let mut world = SimulationWorld::preset_scenario(enemy_count);
                let mut grapple_seen = false;
                let mut grapple_used = false;
                let mut steps = 0;

                while world.outcome == GameOutcome::Ongoing && steps < 180 {
                    steps += 1;
                    let cmds = world.available_commands();
                    assert!(!cmds.is_empty());

                    let chosen = if clinch_first {
                        // Clinch-focused fighter: Grapple > Approach > GuardCounter (while enemy advances into clinch) > KravStrike > Strike
                        let enemy_advancing_outside_clinch = world.enemies.iter().any(|e| {
                            e.is_active()
                                && matches!(e.state, EnemyState::Advance { .. })
                                && world.player.pos.distance(e.pos) > GRAPPLE_RANGE_M
                        });
                        cmds.iter()
                            .find(|c| matches!(c, PlayerCommand::Grapple { .. }))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::Approach { .. })))
                            .or_else(|| {
                                if enemy_advancing_outside_clinch {
                                    cmds.iter().find(|c| matches!(c, PlayerCommand::GuardCounter))
                                } else {
                                    None
                                }
                            })
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::KravStrike { .. })))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::Strike { .. })))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::GuardCounter)))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::SelectTarget { .. })))
                            .unwrap_or(&cmds[0])
                            .clone()
                    } else {
                        // Strike-focused fighter: Grapple > KravStrike > Strike > Approach > GuardCounter
                        cmds.iter()
                            .find(|c| matches!(c, PlayerCommand::Grapple { .. }))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::KravStrike { .. })))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::Strike { .. })))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::Approach { .. })))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::GuardCounter)))
                            .or_else(|| cmds.iter().find(|c| matches!(c, PlayerCommand::SelectTarget { .. })))
                            .unwrap_or(&cmds[0])
                            .clone()
                    };

                    if cmds.iter().any(|c| matches!(c, PlayerCommand::Grapple { .. })) {
                        grapple_seen = true;
                    }
                    if matches!(chosen, PlayerCommand::Grapple { .. }) {
                        grapple_used = true;
                    }

                    world.apply_command(chosen);
                    world.run_until_decision(20);

                    // Invariant: no pass-through / overlap with ANY enemy (active or neutralized)
                    for enemy in &world.enemies {
                        let d = world.player.pos.distance(enemy.pos);
                        assert!(
                            d >= MIN_COMBAT_DISTANCE_M - 1e-4,
                            "1v{enemy_count} step {steps}: player-enemy #{} distance {d:.3} < {MIN_COMBAT_DISTANCE_M}",
                            enemy.id
                        );
                    }
                    for i in 0..world.enemies.len() {
                        for j in (i + 1)..world.enemies.len() {
                            let d = world.enemies[i].pos.distance(world.enemies[j].pos);
                            assert!(
                                d >= MIN_COMBAT_DISTANCE_M - 1e-4,
                                "1v{enemy_count} step {steps}: enemy-enemy distance {d:.3} < {MIN_COMBAT_DISTANCE_M}"
                            );
                        }
                    }
                }

                assert!(
                    world.is_healthy(),
                    "1v{enemy_count} (clinch_first={clinch_first}) produced anomalies: {:?}",
                    world.anomalies()
                );
                eprintln!(
                    "[SIM 1v{enemy_count} clinch={clinch_first}] steps={steps}, outcome={:?}, grapple_seen={grapple_seen}, grapple_used={grapple_used}, player_hp={}",
                    world.outcome, world.player.hp
                );
                if clinch_first && enemy_count == 1 {
                    assert!(grapple_seen, "1v1 clinch_first must unlock Grapple");
                    assert!(grapple_used, "1v1 clinch_first must execute Grapple");
                }
            }
        }
    }

    #[test]
    fn action_reaction_strength_ratio_scales_impulse_velocity_and_replay_impact() {
        use crate::combat::{resolve_player_krav_strike, resolve_player_strike};

        // Weak player vs strong enemy vs strong player vs weak enemy
        let mut weak_player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        weak_player.stats.strength = 40;
        let mut strong_enemy =
            crate::state::Enemy::new(1, "Heavy", Vec2::new(1.2, 0.0), 100, EnemyRole::Engager);
        strong_enemy.stats.strength = 90;
        strong_enemy.state = EnemyState::Recover { remaining_ticks: 4 };
        resolve_player_krav_strike(&weak_player, &mut strong_enemy, StrikeTechnique::PushKick, false);
        let weak_impact = strong_enemy.last_impact.expect("weak hit records impact");

        let mut strong_player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        strong_player.stats.strength = 95;
        let mut light_enemy =
            crate::state::Enemy::new(2, "Light", Vec2::new(1.2, 0.0), 100, EnemyRole::Flanker);
        light_enemy.stats.strength = 50;
        light_enemy.state = EnemyState::Recover { remaining_ticks: 4 };
        resolve_player_krav_strike(&strong_player, &mut light_enemy, StrikeTechnique::PushKick, false);
        let strong_impact = light_enemy.last_impact.expect("strong hit records impact");

        assert!(
            strong_impact.impulse > weak_impact.impulse * 2.0,
            "Stronger attacker must deliver substantially greater impulse: strong={} vs weak={}",
            strong_impact.impulse,
            weak_impact.impulse
        );
        assert!(
            light_enemy.vel.x > strong_enemy.vel.x * 2.0,
            "Stronger attacker must impart proportionally higher initial enemy velocity"
        );
        // Verify clamping to [0.65, 1.55] * base(0.34)
        assert!((weak_impact.impulse - 0.34 * 0.65).abs() < 1e-4);
        assert!((strong_impact.impulse - 0.34 * 1.55).abs() < 1e-4);

        // CounterHit / after_feint apply 1.25x impulse multiplier
        let mut normal_e =
            crate::state::Enemy::new(3, "Normal", Vec2::new(1.0, 0.0), 100, EnemyRole::Circler);
        normal_e.state = EnemyState::Recover { remaining_ticks: 4 };
        resolve_player_strike(&strong_player, &mut normal_e, StrikeZone::High, false);
        let normal_imp = normal_e.last_impact.unwrap();

        let mut counter_e =
            crate::state::Enemy::new(4, "Counter", Vec2::new(1.0, 0.0), 100, EnemyRole::Circler);
        counter_e.state = EnemyState::Telegraph { remaining_ticks: 4 };
        resolve_player_strike(&strong_player, &mut counter_e, StrikeZone::High, false);
        let counter_imp = counter_e.last_impact.unwrap();
        assert!(
            (counter_imp.impulse - normal_imp.impulse * 1.25).abs() < 1e-4,
            "CounterHit must scale impulse by 1.25x"
        );
        assert!((normal_imp.height_factor - 1.0).abs() < 1e-5);

        // Off-axis and Elbow vs High combo produce opposite / distinct lateral torque
        let mut elbow_e =
            crate::state::Enemy::new(5, "ElbowTarget", Vec2::new(0.8, 0.0), 100, EnemyRole::Circler);
        elbow_e.state = EnemyState::Recover { remaining_ticks: 4 };
        resolve_player_krav_strike(&strong_player, &mut elbow_e, StrikeTechnique::Elbow, false);
        let elbow_imp = elbow_e.last_impact.unwrap();
        assert!(
            elbow_imp.lateral_torque > 0.5 && normal_imp.lateral_torque < -0.2,
            "Elbow ({}) and left-hook combo ({}) should have distinct opposite lateral torque",
            elbow_imp.lateral_torque,
            normal_imp.lateral_torque
        );

        // Replay snapshot preserves last_impact
        let mut world = SimulationWorld::new(strong_player, vec![elbow_e]);
        world.step_tick();
        let recorded = world.replay.frames().last().unwrap().enemies[0].last_impact;
        assert_eq!(recorded, Some(elbow_imp));
    }

    #[test]
    fn push_kick_applies_action_reaction_recoil_to_player_respecting_obstacles_and_walls() {
        use crate::combat::ARENA_HALF_EXTENT_M;

        // 1. Open space: PushKick along +X pushes player backward along -X
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut target =
            crate::state::Enemy::new(1, "Target", Vec2::new(1.2, 0.0), 100, EnemyRole::Engager);
        target.state = EnemyState::Recover { remaining_ticks: 5 };
        let mut world = SimulationWorld::new(player, vec![target]);

        world.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(
            world.player.pos.x < -0.02,
            "PushKick must recoil attacker backward along -X, got {:?}",
            world.player.pos
        );
        assert!(world.is_healthy());

        // 2. Enemy directly behind player blocks player recoil without overlap
        let player2 = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut front =
            crate::state::Enemy::new(1, "Front", Vec2::new(1.2, 0.0), 100, EnemyRole::Engager);
        front.state = EnemyState::Recover { remaining_ticks: 5 };
        let rear = crate::state::Enemy::new(
            2,
            "RearWall",
            Vec2::new(-MIN_COMBAT_DISTANCE_M, 0.0),
            100,
            EnemyRole::Circler,
        );
        let mut world2 = SimulationWorld::new(player2, vec![front, rear]);
        world2.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(
            world2.player.pos.distance(world2.enemies[1].pos) >= MIN_COMBAT_DISTANCE_M - 1e-4,
            "Player recoil must never overlap enemy behind: player={:?}, rear={:?}",
            world2.player.pos,
            world2.enemies[1].pos
        );
        assert!(world2.is_healthy());

        // 3. Back against -X arena wall clamps player recoil strictly inside bounds
        let wall_player =
            crate::state::Player::new(Vec2::new(-ARENA_HALF_EXTENT_M, 0.0), 0.0, 100);
        let mut wall_target = crate::state::Enemy::new(
            1,
            "WallTarget",
            Vec2::new(-ARENA_HALF_EXTENT_M + 1.2, 0.0),
            100,
            EnemyRole::Engager,
        );
        wall_target.state = EnemyState::Recover { remaining_ticks: 5 };
        let mut world3 = SimulationWorld::new(wall_player, vec![wall_target]);
        world3.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(
            world3.player.pos.x >= -ARENA_HALF_EXTENT_M - 1e-5,
            "Player recoil must respect arena wall bounds, got {:?}",
            world3.player.pos
        );
        assert!(world3.is_healthy());
    }

    #[test]
    fn enemy_knockback_velocity_damps_smoothly_and_respects_arena_and_enemy_collision() {
        use crate::combat::ARENA_HALF_EXTENT_M;

        // 1. Open-floor velocity integration and friction damping to zero
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut enemy =
            crate::state::Enemy::new(1, "Slider", Vec2::new(1.5, 0.0), 100, EnemyRole::Circler);
        enemy.state = EnemyState::Stagger {
            remaining_ticks: 15,
            reaction: HitReactionKind::Knockback,
        };
        enemy.vel = Vec2::new(0.35, 0.0);
        let mut world = SimulationWorld::new(player, vec![enemy]);

        let start_x = world.enemies[0].pos.x;
        let mut prev_speed = world.enemies[0].vel.length();
        for _ in 0..10 {
            world.step_tick();
            let cur_speed = world.enemies[0].vel.length();
            assert!(
                cur_speed <= prev_speed + 1e-5,
                "Velocity must monotonically damp: prev={prev_speed}, cur={cur_speed}"
            );
            prev_speed = cur_speed;
        }
        assert!(
            world.enemies[0].pos.x > start_x + 0.50,
            "Enemy should slide forward along initial momentum before stopping"
        );
        assert_eq!(
            world.enemies[0].vel,
            Vec2::ZERO,
            "Enemy velocity should damp cleanly to zero below stop epsilon"
        );

        // 2. Velocity stops cleanly against arena wall and another enemy without overlap
        let player2 = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut pusher = crate::state::Enemy::new(
            1,
            "Pushed",
            Vec2::new(1.2, 0.0),
            100,
            EnemyRole::Circler,
        );
        pusher.state = EnemyState::Stagger {
            remaining_ticks: 10,
            reaction: HitReactionKind::Knockback,
        };
        pusher.vel = Vec2::new(0.80, 0.0);
        let mut blocker = crate::state::Enemy::new(
            2,
            "Blocker",
            Vec2::new(2.0, 0.0),
            100,
            EnemyRole::Circler,
        );
        blocker.state = EnemyState::Stagger {
            remaining_ticks: 10,
            reaction: HitReactionKind::GuardFlinch,
        };
        let mut wall_runner = crate::state::Enemy::new(
            3,
            "WallRunner",
            Vec2::new(ARENA_HALF_EXTENT_M - 0.15, 2.0),
            100,
            EnemyRole::Circler,
        );
        wall_runner.state = EnemyState::Stagger {
            remaining_ticks: 10,
            reaction: HitReactionKind::Knockback,
        };
        wall_runner.vel = Vec2::new(0.60, 0.0);

        let mut world2 = SimulationWorld::new(player2, vec![pusher, blocker, wall_runner]);
        for _ in 0..5 {
            world2.step_tick();
            assert!(
                world2.enemies[0].pos.distance(world2.enemies[1].pos) >= MIN_COMBAT_DISTANCE_M - 1e-4,
                "Sliding enemy must not overlap blocking enemy"
            );
            assert!(
                world2.enemies[2].pos.x <= ARENA_HALF_EXTENT_M + 1e-5,
                "Sliding enemy must stay inside arena half-extent"
            );
        }
        assert!(world2.is_healthy());
    }

    #[test]
    fn far_range_runs_continuously_and_interrupts_on_exact_melee_entry_tick() {
        // Case 1: Engager at 2.25m (> MELEE_RANGE_M = 1.5m)
        // Tick 1: Stalk -> Advance (2.25m) -> no pause
        // Tick 2: Advance -> 2.00m -> no pause
        // Tick 3: Advance -> 1.75m -> no pause
        // Tick 4: Advance -> 1.50m <= MELEE_RANGE_M -> exact interrupt tick!
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let engager =
            crate::state::Enemy::new(1, "Engager", Vec2::new(2.25, 0.0), 80, EnemyRole::Engager);
        let mut world = SimulationWorld::new(player.clone(), vec![engager]);

        for expected_tick in 1..=3 {
            let res = world.step_tick();
            assert_eq!(res.tick, expected_tick);
            assert_eq!(
                res.paused_at, None,
                "tick {expected_tick}: must not pause while enemy is outside MELEE_RANGE_M (dist={:.2}m)",
                world.player.pos.distance(world.enemies[0].pos)
            );
            assert!(world.player.pos.distance(world.enemies[0].pos) > MELEE_RANGE_M);
        }

        let entry_res = world.step_tick();
        assert_eq!(entry_res.tick, 4);
        assert!(world.player.pos.distance(world.enemies[0].pos) <= MELEE_RANGE_M + 1e-5);
        assert_eq!(
            entry_res.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 }),
            "must pause on the exact tick enemy enters MELEE_RANGE_M"
        );
        let cmds = world.available_commands();
        assert!(!cmds.is_empty());
        assert!(!cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)));
        assert!(cmds.iter().any(|c| matches!(c, PlayerCommand::Strike { .. })));
        assert!(world.is_healthy());

        // Case 2: Very far Engager at 3.50m must keep advancing past the initial 4-tick Advance window
        // without telegraphing at long range or pausing until entering MELEE_RANGE_M on tick 9.
        let far_engager =
            crate::state::Enemy::new(1, "FarEngager", Vec2::new(3.50, 0.0), 80, EnemyRole::Engager);
        let mut far_world = SimulationWorld::new(player, vec![far_engager]);
        for expected_tick in 1..=8 {
            let res = far_world.step_tick();
            assert_eq!(res.tick, expected_tick);
            assert_eq!(res.paused_at, None, "tick {expected_tick} must flow continuously");
            assert!(
                matches!(far_world.enemies[0].state, EnemyState::Advance { .. }),
                "far enemy at {:.2}m must stay in Advance rather than telegraphing empty air",
                far_world.player.pos.distance(far_world.enemies[0].pos)
            );
        }
        let far_entry = far_world.step_tick();
        assert_eq!(far_entry.tick, 9);
        assert_eq!(
            far_entry.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        assert!(far_world.is_healthy());
    }

    #[test]
    fn no_action_complete_pause_when_all_enemies_outside_melee_range() {
        // Stationary Circler at 3.0m (> MELEE_RANGE_M) -> player actions completing into Observe must NOT pause.
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let far_circler =
            crate::state::Enemy::new(1, "FarCircler", Vec2::new(3.0, 0.0), 80, EnemyRole::Circler);
        let mut world = SimulationWorld::new(player.clone(), vec![far_circler]);

        // TurnHead (3 ticks) completes into Observe with zero DecisionPoint pauses
        world.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Left,
        });
        for _ in 0..3 {
            let res = world.step_tick();
            assert_eq!(res.paused_at, None);
        }
        assert_eq!(world.player.state, PlayerState::Observe);

        // GuardCounter (6 ticks) completes into Observe with zero pauses
        world.apply_command(PlayerCommand::GuardCounter);
        let res = world.run_until_decision(6);
        assert_eq!(res.paused_at, None);
        assert_eq!(world.player.state, PlayerState::Observe);

        // ParrySlip (4 ticks) completes into Observe with zero pauses while staying > MELEE_RANGE_M
        world.apply_command(PlayerCommand::ParrySlip {
            dir: Direction::Right,
        });
        let res = world.run_until_decision(4);
        assert_eq!(res.paused_at, None);
        assert_eq!(world.player.state, PlayerState::Observe);

        // Stagger recovery completes into Observe with zero pauses when enemy is outside MELEE_RANGE_M
        world.player.state = PlayerState::Stagger {
            remaining_ticks: 2,
            blind_hits_taken: 0,
        };
        let res = world.run_until_decision(3);
        assert_eq!(res.paused_at, None);
        assert_eq!(world.player.state, PlayerState::Observe);
        assert!(world.is_healthy());

        // Contrast: when an active enemy IS inside MELEE_RANGE_M (1.2m), returning to Observe MUST interrupt
        // with InFovThreatStarted (if visible) or BlindSpotAudioCue (if out of FOV).
        let mut close_enemy =
            crate::state::Enemy::new(1, "CloseEnemy", Vec2::new(1.2, 0.0), 80, EnemyRole::Circler);
        close_enemy.state = EnemyState::Recover { remaining_ticks: 6 };
        let mut close_world = SimulationWorld::new(player, vec![close_enemy]);

        // TurnHead Left (+75°) places enemy at -75° (OutOfFov) upon returning to Observe -> BlindSpotAudioCue
        close_world.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Left,
        });
        assert_eq!(close_world.step_tick().paused_at, None);
        assert_eq!(close_world.step_tick().paused_at, None);
        let turn_done = close_world.step_tick();
        assert_eq!(close_world.player.state, PlayerState::Observe);
        assert_eq!(
            turn_done.paused_at,
            Some(DecisionPoint::BlindSpotAudioCue { enemy_id: 1 })
        );

        // TurnHead Right (-75°) faces enemy again (InFov) upon returning to Observe -> InFovThreatStarted
        close_world.enemies[0].state = EnemyState::Recover { remaining_ticks: 6 };
        close_world.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Right,
        });
        let turn_back = close_world.run_until_decision(5);
        assert_eq!(close_world.player.state, PlayerState::Observe);
        assert_eq!(
            turn_back.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        assert!(close_world.is_healthy());
    }

    #[test]
    fn blind_spot_flanker_entry_and_third_party_intercept_trigger_interrupts() {
        // Sub-case A: OutOfFov Flanker at (-1.90, 0.0) steps 0.18m/tick:
        // Tick 1 -> 1.72m (no pause), Tick 2 -> 1.54m (no pause), Tick 3 -> 1.36m <= 1.5m -> BlindSpotAudioCue!
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let flanker =
            crate::state::Enemy::new(2, "RearFlanker", Vec2::new(-1.90, 0.0), 70, EnemyRole::Flanker);
        let mut world = SimulationWorld::new(player.clone(), vec![flanker]);

        assert_eq!(world.step_tick().paused_at, None);
        assert_eq!(world.step_tick().paused_at, None);
        let entry = world.step_tick();
        assert_eq!(entry.tick, 3);
        assert!(world.player.pos.distance(world.enemies[0].pos) <= MELEE_RANGE_M);
        assert_eq!(
            entry.paused_at,
            Some(DecisionPoint::BlindSpotAudioCue { enemy_id: 2 })
        );
        assert!(!world.pending_cues.is_empty());
        assert!(world.is_healthy());

        // Sub-case B: Third-party Flanker intrudes while player is in Defense (GuardCounter) -> ThirdPartyIntercept
        let mut p2 = player;
        p2.target_id = Some(1);
        let front =
            crate::state::Enemy::new(1, "Front", Vec2::new(2.5, 0.0), 80, EnemyRole::Circler);
        let intruder =
            crate::state::Enemy::new(2, "Intruder", Vec2::new(-1.9, 0.0), 70, EnemyRole::Flanker);
        let mut intercept_world = SimulationWorld::new(p2, vec![front, intruder]);
        intercept_world.apply_command(PlayerCommand::GuardCounter);

        let intercept_res = intercept_world.step_tick();
        assert_eq!(
            intercept_res.paused_at,
            Some(DecisionPoint::ThirdPartyIntercept { intruder_id: 2 })
        );
        assert!(matches!(
            intercept_world.player.state,
            PlayerState::Engaging(EngagingState::InterceptReact { intruder_id: 2, .. })
        ));
        let intercept_cmds = intercept_world.available_commands();
        assert!(intercept_cmds.contains(&PlayerCommand::SwitchToDefend { intruder_id: 2 }));
        assert!(intercept_cmds.contains(&PlayerCommand::CommitOriginal));
        assert!(intercept_cmds.contains(&PlayerCommand::Disengage));
        assert!(!intercept_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)));
        assert!(intercept_world.is_healthy());
    }

    #[test]
    fn melee_combat_and_escape_work_without_wait_or_continue_dependency() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut enemy =
            crate::state::Enemy::new(1, "CloseBrawler", Vec2::new(1.1, 0.0), 80, EnemyRole::Engager);
        enemy.state = EnemyState::Recover { remaining_ticks: 8 };
        let mut world = SimulationWorld::new(player, vec![enemy]);

        // Observe never exposes Wait or Continue
        let init_cmds = world.available_commands();
        assert!(!init_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)));

        // Low Strike (4t windup + 6t recovery = 10t) runs smoothly without mid-action Continue pauses,
        // staggers enemy for 28t (leaving 22t >= ESCAPE_TICKS upon returning to Observe), and pauses cleanly.
        world.apply_command(PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::Low,
        });
        let res = world.run_until_decision(20);
        assert_eq!(world.player.state, PlayerState::Observe);
        assert_eq!(
            res.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        assert!(world.is_escape_unlocked());

        let post_cmds = world.available_commands();
        assert!(post_cmds.contains(&PlayerCommand::Escape));
        assert!(!post_cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)));

        world.apply_command(PlayerCommand::Escape);
        assert_eq!(world.outcome, GameOutcome::VictoryEscape);
        assert!(world.is_healthy());
    }

    #[test]
    fn close_range_windup_interrupts_approach_and_blind_spot_telegraph_pauses() {
        // 1. Enemy #2 inside MELEE_RANGE_M starts Telegraph while player is mid-Approach toward #1 ->
        //    interrupts immediately with defensive cancel options (and no turn-based Continue).
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let far_target =
            crate::state::Enemy::new(1, "FarTarget", Vec2::new(2.60, 0.0), 80, EnemyRole::Circler);
        let close_engager =
            crate::state::Enemy::new(2, "CloseEngager", Vec2::new(1.35, 0.25), 80, EnemyRole::Engager);
        let mut world = SimulationWorld::new(player, vec![far_target, close_engager]);
        world.apply_command(PlayerCommand::Approach { target_id: 1 });

        let res = world.step_tick();
        assert!(matches!(
            world.player.state,
            PlayerState::Engaging(EngagingState::Approach { target_id: 1, .. })
        ));
        assert_eq!(
            res.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 2 })
        );
        assert!(matches!(
            world.enemies[1].state,
            EnemyState::Telegraph { .. } | EnemyState::Grapple { .. }
        ));
        let cmds = world.available_commands();
        assert!(cmds.contains(&PlayerCommand::GuardCounter));
        assert!(cmds.contains(&PlayerCommand::Disengage));
        assert!(!cmds
            .iter()
            .any(|c| matches!(c, PlayerCommand::Wait { .. } | PlayerCommand::Continue)));
        assert!(world.is_healthy());

        // 2. OutOfFov enemy inside MELEE_RANGE_M starts Telegraph -> BlindSpotAudioCue + TelegraphAudio cue
        let player_rear = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let rear_engager =
            crate::state::Enemy::new(2, "RearEngager", Vec2::new(-1.30, 0.0), 80, EnemyRole::Engager);
        let mut rear_world = SimulationWorld::new(player_rear, vec![rear_engager]);

        let rear_res = rear_world.step_tick();
        assert_eq!(
            rear_res.paused_at,
            Some(DecisionPoint::BlindSpotAudioCue { enemy_id: 2 })
        );
        assert!(rear_world.pending_cues.iter().any(|c| matches!(
            c,
            BlindSpotCue::TelegraphAudio { enemy_id: 2, .. }
        )));
        assert!(rear_world.is_healthy());
    }
}
