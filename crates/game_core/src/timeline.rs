//! Active-Pause tick loop, 4 Decision Point triggers, and player command dispatch.

use crate::combat::{
    can_escape, can_guard_attack, resolve_player_strike, GameOutcome, StrikeResolution,
    GUARDED_STRIKE_RECOVERY_TICKS, PARRY_SLIP_DISTANCE_M, PARRY_SLIP_ENEMY_STAGGER_TICKS,
};
use crate::fov::{audio_sector, classify_fov, BlindSpotCue, FovVisibility};
use crate::state::{
    DefenseState, Direction, EnemyRole, EnemyState, EngagingState, EntityId, OffenseState,
    PlayerState, StrikeZone, Tick, Vec2,
};
use crate::SimulationWorld;

/// Simulation tick rate (`10 ticks = 1.0 second`).
pub const TICKS_PER_SECOND: u64 = 10;

/// The 4 automatic pause triggers from the specification.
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
    Wait { ticks: u64 },
    TurnHead { dir: Direction },
    SelectTarget { target_id: EntityId },
    Approach { target_id: EntityId },
    Strike { target_id: EntityId, zone: StrikeZone },
    Feint { target_id: EntityId },
    GuardCounter,
    ParrySlip { dir: Direction },
    SwitchToDefend { intruder_id: EntityId },
    CommitOriginal,
    Disengage,
    Escape,
}

/// Lists valid commands for the current player state.
pub fn available_commands(world: &SimulationWorld) -> Vec<PlayerCommand> {
    let mut cmds = Vec::new();

    if can_escape(&world.player, &world.enemies) {
        cmds.push(PlayerCommand::Escape);
    }

    match &world.player.state {
        PlayerState::Observe | PlayerState::TargetSelect => {
            cmds.push(PlayerCommand::Wait { ticks: 2 });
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
                cmds.push(PlayerCommand::Approach { target_id });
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

            cmds.push(PlayerCommand::GuardCounter);
            cmds.push(PlayerCommand::ParrySlip {
                dir: Direction::Left,
            });
            cmds.push(PlayerCommand::ParrySlip {
                dir: Direction::Right,
            });
        }
        PlayerState::Engaging(EngagingState::InterceptReact { intruder_id, .. }) => {
            cmds.push(PlayerCommand::SwitchToDefend {
                intruder_id: *intruder_id,
            });
            cmds.push(PlayerCommand::CommitOriginal);
            cmds.push(PlayerCommand::Disengage);
        }
        _ => {}
    }

    cmds
}

/// Applies a player command to transition the HFSM.
pub fn apply_player_command(world: &mut SimulationWorld, cmd: PlayerCommand) {
    match cmd {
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
            world.player.state = PlayerState::Observe;
        }
        PlayerCommand::Approach { target_id } => {
            world.player.target_id = Some(target_id);
            world.player.state = PlayerState::Engaging(EngagingState::Approach {
                target_id,
                remaining_ticks: 4,
            });
        }
        PlayerCommand::Strike { target_id, zone } => {
            let after_feint = world.player.feint_primed;
            world.player.feint_primed = false;
            world.player.state = PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                target_id,
                zone,
                remaining_ticks: zone.spec().windup_ticks,
                after_feint,
            }));
        }
        PlayerCommand::Feint { target_id } => {
            world.player.state = PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
                target_id,
                remaining_ticks: 3,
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
            world.player.pos.x -= rad.cos() * 1.0;
            world.player.pos.y -= rad.sin() * 1.0;
            world.player.state = PlayerState::Observe;
        }
        PlayerCommand::Escape => {
            if can_escape(&world.player, &world.enemies) {
                world.outcome = GameOutcome::VictoryEscape;
            }
        }
    }
}

/// Advances player and enemy timers by 1 tick and returns any triggered Decision Point.
pub fn advance_one_tick(world: &mut SimulationWorld) -> Option<DecisionPoint> {
    let mut pause_reason: Option<DecisionPoint> = None;

    // 1. Advance player state timers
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
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
            if let Some(target) = world.enemies.iter().find(|e| e.id == target_id) {
                world.player.pos = world.player.pos.move_toward(target.pos, 0.35);
            }
            if remaining_ticks <= 1 {
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
                let mut recovery = zone.spec().recovery_ticks;
                if let Some(enemy) = world.enemies.iter_mut().find(|e| e.id == target_id) {
                    if let StrikeResolution::Guarded { .. } =
                        resolve_player_strike(&world.player, enemy, zone, after_feint)
                    {
                        recovery = GUARDED_STRIKE_RECOVERY_TICKS;
                    }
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
        PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
            remaining_ticks,
            counter_ready,
        })) => {
            if remaining_ticks <= 1 {
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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
                world.player.pos = Vec2::new(
                    world.player.pos.x + side_angle.cos() * PARRY_SLIP_DISTANCE_M,
                    world.player.pos.y + side_angle.sin() * PARRY_SLIP_DISTANCE_M,
                );
                pause_reason = Some(DecisionPoint::PlayerActionComplete);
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

    // 2. Advance enemy AI timers & check threat / blind-spot / intercept triggers
    let player_pos = world.player.pos;
    let look_angle = world.player.look_angle_deg;

    for enemy in &mut world.enemies {
        if !enemy.is_active() {
            continue;
        }

        let vis = classify_fov(player_pos, look_angle, enemy.pos);
        if vis == FovVisibility::InFov {
            enemy.last_seen_pos = Some(enemy.pos);
        }

        match enemy.state.clone() {
            EnemyState::Stagger { remaining_ticks } => {
                enemy.state = if remaining_ticks <= 1 {
                    EnemyState::Stalk
                } else {
                    EnemyState::Stagger {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Recover { remaining_ticks } => {
                enemy.state = if remaining_ticks <= 1 {
                    EnemyState::Stalk
                } else {
                    EnemyState::Recover {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Stalk => {
                let dist = enemy.pos.distance(player_pos);
                if enemy.role == EnemyRole::Engager && dist > 1.4 {
                    enemy.state = EnemyState::Advance { remaining_ticks: 4 };
                    if vis == FovVisibility::InFov && pause_reason.is_none() {
                        pause_reason = Some(DecisionPoint::InFovThreatStarted { enemy_id: enemy.id });
                    }
                } else if enemy.role == EnemyRole::Engager && dist <= 1.5 {
                    enemy.state = EnemyState::Telegraph { remaining_ticks: 5 };
                    if vis == FovVisibility::InFov {
                        pause_reason = Some(DecisionPoint::InFovThreatStarted { enemy_id: enemy.id });
                    } else {
                        let sector = audio_sector(player_pos, look_angle, enemy.pos);
                        world.pending_cues.push(BlindSpotCue::TelegraphAudio {
                            enemy_id: enemy.id,
                            sector,
                        });
                        pause_reason = Some(DecisionPoint::BlindSpotAudioCue { enemy_id: enemy.id });
                    }
                } else if enemy.role == EnemyRole::Flanker {
                    enemy.pos = enemy.pos.move_toward(player_pos, 0.18);
                    if vis == FovVisibility::OutOfFov && dist <= 2.2 {
                        let sector = audio_sector(player_pos, look_angle, enemy.pos);
                        world.pending_cues.push(BlindSpotCue::Footstep {
                            enemy_id: enemy.id,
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
                                    intruder_id: enemy.id,
                                    interrupted_target: world.player.target_id,
                                });
                            pause_reason = Some(DecisionPoint::ThirdPartyIntercept {
                                intruder_id: enemy.id,
                            });
                        }
                    }
                }
            }
            EnemyState::Advance { remaining_ticks } => {
                enemy.pos = enemy.pos.move_toward(player_pos, 0.25);
                enemy.state = if remaining_ticks <= 1 {
                    EnemyState::Telegraph { remaining_ticks: 5 }
                } else {
                    EnemyState::Advance {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Telegraph { remaining_ticks } => {
                enemy.state = if remaining_ticks <= 1 {
                    EnemyState::Strike { remaining_ticks: 1 }
                } else {
                    EnemyState::Telegraph {
                        remaining_ticks: remaining_ticks - 1,
                    }
                };
            }
            EnemyState::Strike { .. } => {
                let in_range = enemy.pos.distance(player_pos) <= 1.6;
                if in_range {
                    match &world.player.state {
                        PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                            ..
                        })) => {
                            enemy.state = EnemyState::Stagger {
                                remaining_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                            };
                            continue;
                        }
                        PlayerState::Engaging(EngagingState::Defense(
                            DefenseState::GuardCounter { .. },
                        )) if can_guard_attack(&world.player, enemy) => {
                            enemy.state = EnemyState::Recover { remaining_ticks: 6 };
                            continue;
                        }
                        _ => {
                            world.player.hp = (world.player.hp - 18).max(0);
                            let prev_blind = match world.player.state {
                                PlayerState::Stagger {
                                    blind_hits_taken, ..
                                } => blind_hits_taken,
                                _ => 0,
                            };
                            let added_blind = u32::from(vis == FovVisibility::OutOfFov);
                            world.player.state = PlayerState::Stagger {
                                remaining_ticks: 5,
                                blind_hits_taken: prev_blind + added_blind,
                            };
                        }
                    }
                }
                enemy.state = EnemyState::Recover { remaining_ticks: 6 };
            }
            EnemyState::Blocked | EnemyState::Neutralized => {}
        }
    }

    pause_reason
}
