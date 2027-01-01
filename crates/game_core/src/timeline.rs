//! Continuous real-time tick loop with melee-range Active-Pause Decision Points and command dispatch.

use crate::combat::{
    can_attempt_disarm, can_escape_in_terrain, defense_success_chance_pct, enemy_grapple_damage,
    enemy_strike_damage, enforce_min_separation_in_terrain, find_exit_blocking_enemy,
    guard_success_chance_pct, has_reached_clear_exit, move_with_terrain_collision,
    DisarmResolution, GameOutcome, GrappleResolution, StrikeResolution, CLINCH_APPROACH_DISTANCE_M,
    CLOSE_COMBAT_RANGE_M, DISARM_RECOVERY_TICKS, DISARM_RESISTED_RECOVERY_TICKS,
    DISARM_STAMINA_COST, DISARM_WINDUP_TICKS, GRAPPLE_RANGE_M, GRAPPLE_RECOVERY_TICKS,
    GRAPPLE_WINDUP_TICKS, GUARDED_STRIKE_RECOVERY_TICKS, MELEE_RANGE_M, MIN_COMBAT_DISTANCE_M,
    PARRY_SLIP_DISTANCE_M, PARRY_SLIP_ENEMY_STAGGER_TICKS, STRIKE_APPROACH_DISTANCE_M,
};
use crate::fov::{audio_sector, classify_fov_with_los, BlindSpotCue, FovVisibility};
use crate::log::{
    enemy_state_label, player_state_label, CombatEvent, EnemyAttackKind, EnemyAttackOutcome,
};
use crate::state::{
    CombatStyle, DefenseState, Direction, Enemy, EnemyProfile, EnemyRole, EnemyState, EnemyWeapon,
    EngagingState, EntityId, HitReactionKind, OffenseState, PlayerState, SkillTier,
    StrikeTechnique, StrikeZone, Tick, Vec2,
};
use crate::terrain::{TerrainMap, ENTITY_COLLISION_RADIUS_M};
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
    /// Closes into Elbow / Grapple clinch distance (`CLINCH_APPROACH_DISTANCE_M`) against a vulnerable enemy.
    CloseIn { target_id: EntityId },
    Strike { target_id: EntityId, zone: StrikeZone },
    KravStrike {
        target_id: EntityId,
        technique: StrikeTechnique,
    },
    Feint { target_id: EntityId },
    Grapple { target_id: EntityId },
    /// Close-quarters disarm attempt against an armed enemy (`Blunt`, `Bladed`, `Firearm`).
    Disarm { target_id: EntityId },
    GuardCounter,
    ParrySlip { dir: Direction },
    SwitchToDefend { intruder_id: EntityId },
    CommitOriginal,
    Disengage,
    /// Advances toward a visually discovered terrain exit (`ExitZone`), subject to obstacle
    /// sliding and active enemy body path blocking.
    MoveTowardExit { exit_id: u32 },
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

    if can_escape_in_terrain(&world.player, &world.enemies, &world.terrain) {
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

            for exit in &world.terrain.exits {
                if exit.discovered {
                    cmds.push(PlayerCommand::MoveTowardExit { exit_id: exit.id });
                }
            }

            for enemy in &world.enemies {
                if enemy.is_active()
                    && classify_fov_with_los(
                        world.player.pos,
                        world.player.look_angle_deg,
                        enemy.pos,
                        &world.terrain,
                    ) == FovVisibility::InFov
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
                    let has_los = world.terrain.has_line_of_sight(world.player.pos, target.pos);
                    if target_dist > STRIKE_APPROACH_DISTANCE_M + 0.05 {
                        cmds.push(PlayerCommand::Approach { target_id });
                    }
                    let target_vulnerable = matches!(
                        target.state,
                        EnemyState::Stagger { .. }
                            | EnemyState::Knockdown { .. }
                            | EnemyState::Recover { .. }
                    );
                    if target_vulnerable
                        && target_dist > GRAPPLE_RANGE_M
                        && target_dist <= MELEE_RANGE_M + 0.6
                    {
                        cmds.push(PlayerCommand::CloseIn { target_id });
                    }
                    let target_bent_forward = matches!(
                        target.state,
                        EnemyState::Stagger {
                            reaction: crate::state::HitReactionKind::GroinClutch
                                | crate::state::HitReactionKind::DoubleOver,
                            ..
                        }
                    );
                    if has_los
                        && target_bent_forward
                        && target_dist <= StrikeTechnique::HammerFist.range_m()
                    {
                        // Prime Krav Maga follow-up: downward hammer fist to exposed nape/occiput
                        cmds.push(PlayerCommand::KravStrike {
                            target_id,
                            technique: StrikeTechnique::HammerFist,
                        });
                    }
                    if has_los && target_dist <= MELEE_RANGE_M {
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
                    if has_los {
                        for technique in StrikeTechnique::ALL {
                            if technique == StrikeTechnique::HammerFist {
                                continue;
                            }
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
                        if can_attempt_disarm(&world.player, target) {
                            cmds.push(PlayerCommand::Disarm { target_id });
                        }
                    }
                }
            }

            let is_threatening = |e: &Enemy| {
                if !e.is_active() {
                    return false;
                }
                let dist = world.player.pos.distance(e.pos);
                let has_lof = world.terrain.has_line_of_sight(e.pos, world.player.pos);
                if e.profile.weapon == EnemyWeapon::Firearm && !has_lof && dist > CLOSE_COMBAT_RANGE_M + 1.0 {
                    return false;
                }
                dist <= CLOSE_COMBAT_RANGE_M + 1.0
                    || (has_lof && dist <= e.profile.weapon.spec().threat_engage_range_m)
                    || matches!(
                        e.state,
                        EnemyState::Telegraph { .. }
                            | EnemyState::Strike { .. }
                            | EnemyState::Grapple { .. }
                    )
            };
            let has_close_threat = world.enemies.iter().any(is_threatening);
            let has_guardable_threat = world
                .enemies
                .iter()
                .any(|e| is_threatening(e) && e.profile.weapon.spec().guardable);
            if has_guardable_threat {
                cmds.push(PlayerCommand::GuardCounter);
            }
            if has_close_threat {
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
        PlayerState::TurnHead { .. }
        | PlayerState::MoveTowardExit { .. }
        | PlayerState::Engaging(EngagingState::Approach { .. }) => {
            if world
                .enemies
                .iter()
                .any(|e| e.is_active() && e.profile.weapon.spec().guardable)
            {
                cmds.push(PlayerCommand::GuardCounter);
            }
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
                close_in: false,
            });
        }
        PlayerCommand::CloseIn { target_id } => {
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
                remaining_ticks: 3,
                close_in: true,
            });
        }
        PlayerCommand::Strike { target_id, zone } => {
            let after_feint = world.player.feint_primed;
            world.player.feint_primed = false;
            let close_uppercut = world
                .enemies
                .iter()
                .find(|e| e.id == target_id && e.is_active())
                .map(|e| world.player.pos.distance(e.pos) <= StrikeTechnique::Elbow.range_m())
                .unwrap_or(false);
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                    target_id,
                    zone,
                    remaining_ticks: zone.spec().windup_ticks,
                    after_feint,
                    close_uppercut,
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
        PlayerCommand::Disarm { target_id } => {
            let after_feint = world.player.feint_primed;
            world.player.feint_primed = false;
            world.player.state =
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
                    target_id,
                    remaining_ticks: DISARM_WINDUP_TICKS,
                    after_feint,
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
                    remaining_ticks: 7,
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
                    close_in: false,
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
            world.player.pos = move_with_terrain_collision(
                world.player.pos,
                desired,
                &obstacles,
                MIN_COMBAT_DISTANCE_M,
                &world.terrain,
            );
            enforce_min_separation_in_terrain(
                &mut world.player.pos,
                &mut world.enemies,
                &world.terrain,
            );
            world.player.state = PlayerState::Observe;
        }
        PlayerCommand::MoveTowardExit { exit_id } => {
            if let Some(exit) = world
                .terrain
                .exit_by_id(exit_id)
                .filter(|e| e.discovered)
                .cloned()
            {
                if let Some(blocker_id) = find_exit_blocking_enemy(
                    world.player.pos,
                    &world.enemies,
                    &exit,
                    &world.terrain,
                ) {
                    world.push_log(CombatEvent::ExitBlocked {
                        exit_id,
                        blocker_enemy_id: Some(blocker_id),
                        distance_m: exit.distance_to(world.player.pos),
                    });
                    world.player.state = PlayerState::Observe;
                } else {
                    let exit_target = if exit.contains(world.player.pos) {
                        exit.center
                    } else {
                        exit.interior_target(world.player.pos)
                    };
                    if world.player.pos.distance(exit_target) > 1e-4 {
                        world.player.look_angle_deg = world.player.pos.angle_to_deg(exit_target);
                    }
                    if exit.contains(world.player.pos) {
                        world.outcome = GameOutcome::VictoryEscape;
                        world.player.state = PlayerState::Observe;
                    } else {
                        world.player.state = PlayerState::MoveTowardExit {
                            exit_id,
                            remaining_ticks: 4,
                        };
                    }
                }
            }
        }
        PlayerCommand::Escape => {
            if can_escape_in_terrain(&world.player, &world.enemies, &world.terrain) {
                world.outcome = GameOutcome::VictoryEscape;
            }
        }
    }

    world.update_exit_discovery();
    if world.outcome == GameOutcome::Ongoing
        && world.terrain.has_exits()
        && has_reached_clear_exit(&world.player, &world.enemies, &world.terrain)
    {
        world.outcome = GameOutcome::VictoryEscape;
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
            | PlayerState::MoveTowardExit { .. }
            | PlayerState::Engaging(EngagingState::Approach { .. })
    )
}

/// Emits blind-spot telegraph audio cues (when `OutOfFov` or occluded by terrain cover) and sets
/// a melee threat Decision Point if the player can currently react and no higher-priority interrupt
/// is already active.
fn notify_melee_windup(
    world: &mut SimulationWorld,
    player_pos: Vec2,
    look_angle: f32,
    enemy_id: EntityId,
    enemy_pos: Vec2,
    pause_reason: &mut Option<DecisionPoint>,
) {
    let vis = classify_fov_with_los(player_pos, look_angle, enemy_pos, &world.terrain);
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

/// Returns `true` when `enemy` is active and inside its effective threat range from `player_pos`
/// (excluding `Firearm` enemies occluded behind cover beyond `MELEE_RANGE_M`).
fn enemy_in_threat_range(player_pos: Vec2, enemy: &Enemy, terrain: &TerrainMap) -> bool {
    if !enemy.is_active() {
        return false;
    }
    let dist = player_pos.distance(enemy.pos);
    let threat_range = enemy.profile.weapon.spec().threat_engage_range_m;
    if enemy.profile.weapon == EnemyWeapon::Firearm
        && !terrain.has_line_of_sight(enemy.pos, player_pos)
        && dist > MELEE_RANGE_M
    {
        return false;
    }
    dist <= threat_range
}

/// Advances player and enemy timers by 1 tick and returns any triggered Decision Point.
pub fn advance_one_tick(world: &mut SimulationWorld) -> Option<DecisionPoint> {
    let mut pause_reason: Option<DecisionPoint> = None;
    let prev_in_threat: Vec<(EntityId, bool)> = world
        .enemies
        .iter()
        .map(|e| (e.id, enemy_in_threat_range(world.player.pos, e, &world.terrain)))
        .collect();
    let mut player_returned_to_observe = false;

    let attrition = world.attrition_level;
    let active_enemy_count = world.enemies.iter().filter(|e| e.is_active()).count();
    let extra_stamina_cost = attrition.saturating_mul(2);

    // 1. Advance player state timers (with protracted-fight attrition stamina impact)
    if matches!(world.player.state, PlayerState::Observe | PlayerState::TargetSelect) {
        let regen = match attrition {
            0 => 2,
            1 => 1,
            2 => u8::from(world.tick % 2 == 0),
            _ => 0,
        };
        if regen > 0 {
            world.player.stats.recover_stamina(regen);
        }
    }
    if active_enemy_count > 0
        && ((attrition == 3 && world.tick % 4 == 0) || (attrition >= 4 && world.tick % 2 == 0))
    {
        world.player.stats.spend_stamina(1);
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
        PlayerState::MoveTowardExit {
            exit_id,
            remaining_ticks,
        } => {
            if let Some(exit) = world
                .terrain
                .exit_by_id(exit_id)
                .filter(|e| e.discovered)
                .cloned()
            {
                if let Some(blocker_id) = find_exit_blocking_enemy(
                    world.player.pos,
                    &world.enemies,
                    &exit,
                    &world.terrain,
                ) {
                    world.push_log(CombatEvent::ExitBlocked {
                        exit_id,
                        blocker_enemy_id: Some(blocker_id),
                        distance_m: exit.distance_to(world.player.pos),
                    });
                    player_returned_to_observe = true;
                    PlayerState::Observe
                } else {
                    let start_pos = world.player.pos;
                    let exit_target = if exit.contains(start_pos) {
                        exit.center
                    } else {
                        exit.interior_target(start_pos)
                    };
                    let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
                    let next_pos = move_toward_target_with_sliding(
                        start_pos,
                        exit_target,
                        0.45,
                        0.0,
                        &obstacles,
                        &world.terrain,
                    );
                    world.player.pos = next_pos;
                    enforce_min_separation_in_terrain(
                        &mut world.player.pos,
                        &mut world.enemies,
                        &world.terrain,
                    );
                    if world.player.pos.distance(exit_target) > 1e-4 {
                        world.player.look_angle_deg = world.player.pos.angle_to_deg(exit_target);
                    }
                    let blocked_by_static = start_pos.distance(world.player.pos) <= 1e-3
                        && !exit.contains(world.player.pos);
                    if blocked_by_static {
                        world.push_log(CombatEvent::ExitBlocked {
                            exit_id,
                            blocker_enemy_id: None,
                            distance_m: exit.distance_to(world.player.pos),
                        });
                        player_returned_to_observe = true;
                        PlayerState::Observe
                    } else if exit.contains(world.player.pos) || remaining_ticks <= 1 {
                        player_returned_to_observe = true;
                        PlayerState::Observe
                    } else {
                        PlayerState::MoveTowardExit {
                            exit_id,
                            remaining_ticks: remaining_ticks - 1,
                        }
                    }
                }
            } else {
                player_returned_to_observe = true;
                PlayerState::Observe
            }
        }
        PlayerState::Engaging(EngagingState::Approach {
            target_id,
            remaining_ticks,
            close_in,
        }) => {
            let stop_dist = if close_in {
                CLINCH_APPROACH_DISTANCE_M
            } else {
                STRIKE_APPROACH_DISTANCE_M
            };
            let step_m = if close_in { 0.45 } else { 0.38 };
            let reached_target_range = if let Some(target_pos) = world
                .enemies
                .iter()
                .find(|e| e.id == target_id && e.is_active())
                .map(|e| e.pos)
            {
                let desired = world
                    .player
                    .pos
                    .move_toward_min_dist(target_pos, step_m, stop_dist);
                let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
                world.player.pos = move_with_terrain_collision(
                    world.player.pos,
                    desired,
                    &obstacles,
                    MIN_COMBAT_DISTANCE_M,
                    &world.terrain,
                );
                enforce_min_separation_in_terrain(
                    &mut world.player.pos,
                    &mut world.enemies,
                    &world.terrain,
                );
                world.player.pos.distance(target_pos) <= stop_dist + 1e-3
            } else {
                true
            };
            if remaining_ticks <= 1 || reached_target_range {
                player_returned_to_observe = true;
                PlayerState::Observe
            } else {
                PlayerState::Engaging(EngagingState::Approach {
                    target_id,
                    remaining_ticks: remaining_ticks - 1,
                    close_in,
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
            close_uppercut,
        })) => {
            if remaining_ticks <= 1 {
                world.player.stats.spend_stamina(8u8.saturating_add(extra_stamina_cost));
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
                    close_uppercut,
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
                world.player.stats.spend_stamina(10u8.saturating_add(extra_stamina_cost));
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
                world.player.stats.spend_stamina(14u8.saturating_add(extra_stamina_cost));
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
        PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
            target_id,
            remaining_ticks,
            after_feint,
        })) => {
            if remaining_ticks <= 1 {
                let recovery =
                    match world.resolve_player_disarm_probabilistic(target_id, after_feint) {
                        DisarmResolution::Resisted { .. } => DISARM_RESISTED_RECOVERY_TICKS,
                        _ => DISARM_RECOVERY_TICKS,
                    };
                // Deduct stamina after rolling so the displayed disarm probability matches
                // the stamina threshold evaluated during resolution.
                world
                    .player
                    .stats
                    .spend_stamina(DISARM_STAMINA_COST.saturating_add(extra_stamina_cost));
                PlayerState::Recovery {
                    remaining_ticks: recovery,
                }
            } else {
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
                    target_id,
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
                if extra_stamina_cost > 0 {
                    world.player.stats.spend_stamina(extra_stamina_cost);
                }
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
                world.player.pos = move_with_terrain_collision(
                    world.player.pos,
                    desired,
                    &obstacles,
                    MIN_COMBAT_DISTANCE_M,
                    &world.terrain,
                );
                enforce_min_separation_in_terrain(
                    &mut world.player.pos,
                    &mut world.enemies,
                    &world.terrain,
                );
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

    // 1b. Integrate enemy knockback momentum with ground friction damping, swept-circle collision,
    // and slide-to-knockdown / collision-trip evaluation.
    for idx in 0..world.enemies.len() {
        if !world.enemies[idx].is_active() {
            world.enemies[idx].vel = Vec2::ZERO;
            world.enemies[idx].knockback_slide = None;
            continue;
        }
        let speed = world.enemies[idx].vel.length();
        if speed < crate::combat::ENEMY_VEL_STOP_EPSILON {
            world.enemies[idx].vel = Vec2::ZERO;
            if let Some(slide) = world.enemies[idx].knockback_slide.take() {
                let tripped = slide.collided_on_impact
                    && slide.impulse
                        >= slide.threshold * crate::combat::COLLISION_TRIP_THRESHOLD_FACTOR;
                if (slide.impulse >= slide.threshold || tripped)
                    && !matches!(world.enemies[idx].state, EnemyState::Knockdown { .. })
                {
                    let prev_label = enemy_state_label(&world.enemies[idx].state);
                    world.enemies[idx].state = EnemyState::Knockdown {
                        remaining_ticks: crate::combat::KNOCKDOWN_DURATION_TICKS,
                    };
                    let dist_after = world.player.pos.distance(world.enemies[idx].pos);
                    let enemy_id = world.enemies[idx].id;
                    world.push_log(CombatEvent::EnemyStateChanged {
                        enemy_id,
                        from: prev_label.to_string(),
                        to: "KNOCKDOWN".to_string(),
                        distance_m: dist_after,
                    });
                }
            }
            continue;
        }
        let start = world.enemies[idx].pos;
        let desired = start + world.enemies[idx].vel;
        let terrain_only_next =
            move_with_terrain_collision(start, desired, &[], 0.0, &world.terrain);
        let hit_terrain_edge = !world.terrain.contains_bounds(desired)
            || terrain_only_next.distance(desired) > 1e-3;
        let mut obstacles: Vec<Vec2> = world
            .enemies
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(_, e)| e.pos)
            .collect();
        obstacles.push(world.player.pos);
        let next_pos = move_with_terrain_collision(
            start,
            desired,
            &obstacles,
            MIN_COMBAT_DISTANCE_M,
            &world.terrain,
        );
        world.enemies[idx].pos = next_pos;

        let moved = next_pos - start;
        let collided = hit_terrain_edge || moved.length() < speed * 0.55;
        let damped = if moved.length() < speed * 0.25 {
            moved * crate::combat::ENEMY_VEL_FRICTION_DAMPING
        } else {
            world.enemies[idx].vel * crate::combat::ENEMY_VEL_FRICTION_DAMPING
        };
        let damped_speed = damped.length();
        world.enemies[idx].vel = if damped_speed < crate::combat::ENEMY_VEL_STOP_EPSILON {
            Vec2::ZERO
        } else {
            damped
        };

        if let Some(mut slide) = world.enemies[idx].knockback_slide {
            slide.slide_ticks = slide.slide_ticks.saturating_add(1);
            let any_collision = collided || slide.collided_on_impact;
            let tripped = any_collision
                && slide.impulse
                    >= slide.threshold * crate::combat::COLLISION_TRIP_THRESHOLD_FACTOR;
            let overpowered_after_slide = slide.impulse >= slide.threshold
                && (slide.slide_ticks >= 2
                    || damped_speed < crate::combat::KNOCKDOWN_SLIDE_FALL_SPEED_EPSILON);

            if (tripped || overpowered_after_slide)
                && !matches!(world.enemies[idx].state, EnemyState::Knockdown { .. })
            {
                let prev_label = enemy_state_label(&world.enemies[idx].state);
                world.enemies[idx].state = EnemyState::Knockdown {
                    remaining_ticks: crate::combat::KNOCKDOWN_DURATION_TICKS,
                };
                world.enemies[idx].knockback_slide = None;
                let dist_after = world.player.pos.distance(world.enemies[idx].pos);
                let enemy_id = world.enemies[idx].id;
                world.push_log(CombatEvent::EnemyStateChanged {
                    enemy_id,
                    from: prev_label.to_string(),
                    to: "KNOCKDOWN".to_string(),
                    distance_m: dist_after,
                });
            } else if damped_speed < crate::combat::ENEMY_VEL_STOP_EPSILON {
                world.enemies[idx].knockback_slide = None;
            } else {
                world.enemies[idx].knockback_slide = Some(slide);
            }
        }
    }

    // 2. Advance enemy AI timers & check threat / blind-spot / intercept triggers
    let player_pos = world.player.pos;
    let look_angle = world.player.look_angle_deg;
    let current_tick = world.tick;
    let tempo_reduction = u64::from(attrition / 2);

    for idx in 0..world.enemies.len() {
        if !world.enemies[idx].is_active() {
            continue;
        }

        let enemy_id = world.enemies[idx].id;
        let enemy_role = world.enemies[idx].role;
        let enemy_profile = world.enemies[idx].profile;
        let weapon_spec = enemy_profile.weapon.spec();
        let engage_range = weapon_spec.threat_engage_range_m;
        let is_firearm = enemy_profile.weapon == EnemyWeapon::Firearm;
        let recover_ticks = enemy_profile
            .recover_ticks()
            .saturating_sub(tempo_reduction)
            .max(2);
        let telegraph_ticks = |close: bool| {
            enemy_profile
                .telegraph_ticks(close)
                .saturating_sub(tempo_reduction)
                .max(2)
        };
        let prev_enemy_label = enemy_state_label(&world.enemies[idx].state);
        let prev_player_label_in_loop = player_state_label(&world.player.state);
        let player_hp_before = world.player.hp;

        let vis = classify_fov_with_los(
            player_pos,
            look_angle,
            world.enemies[idx].pos,
            &world.terrain,
        );
        if vis == FovVisibility::InFov {
            world.enemies[idx].last_seen_pos = Some(world.enemies[idx].pos);
        }
        let dist = world.enemies[idx].pos.distance(player_pos);
        let has_lof = world
            .terrain
            .has_line_of_sight(world.enemies[idx].pos, player_pos);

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
            EnemyState::Knockdown { remaining_ticks } => {
                if remaining_ticks <= 1 {
                    world.enemies[idx]
                        .stats
                        .spend_stamina(crate::combat::KNOCKDOWN_GETUP_STAMINA_COST);
                    world.enemies[idx].state = EnemyState::Recover { remaining_ticks: 4 };
                    world.enemies[idx].last_impact = None;
                } else {
                    world.enemies[idx].state = EnemyState::Knockdown {
                        remaining_ticks: remaining_ticks - 1,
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
                if dist <= CLOSE_COMBAT_RANGE_M && has_lof {
                    let mut next_state =
                        choose_close_combat_state(enemy_id, current_tick, dist, enemy_profile);
                    if tempo_reduction > 0 {
                        if let EnemyState::Telegraph { remaining_ticks } = next_state {
                            next_state = EnemyState::Telegraph {
                                remaining_ticks: remaining_ticks
                                    .saturating_sub(tempo_reduction)
                                    .max(2),
                            };
                        }
                    }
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
                } else if is_firearm && dist <= engage_range {
                    if has_lof {
                        // Armed firearm threat with clear line of fire: draw & telegraph shot.
                        world.enemies[idx].state = EnemyState::Telegraph {
                            remaining_ticks: telegraph_ticks(false),
                        };
                        let enemy_pos = world.enemies[idx].pos;
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            enemy_pos,
                            &mut pause_reason,
                        );
                    } else {
                        // Cover blocks the shot: reposition to establish line of fire.
                        move_enemy_for_line_of_sight(
                            &mut world.enemies,
                            idx,
                            player_pos,
                            0.28,
                            weapon_spec.preferred_approach_dist_m,
                            &world.terrain,
                        );
                        world.enemies[idx].state = EnemyState::Advance { remaining_ticks: 4 };
                    }
                } else if enemy_role == EnemyRole::Engager && (dist > engage_range || !has_lof) {
                    world.enemies[idx].state = EnemyState::Advance { remaining_ticks: 4 };
                } else if enemy_role == EnemyRole::Engager && dist <= engage_range && has_lof {
                    world.enemies[idx].state = EnemyState::Telegraph {
                        remaining_ticks: telegraph_ticks(false),
                    };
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
                    if dist <= engage_range && has_lof {
                        // Already inside attackable range with clear line: initiate strike telegraph.
                        world.enemies[idx].state = EnemyState::Telegraph {
                            remaining_ticks: telegraph_ticks(false),
                        };
                        let enemy_pos = world.enemies[idx].pos;
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            enemy_pos,
                            &mut pause_reason,
                        );
                    } else {
                        let flank_step = 0.18 + 0.04 * f32::from(attrition);
                        if is_firearm && !has_lof {
                            move_enemy_for_line_of_sight(
                                &mut world.enemies,
                                idx,
                                player_pos,
                                flank_step.max(0.24),
                                weapon_spec.preferred_approach_dist_m,
                                &world.terrain,
                            );
                        } else {
                            move_enemy_toward_player(
                                &mut world.enemies,
                                idx,
                                player_pos,
                                flank_step,
                                weapon_spec.preferred_approach_dist_m,
                                &world.terrain,
                            );
                        }
                        let new_pos = world.enemies[idx].pos;
                        let new_dist = new_pos.distance(player_pos);
                        let new_vis =
                            classify_fov_with_los(player_pos, look_angle, new_pos, &world.terrain);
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
                } else if enemy_role == EnemyRole::Circler
                    && (attrition >= 2 || (attrition >= 1 && active_enemy_count >= 2))
                {
                    // Protracted fight encirclement: Circlers stop holding back and collapse the pocket.
                    if dist <= engage_range && has_lof {
                        world.enemies[idx].state = EnemyState::Telegraph {
                            remaining_ticks: telegraph_ticks(false),
                        };
                        let enemy_pos = world.enemies[idx].pos;
                        notify_melee_windup(
                            world,
                            player_pos,
                            look_angle,
                            enemy_id,
                            enemy_pos,
                            &mut pause_reason,
                        );
                    } else {
                        let circle_step = 0.16 + 0.04 * f32::from(attrition);
                        move_enemy_toward_player(
                            &mut world.enemies,
                            idx,
                            player_pos,
                            circle_step,
                            weapon_spec.preferred_approach_dist_m,
                            &world.terrain,
                        );
                    }
                }
            }
            EnemyState::Advance { remaining_ticks } => {
                if is_firearm && !has_lof {
                    move_enemy_for_line_of_sight(
                        &mut world.enemies,
                        idx,
                        player_pos,
                        0.28,
                        weapon_spec.preferred_approach_dist_m,
                        &world.terrain,
                    );
                } else if dist > engage_range || !has_lof {
                    let advance_step = 0.25 + 0.03 * f32::from(attrition);
                    move_enemy_toward_player(
                        &mut world.enemies,
                        idx,
                        player_pos,
                        advance_step,
                        weapon_spec.preferred_approach_dist_m,
                        &world.terrain,
                    );
                }
                let new_pos = world.enemies[idx].pos;
                let new_dist = new_pos.distance(player_pos);
                let new_has_lof = world.terrain.has_line_of_sight(new_pos, player_pos);
                if new_dist <= CLOSE_COMBAT_RANGE_M && new_has_lof {
                    let mut next_state =
                        choose_close_combat_state(enemy_id, current_tick, new_dist, enemy_profile);
                    if tempo_reduction > 0 {
                        if let EnemyState::Telegraph { remaining_ticks } = next_state {
                            next_state = EnemyState::Telegraph {
                                remaining_ticks: remaining_ticks
                                    .saturating_sub(tempo_reduction)
                                    .max(2),
                            };
                        }
                    }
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
                } else if new_dist <= engage_range && new_has_lof {
                    // Reached attackable weapon/melee distance with clear line: stop and telegraph strike.
                    world.enemies[idx].state = EnemyState::Telegraph {
                        remaining_ticks: telegraph_ticks(false),
                    };
                    notify_melee_windup(
                        world,
                        player_pos,
                        look_angle,
                        enemy_id,
                        new_pos,
                        &mut pause_reason,
                    );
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
                if remaining_ticks <= 1 {
                    world.enemies[idx].state = EnemyState::Strike { remaining_ticks: 1 };
                    let enemy_pos = world.enemies[idx].pos;
                    notify_melee_windup(
                        world,
                        player_pos,
                        look_angle,
                        enemy_id,
                        enemy_pos,
                        &mut pause_reason,
                    );
                } else {
                    world.enemies[idx].state = EnemyState::Telegraph {
                        remaining_ticks: remaining_ticks - 1,
                    };
                }
            }
            EnemyState::Strike { .. } => {
                let strike_dist = world.enemies[idx].pos.distance(player_pos);
                let strike_has_lof = world
                    .terrain
                    .has_line_of_sight(world.enemies[idx].pos, player_pos);
                let in_range = strike_dist <= weapon_spec.attack_range_m;
                if in_range && !strike_has_lof {
                    world.enemies[idx].state = EnemyState::Recover {
                        remaining_ticks: recover_ticks,
                    };
                    enemy_attack_log = Some((
                        EnemyAttackKind::Strike,
                        strike_dist,
                        EnemyAttackOutcome::BlockedByCover,
                    ));
                } else if in_range {
                    let nearby = world.nearby_active_enemy_count(2.0);
                    let mut defended = false;

                    if let PlayerState::Engaging(EngagingState::Defense(
                        DefenseState::ParrySlip { dir, .. },
                    )) = world.player.state
                    {
                        let slip_chance =
                            defense_success_chance_pct(&world.player, &world.enemies[idx], nearby);
                        if world.next_roll_pct() <= slip_chance {
                            defended = true;
                            if is_firearm && strike_dist > MELEE_RANGE_M + 0.5 {
                                // Sidestep off the line of fire at range without teleporting to melee flank.
                                complete_ranged_parry_slip(world, idx, dir);
                                world.enemies[idx].state = EnemyState::Recover {
                                    remaining_ticks: recover_ticks,
                                };
                                pause_reason = Some(DecisionPoint::PlayerActionComplete);
                                enemy_attack_log = Some((
                                    EnemyAttackKind::Strike,
                                    strike_dist,
                                    EnemyAttackOutcome::SlippedByPlayer {
                                        enemy_stagger_ticks: 0,
                                    },
                                ));
                            } else {
                                world.enemies[idx].state = EnemyState::Stagger {
                                    remaining_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                    reaction: HitReactionKind::Knockback,
                                };
                                complete_successful_parry_slip(world, idx, dir);
                                pause_reason = Some(DecisionPoint::PlayerActionComplete);
                                enemy_attack_log = Some((
                                    EnemyAttackKind::Strike,
                                    strike_dist,
                                    EnemyAttackOutcome::SlippedByPlayer {
                                        enemy_stagger_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                    },
                                ));
                            }
                        }
                    } else if matches!(
                        world.player.state,
                        PlayerState::Engaging(EngagingState::Defense(
                            DefenseState::GuardCounter { .. }
                        ))
                    ) {
                        let guard_chance =
                            guard_success_chance_pct(&world.player, &world.enemies[idx], nearby);
                        if guard_chance > 0 && world.next_roll_pct() <= guard_chance {
                            defended = true;
                            let chip_damage = weapon_spec.guard_chip_damage;
                            world.enemies[idx].state = EnemyState::Recover {
                                remaining_ticks: recover_ticks,
                            };
                            if chip_damage > 0 {
                                world.player.hp = (world.player.hp - chip_damage).max(0);
                                enemy_attack_log = Some((
                                    EnemyAttackKind::Strike,
                                    strike_dist,
                                    EnemyAttackOutcome::GuardPenetrated { chip_damage },
                                ));
                            } else {
                                enemy_attack_log = Some((
                                    EnemyAttackKind::Strike,
                                    strike_dist,
                                    EnemyAttackOutcome::GuardedByPlayer,
                                ));
                            }
                        }
                    }

                    if !defended {
                        let dmg = enemy_strike_damage(&world.enemies[idx]);
                        world.player.hp = (world.player.hp - dmg).max(0);
                        let prev_blind = match world.player.state {
                            PlayerState::Stagger {
                                blind_hits_taken, ..
                            } => blind_hits_taken,
                            _ => 0,
                        };
                        let blind_spot = vis == FovVisibility::OutOfFov;
                        let added_blind = u32::from(blind_spot);
                        world.player.state = PlayerState::Stagger {
                            remaining_ticks: weapon_spec.player_hit_stagger_ticks,
                            blind_hits_taken: prev_blind + added_blind,
                        };
                        world.enemies[idx].state = EnemyState::Recover {
                            remaining_ticks: recover_ticks,
                        };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Strike,
                            strike_dist,
                            EnemyAttackOutcome::HitPlayer {
                                damage: dmg,
                                blind_spot,
                            },
                        ));
                    }
                } else {
                    world.enemies[idx].state = EnemyState::Recover {
                        remaining_ticks: recover_ticks,
                    };
                    enemy_attack_log = Some((
                        EnemyAttackKind::Strike,
                        strike_dist,
                        EnemyAttackOutcome::MissedOutOfRange,
                    ));
                }
            }
            EnemyState::Grapple { remaining_ticks } => {
                if remaining_ticks <= 1 {
                    let grapple_dist = world.enemies[idx].pos.distance(world.player.pos);
                    let grapple_has_lof = world
                        .terrain
                        .has_line_of_sight(world.enemies[idx].pos, world.player.pos);
                    let in_range = grapple_dist <= GRAPPLE_RANGE_M + 0.15;
                    if in_range && !grapple_has_lof {
                        world.enemies[idx].state = EnemyState::Recover {
                            remaining_ticks: recover_ticks,
                        };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Grapple,
                            grapple_dist,
                            EnemyAttackOutcome::BlockedByCover,
                        ));
                    } else if in_range {
                        let nearby = world.nearby_active_enemy_count(2.0);
                        let mut slipped = false;
                        if let PlayerState::Engaging(EngagingState::Defense(
                            DefenseState::ParrySlip { dir, .. },
                        )) = world.player.state
                        {
                            let slip_chance = defense_success_chance_pct(
                                &world.player,
                                &world.enemies[idx],
                                nearby,
                            );
                            if world.next_roll_pct() <= slip_chance {
                                slipped = true;
                                world.enemies[idx].state = EnemyState::Stagger {
                                    remaining_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                    reaction: HitReactionKind::Knockback,
                                };
                                complete_successful_parry_slip(world, idx, dir);
                                pause_reason = Some(DecisionPoint::PlayerActionComplete);
                                enemy_attack_log = Some((
                                    EnemyAttackKind::Grapple,
                                    grapple_dist,
                                    EnemyAttackOutcome::SlippedByPlayer {
                                        enemy_stagger_ticks: PARRY_SLIP_ENEMY_STAGGER_TICKS,
                                    },
                                ));
                            }
                        }
                        if !slipped {
                            let dmg = enemy_grapple_damage(&world.enemies[idx]);
                            world.player.hp = (world.player.hp - dmg).max(0);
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
                            world.enemies[idx].state = EnemyState::Recover {
                                remaining_ticks: recover_ticks,
                            };
                            enemy_attack_log = Some((
                                EnemyAttackKind::Grapple,
                                grapple_dist,
                                EnemyAttackOutcome::HitPlayer {
                                    damage: dmg,
                                    blind_spot,
                                },
                            ));
                        }
                    } else {
                        world.enemies[idx].state = EnemyState::Recover {
                            remaining_ticks: recover_ticks,
                        };
                        enemy_attack_log = Some((
                            EnemyAttackKind::Grapple,
                            grapple_dist,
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

    enforce_min_separation_in_terrain(&mut world.player.pos, &mut world.enemies, &world.terrain);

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

    // 3. Threat-range entry & post-action Observe re-evaluation interrupt:
    // Pause when an active enemy newly crosses into its weapon threat range (`MELEE_RANGE_M` for unarmed,
    // extended for armed/firearm threats with clear LOF), or when the player finishes an action and returns
    // to `Observe` with an active enemy already inside threat range.
    if pause_reason.is_none()
        && matches!(
            world.player.state,
            PlayerState::Observe | PlayerState::TargetSelect
        )
    {
        let was_in_threat = |id: EntityId| -> bool {
            prev_in_threat
                .iter()
                .find(|(eid, _)| *eid == id)
                .map(|(_, in_range)| *in_range)
                .unwrap_or(false)
        };

        let trigger_enemy = world
            .enemies
            .iter()
            .filter(|e| {
                enemy_in_threat_range(world.player.pos, e, &world.terrain)
                    && (!was_in_threat(e.id) || player_returned_to_observe)
            })
            .min_by(|a, b| {
                let da = world.player.pos.distance(a.pos);
                let db = world.player.pos.distance(b.pos);
                da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
            })
            .map(|e| (e.id, e.pos));

        if let Some((enemy_id, enemy_pos)) = trigger_enemy {
            let cur_vis = classify_fov_with_los(
                world.player.pos,
                world.player.look_angle_deg,
                enemy_pos,
                &world.terrain,
            );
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

/// Pivots the player off-axis onto the staggered enemy's flank after a successful `ParrySlip`,
/// keeping them cleanly inside strike range and immediately ready for counterattack selection.
fn complete_successful_parry_slip(
    world: &mut SimulationWorld,
    enemy_idx: usize,
    slip_dir: Direction,
) {
    let enemy_id = world.enemies[enemy_idx].id;
    let enemy_pos = world.enemies[enemy_idx].pos;
    let to_enemy = enemy_pos - world.player.pos;
    let dist = to_enemy.length();
    let base_angle_deg = if dist > 1e-4 {
        world.player.pos.angle_to_deg(enemy_pos)
    } else {
        world.player.look_angle_deg
    };
    let lateral_sign = match slip_dir {
        Direction::Right => -1.0_f32,
        _ => 1.0_f32,
    };
    // Pivot ~42 degrees around the staggered enemy at comfortable counterattack distance (<= 1.15m)
    let counter_radius = dist.clamp(MIN_COMBAT_DISTANCE_M + 0.25, 1.15);
    let from_enemy_angle = (base_angle_deg + 180.0 + lateral_sign * 42.0).to_radians();
    let desired = Vec2::new(
        enemy_pos.x + from_enemy_angle.cos() * counter_radius,
        enemy_pos.y + from_enemy_angle.sin() * counter_radius,
    );
    let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
    world.player.pos = move_with_terrain_collision(
        world.player.pos,
        desired,
        &obstacles,
        MIN_COMBAT_DISTANCE_M,
        &world.terrain,
    );
    enforce_min_separation_in_terrain(&mut world.player.pos, &mut world.enemies, &world.terrain);

    let updated_enemy_pos = world.enemies[enemy_idx].pos;
    world.player.target_id = Some(enemy_id);
    if world.player.pos.distance(updated_enemy_pos) > 1e-4 {
        world.player.look_angle_deg = world.player.pos.angle_to_deg(updated_enemy_pos);
    }
    world.player.state = PlayerState::Observe;
}

/// Sidesteps laterally off a ranged firearm's line of fire without teleporting across the arena.
fn complete_ranged_parry_slip(
    world: &mut SimulationWorld,
    enemy_idx: usize,
    slip_dir: Direction,
) {
    let enemy_id = world.enemies[enemy_idx].id;
    let enemy_pos = world.enemies[enemy_idx].pos;
    let side_angle = match slip_dir {
        Direction::Right => world.player.look_angle_deg - 90.0,
        _ => world.player.look_angle_deg + 90.0,
    }
    .to_radians();
    let desired = Vec2::new(
        world.player.pos.x + side_angle.cos() * PARRY_SLIP_DISTANCE_M,
        world.player.pos.y + side_angle.sin() * PARRY_SLIP_DISTANCE_M,
    );
    let obstacles: Vec<Vec2> = world.enemies.iter().map(|e| e.pos).collect();
    world.player.pos = move_with_terrain_collision(
        world.player.pos,
        desired,
        &obstacles,
        MIN_COMBAT_DISTANCE_M,
        &world.terrain,
    );
    enforce_min_separation_in_terrain(&mut world.player.pos, &mut world.enemies, &world.terrain);

    world.player.target_id = Some(enemy_id);
    if world.player.pos.distance(enemy_pos) > 1e-4 {
        world.player.look_angle_deg = world.player.pos.angle_to_deg(enemy_pos);
    }
    world.player.state = PlayerState::Observe;
}

/// Advances from `start` toward `target` by `step_m` down to `min_dist`, using swept terrain
/// collision and deterministic obstacle-corner steering when a static `blocks_movement` obstacle
/// blocks the direct ray.
fn move_toward_target_with_sliding(
    start: Vec2,
    target: Vec2,
    step_m: f32,
    min_dist: f32,
    entity_obstacles: &[Vec2],
    terrain: &TerrainMap,
) -> Vec2 {
    let desired = start.move_toward_min_dist(target, step_m, min_dist);
    let direct = move_with_terrain_collision(
        start,
        desired,
        entity_obstacles,
        MIN_COMBAT_DISTANCE_M,
        terrain,
    );
    if start.distance(direct) >= step_m * 0.35 || start.distance(target) <= min_dist + 1e-3 {
        return direct;
    }

    // Find blocking static obstacles along the forward interior of `start -> target` (excluding
    // perimeter walls merely grazed at `start`) and steer around the first valid in-bounds corner.
    let ray_start = start.move_toward(target, 0.05);
    let mut blocking_obstacles: Vec<&crate::terrain::ObstacleRect> = terrain
        .obstacles
        .iter()
        .filter(|obs| {
            obs.blocks_movement
                && obs.intersects_segment_expanded(
                    ray_start,
                    target,
                    (ENTITY_COLLISION_RADIUS_M - 0.01).max(0.0),
                )
        })
        .collect();
    blocking_obstacles.sort_by(|a, b| a.distance_to(start).total_cmp(&b.distance_to(start)));

    let pad = ENTITY_COLLISION_RADIUS_M + 0.18;
    for blocking in blocking_obstacles {
        let corners = [
            Vec2::new(blocking.min.x - pad, blocking.min.y - pad),
            Vec2::new(blocking.min.x - pad, blocking.max.y + pad),
            Vec2::new(blocking.max.x + pad, blocking.min.y - pad),
            Vec2::new(blocking.max.x + pad, blocking.max.y + pad),
        ];
        if let Some(waypoint) = corners
            .into_iter()
            .filter(|&wp| {
                start.distance(wp) > 0.12
                    && terrain.contains_bounds(wp)
                    && !terrain.penetrates_any_movement_obstacle(
                        wp,
                        ENTITY_COLLISION_RADIUS_M,
                        0.01,
                    )
                    && !blocking.intersects_segment(start, wp)
            })
            .min_by(|a, b| {
                let sa = start.distance(*a) + a.distance(target);
                let sb = start.distance(*b) + b.distance(target);
                sa.total_cmp(&sb)
            })
        {
            let steered_desired = start.move_toward(waypoint, step_m);
            let steered = move_with_terrain_collision(
                start,
                steered_desired,
                entity_obstacles,
                MIN_COMBAT_DISTANCE_M,
                terrain,
            );
            if start.distance(steered) > start.distance(direct) + 1e-3 {
                return steered;
            }
        }
    }

    let base_angle = start.angle_to_deg(target);
    let mut best = direct;
    let mut best_progress = start.distance(direct);

    for offset_deg in [45.0_f32, -45.0, 75.0, -75.0] {
        let rad = (base_angle + offset_deg).to_radians();
        let alt_desired = Vec2::new(start.x + rad.cos() * step_m, start.y + rad.sin() * step_m);
        let alt = move_with_terrain_collision(
            start,
            alt_desired,
            entity_obstacles,
            MIN_COMBAT_DISTANCE_M,
            terrain,
        );
        let progress = start.distance(alt);
        if progress > best_progress + 1e-3 {
            best_progress = progress;
            best = alt;
        }
    }
    best
}

/// Moves enemy `idx` toward `player_pos` by up to `step_m` down to `min_approach_dist` while
/// colliding with the player, all other enemies (including neutralized ones), and terrain obstacles.
fn move_enemy_toward_player(
    enemies: &mut [Enemy],
    idx: usize,
    player_pos: Vec2,
    step_m: f32,
    min_approach_dist: f32,
    terrain: &TerrainMap,
) {
    let start = enemies[idx].pos;
    let mut obstacles: Vec<Vec2> = enemies
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, e)| e.pos)
        .collect();
    obstacles.push(player_pos);
    enemies[idx].pos = move_toward_target_with_sliding(
        start,
        player_pos,
        step_m,
        min_approach_dist,
        &obstacles,
        terrain,
    );
}

/// Maneuvers a cover-blocked firearm enemy consistently around `blocks_los` obstacles toward the
/// nearest reachable vantage point with a clean line of fire onto `player_pos`.
fn move_enemy_for_line_of_sight(
    enemies: &mut [Enemy],
    idx: usize,
    player_pos: Vec2,
    step_m: f32,
    preferred_dist: f32,
    terrain: &TerrainMap,
) {
    let start = enemies[idx].pos;
    let mut obstacles: Vec<Vec2> = enemies
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, e)| e.pos)
        .collect();
    obstacles.push(player_pos);

    let dir_to_player = (player_pos - start).normalize_or_x();
    let perp = Vec2::new(-dir_to_player.y, dir_to_player.x);

    let mut vantage_points: Vec<Vec2> = Vec::new();
    for &lat in &[0.6, -0.6, 1.2, -1.2, 2.0, -2.0] {
        vantage_points.push(start + perp * lat);
        vantage_points.push(start + perp * lat + dir_to_player * 0.8);
    }
    if let Some(blocker) = terrain
        .obstacles
        .iter()
        .find(|obs| obs.blocks_los && obs.intersects_segment(start, player_pos))
    {
        let pad = ENTITY_COLLISION_RADIUS_M + 0.25;
        vantage_points.push(Vec2::new(blocker.min.x - pad, blocker.min.y - pad));
        vantage_points.push(Vec2::new(blocker.min.x - pad, blocker.max.y + pad));
        vantage_points.push(Vec2::new(blocker.max.x + pad, blocker.min.y - pad));
        vantage_points.push(Vec2::new(blocker.max.x + pad, blocker.max.y + pad));
    }

    let valid_vantage = vantage_points
        .into_iter()
        .filter(|&wp| {
            start.distance(wp) > 0.10
                && terrain.contains_bounds(wp)
                && !terrain.obstacles.iter().any(|o| {
                    o.blocks_movement && o.penetrates_body(wp, ENTITY_COLLISION_RADIUS_M, 0.01)
                })
                && terrain.has_line_of_sight(wp, player_pos)
        })
        .min_by(|a, b| {
            let sa = start.distance(*a) + (a.distance(player_pos) - preferred_dist).abs() * 0.25;
            let sb = start.distance(*b) + (b.distance(player_pos) - preferred_dist).abs() * 0.25;
            sa.total_cmp(&sb)
        });

    if let Some(wp) = valid_vantage {
        let moved = move_toward_target_with_sliding(
            start,
            wp,
            step_m,
            0.0,
            &obstacles,
            terrain,
        );
        if start.distance(moved) > 0.03 {
            enemies[idx].pos = moved;
            return;
        }
    }

    enemies[idx].pos = move_toward_target_with_sliding(
        start,
        player_pos,
        step_m,
        preferred_dist.min(MELEE_RANGE_M),
        &obstacles,
        terrain,
    );
}

/// Deterministic close-combat decision modulated by [`EnemyProfile`]:
/// - Baseline (`Thug` / `Novice` / `Unarmed`) preserves the legacy selector and 4-tick cadence.
/// - Trained/Veteran fighters shorten telegraph wind-ups and guard more reliably.
/// - `Grappler` favors clinches inside `GRAPPLE_RANGE_M`; `Boxer` prioritizes guard & quick punches;
///   `Firearm` favors aiming/shooting over grappling.
fn choose_close_combat_state(
    enemy_id: EntityId,
    tick: Tick,
    dist: f32,
    profile: EnemyProfile,
) -> EnemyState {
    if profile.is_default_baseline() {
        let selector = (tick + u64::from(enemy_id)) % 3;
        return if dist <= GRAPPLE_RANGE_M {
            match selector {
                0 => EnemyState::Telegraph { remaining_ticks: 4 },
                1 => EnemyState::Guard { remaining_ticks: 4 },
                _ => EnemyState::Grapple { remaining_ticks: 4 },
            }
        } else if (tick + u64::from(enemy_id)) % 2 == 0 {
            EnemyState::Telegraph { remaining_ticks: 4 }
        } else {
            EnemyState::Guard { remaining_ticks: 4 }
        };
    }

    let tele_ticks = profile.telegraph_ticks(true);
    let guard_ticks = profile.guard_duration_ticks();
    let hash = tick + u64::from(enemy_id);

    if profile.weapon == EnemyWeapon::Firearm {
        return if hash % 3 == 2 {
            EnemyState::Guard {
                remaining_ticks: guard_ticks,
            }
        } else {
            EnemyState::Telegraph {
                remaining_ticks: tele_ticks,
            }
        };
    }

    if dist <= GRAPPLE_RANGE_M {
        match profile.style {
            CombatStyle::Grappler => match hash % 4 {
                0 | 1 => EnemyState::Grapple { remaining_ticks: 4 },
                2 => EnemyState::Guard {
                    remaining_ticks: guard_ticks,
                },
                _ => EnemyState::Telegraph {
                    remaining_ticks: tele_ticks,
                },
            },
            CombatStyle::Boxer => match hash % 4 {
                0 | 1 => EnemyState::Guard {
                    remaining_ticks: guard_ticks,
                },
                _ => EnemyState::Telegraph {
                    remaining_ticks: tele_ticks,
                },
            },
            CombatStyle::Kickboxer => match hash % 4 {
                0 | 1 => EnemyState::Telegraph {
                    remaining_ticks: tele_ticks,
                },
                2 => EnemyState::Guard {
                    remaining_ticks: guard_ticks,
                },
                _ => EnemyState::Grapple { remaining_ticks: 4 },
            },
            CombatStyle::Mixed => match hash % 3 {
                0 => EnemyState::Telegraph {
                    remaining_ticks: tele_ticks,
                },
                1 => EnemyState::Guard {
                    remaining_ticks: guard_ticks,
                },
                _ => EnemyState::Grapple { remaining_ticks: 4 },
            },
            CombatStyle::Thug => {
                if profile.skill == SkillTier::Untrained {
                    match hash % 3 {
                        0 | 1 => EnemyState::Telegraph {
                            remaining_ticks: tele_ticks,
                        },
                        _ => EnemyState::Grapple { remaining_ticks: 4 },
                    }
                } else {
                    match hash % 3 {
                        0 => EnemyState::Telegraph {
                            remaining_ticks: tele_ticks,
                        },
                        1 => EnemyState::Guard {
                            remaining_ticks: guard_ticks,
                        },
                        _ => EnemyState::Grapple { remaining_ticks: 4 },
                    }
                }
            }
        }
    } else if profile.skill == SkillTier::Untrained {
        if hash % 4 == 3 {
            EnemyState::Guard {
                remaining_ticks: guard_ticks,
            }
        } else {
            EnemyState::Telegraph {
                remaining_ticks: tele_ticks,
            }
        }
    } else if matches!(profile.skill, SkillTier::Trained | SkillTier::Veteran)
        && matches!(profile.style, CombatStyle::Boxer | CombatStyle::Mixed)
    {
        if hash % 3 == 0 {
            EnemyState::Telegraph {
                remaining_ticks: tele_ticks,
            }
        } else {
            EnemyState::Guard {
                remaining_ticks: guard_ticks,
            }
        }
    } else if hash % 2 == 0 {
        EnemyState::Telegraph {
            remaining_ticks: tele_ticks,
        }
    } else {
        EnemyState::Guard {
            remaining_ticks: guard_ticks,
        }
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
        check(
            0.90,
            &[
                StrikeTechnique::PushKick,
                StrikeTechnique::PalmHeel,
                StrikeTechnique::GroinKick,
                StrikeTechnique::Elbow,
            ],
        );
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
                    // Since both fighters now stop cleanly at attackable range (STRIKE_APPROACH_DISTANCE_M = 1.30m),
                    // verify clinch-range Grapple unlock & execution directly when engaged within GRAPPLE_RANGE_M.
                    let mut clinch_player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
                    clinch_player.target_id = Some(1);
                    let clinch_enemy = crate::state::Enemy::new(
                        1,
                        "ClinchEnemy",
                        Vec2::new(GRAPPLE_RANGE_M - 0.05, 0.0),
                        80,
                        EnemyRole::Engager,
                    );
                    let mut clinch_world = SimulationWorld::new(clinch_player, vec![clinch_enemy]);
                    let clinch_cmds = clinch_world.available_commands();
                    assert!(
                        clinch_cmds.contains(&PlayerCommand::Grapple { target_id: 1 }),
                        "1v1 clinch engagement must unlock Grapple"
                    );
                    clinch_world.apply_command(PlayerCommand::Grapple { target_id: 1 });
                    clinch_world.run_until_decision(20);
                    assert!(clinch_world.is_healthy());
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

        // ParrySlip (7 ticks) completes into Observe with zero pauses while staying > MELEE_RANGE_M
        world.apply_command(PlayerCommand::ParrySlip {
            dir: Direction::Right,
        });
        let res = world.run_until_decision(7);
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

    #[test]
    fn knockdown_threshold_scales_with_weight_hp_stamina_and_stance() {
        use crate::combat::compute_knockdown_threshold;

        let heavy =
            crate::state::Enemy::new(1, "Heavy", Vec2::new(1.2, 0.0), 100, EnemyRole::Engager);
        let light =
            crate::state::Enemy::new(2, "Light", Vec2::new(1.2, 0.0), 100, EnemyRole::Flanker);

        // Heavier enemy requires higher impulse to knock down
        let t_heavy = compute_knockdown_threshold(&heavy, &EnemyState::Stalk);
        let t_light = compute_knockdown_threshold(&light, &EnemyState::Stalk);
        assert!(
            t_heavy > t_light,
            "Heavier enemy must have higher knockdown threshold: heavy={t_heavy:.3} vs light={t_light:.3}"
        );

        // Lower remaining HP reduces knockdown threshold
        let mut damaged = heavy.clone();
        damaged.hp = 30;
        let t_damaged = compute_knockdown_threshold(&damaged, &EnemyState::Stalk);
        assert!(t_damaged < t_heavy);

        // Lower stamina reduces knockdown threshold
        let mut tired = heavy.clone();
        tired.stats.stamina = 20;
        let t_tired = compute_knockdown_threshold(&tired, &EnemyState::Stalk);
        assert!(t_tired < t_heavy);

        // Off-balance stances (Telegraph / Stagger) are easier to knock down than Guard / Stalk
        let t_guard = compute_knockdown_threshold(&heavy, &EnemyState::Guard { remaining_ticks: 4 });
        let t_telegraph =
            compute_knockdown_threshold(&heavy, &EnemyState::Telegraph { remaining_ticks: 4 });
        let t_stagger = compute_knockdown_threshold(
            &heavy,
            &EnemyState::Stagger {
                remaining_ticks: 10,
                reaction: HitReactionKind::SnapBack,
            },
        );
        assert!(t_stagger < t_telegraph && t_telegraph < t_heavy && t_heavy < t_guard);
    }

    #[test]
    fn push_kick_slides_then_knocks_down_based_on_impulse_threshold_and_collision_trip() {
        use crate::combat::{
            can_escape, ARENA_HALF_EXTENT_M, KNOCKDOWN_DURATION_TICKS,
            KNOCKDOWN_GETUP_STAMINA_COST,
        };

        // 1. Fresh heavy Engager in Recover (stable enough against normal push kick in open space)
        //    gets pushed back and stays upright in Stagger::Knockback.
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let mut heavy =
            crate::state::Enemy::new(1, "HeavyFresh", Vec2::new(1.0, 0.0), 100, EnemyRole::Engager);
        heavy.state = EnemyState::Recover { remaining_ticks: 5 };
        let mut world_upright = SimulationWorld::new(player.clone(), vec![heavy]);
        world_upright.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        for _ in 0..6 {
            world_upright.step_tick();
        }
        assert!(
            !matches!(world_upright.enemies[0].state, EnemyState::Knockdown { .. }),
            "Fresh heavy Engager in open space should stay upright after normal PushKick, got {:?}",
            world_upright.enemies[0].state
        );

        // 2. Weakened/lightweight Flanker or Telegraph counter-hit slides backward first,
        //    then falls into EnemyState::Knockdown, unlocks ESCAPE, and stands back up spending stamina.
        let mut flanker =
            crate::state::Enemy::new(1, "Flanker", Vec2::new(1.0, 0.0), 80, EnemyRole::Flanker);
        flanker.state = EnemyState::Telegraph { remaining_ticks: 4 };
        let mut world_kd = SimulationWorld::new(player.clone(), vec![flanker]);
        world_kd.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(
            matches!(
                world_kd.enemies[0].state,
                EnemyState::Stagger {
                    reaction: HitReactionKind::Knockback,
                    ..
                }
            ),
            "PushKick must start in Stagger(Knockback) before falling"
        );
        let pos_after_hit = world_kd.enemies[0].pos.x;

        let mut entered_knockdown = false;
        for _ in 0..5 {
            world_kd.step_tick();
            if matches!(world_kd.enemies[0].state, EnemyState::Knockdown { .. }) {
                entered_knockdown = true;
                break;
            }
        }
        assert!(
            entered_knockdown,
            "Overpowered PushKick must transition into Knockdown after sliding, got {:?}",
            world_kd.enemies[0].state
        );
        assert!(
            world_kd.enemies[0].pos.x > pos_after_hit + 0.10,
            "Enemy should visibly slide backward before/while falling"
        );
        assert!(
            can_escape(&world_kd.player, &world_kd.enemies),
            "Knocked-down enemy must satisfy ESCAPE incapacitation condition"
        );

        // Advance through full Knockdown duration -> enemy gets up into Recover and spends stamina
        let stamina_before_getup = world_kd.enemies[0].stats.stamina;
        for _ in 0..(KNOCKDOWN_DURATION_TICKS + 1) {
            world_kd.step_tick();
            if matches!(world_kd.enemies[0].state, EnemyState::Recover { .. }) {
                break;
            }
        }
        assert!(
            matches!(world_kd.enemies[0].state, EnemyState::Recover { .. }),
            "Enemy should recover after Knockdown expires, got {:?}",
            world_kd.enemies[0].state
        );
        assert_eq!(
            world_kd.enemies[0].stats.stamina,
            stamina_before_getup.saturating_sub(KNOCKDOWN_GETUP_STAMINA_COST)
        );
        assert!(world_kd.is_healthy());

        // 3. Collision trip: the SAME fresh heavy Engager who stayed upright in open space
        //    trips into Knockdown when pushed into the arena wall.
        let wall_player =
            crate::state::Player::new(Vec2::new(ARENA_HALF_EXTENT_M - 1.2, 0.0), 0.0, 100);
        let mut wall_heavy = crate::state::Enemy::new(
            1,
            "WallHeavy",
            Vec2::new(ARENA_HALF_EXTENT_M - 0.2, 0.0),
            100,
            EnemyRole::Engager,
        );
        wall_heavy.state = EnemyState::Recover { remaining_ticks: 5 };
        let mut world_trip = SimulationWorld::new(wall_player, vec![wall_heavy]);
        world_trip.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        let mut tripped_on_wall = false;
        for _ in 0..4 {
            world_trip.step_tick();
            if matches!(world_trip.enemies[0].state, EnemyState::Knockdown { .. }) {
                tripped_on_wall = true;
                break;
            }
        }
        assert!(
            tripped_on_wall,
            "Heavy Engager pushed into arena wall should trip into Knockdown, got {:?}",
            world_trip.enemies[0].state
        );
        assert!(world_trip.is_healthy());
    }

    #[test]
    fn enemy_stops_at_attack_range_and_pauses_with_reactions_when_strike_starts() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let enemy =
            crate::state::Enemy::new(1, "Engager", Vec2::new(2.2, 0.0), 100, EnemyRole::Engager);
        let mut world = SimulationWorld::new(player, vec![enemy]);

        let res = world.run_until_decision(20);
        assert_eq!(
            res.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        let dist_at_pause = world.player.pos.distance(world.enemies[0].pos);
        assert!(
            dist_at_pause <= MELEE_RANGE_M && dist_at_pause >= STRIKE_APPROACH_DISTANCE_M - 1e-3,
            "Advancing enemy must stop inside MELEE_RANGE_M without crowding past STRIKE_APPROACH_DISTANCE_M, got {dist_at_pause:.3}m"
        );
        assert!(
            matches!(world.enemies[0].state, EnemyState::Telegraph { .. }),
            "Enemy reaching melee range must stop advancing and begin Telegraph, got {:?}",
            world.enemies[0].state
        );

        world.enemies[0].state = EnemyState::Telegraph { remaining_ticks: 1 };
        let strike_step = world.step_tick();
        assert!(
            matches!(world.enemies[0].state, EnemyState::Strike { .. }),
            "Enemy must transition into Strike"
        );
        assert_eq!(
            strike_step.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 }),
            "Enemy starting Strike motion must pause for player reaction"
        );
        let cmds = world.available_commands();
        assert!(
            cmds.contains(&PlayerCommand::GuardCounter)
                && cmds.contains(&PlayerCommand::ParrySlip {
                    dir: Direction::Left
                }),
            "Defensive reaction commands must be available when enemy strike starts, got {cmds:?}"
        );
    }

    #[test]
    fn close_range_strike_within_elbow_range_enables_uppercut_combo_and_bonus() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut close_enemy = crate::state::Enemy::new(
            1,
            "CloseTarget",
            Vec2::new(0.85, 0.0),
            100,
            EnemyRole::Circler,
        );
        close_enemy.state = EnemyState::Recover {
            remaining_ticks: 10,
        };
        let mut world = SimulationWorld::new(player, vec![close_enemy]);

        world.apply_command(PlayerCommand::Strike {
            target_id: 1,
            zone: StrikeZone::High,
        });
        assert!(
            matches!(
                world.player.state,
                PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                    close_uppercut: true,
                    ..
                }))
            ),
            "Strike within Elbow range must automatically set close_uppercut = true"
        );
        world.step_tick();
        assert!(
            world
                .replay
                .frames()
                .iter()
                .any(|f| f.player_pose_label == "STRIKE_CLOSE"),
            "ReplayFrame must record STRIKE_CLOSE visual pose label for close-range uppercut combo"
        );

        let res = crate::combat::resolve_player_strike(
            &world.player,
            &mut world.enemies[0],
            StrikeZone::High,
            false,
        );
        assert_eq!(
            res,
            StrikeResolution::Hit {
                damage: StrikeZone::High.spec().damage + 6,
                stagger_ticks: StrikeZone::High.spec().stagger_ticks,
            }
        );
    }

    #[test]
    fn parry_slip_success_pivots_into_counterattack_range_and_pauses_for_options() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut enemy =
            crate::state::Enemy::new(1, "Striker", Vec2::new(1.30, 0.0), 100, EnemyRole::Engager);
        enemy.state = EnemyState::Telegraph { remaining_ticks: 5 };
        let mut world = SimulationWorld::new(player, vec![enemy]);

        // Player chooses ParrySlip at the start of enemy's 5-tick Telegraph
        world.apply_command(PlayerCommand::ParrySlip {
            dir: Direction::Left,
        });
        let res = world.run_until_decision(10);

        // Slip succeeds: enemy staggered, player unharmed, immediately paused in Observe for counterattack!
        assert_eq!(world.player.hp, 100, "Successful ParrySlip must avoid damage");
        assert!(
            matches!(world.enemies[0].state, EnemyState::Stagger { .. }),
            "Slipped enemy must enter Stagger, got {:?}",
            world.enemies[0].state
        );
        assert_eq!(world.player.state, PlayerState::Observe);
        assert_eq!(
            res.paused_at,
            Some(DecisionPoint::PlayerActionComplete),
            "Successful ParrySlip must immediately pause for counterattack selection"
        );
        let post_dist = world.player.pos.distance(world.enemies[0].pos);
        assert!(
            post_dist <= MELEE_RANGE_M && post_dist >= MIN_COMBAT_DISTANCE_M - 1e-4,
            "Post-slip counterattack position must stay inside MELEE_RANGE_M without overlapping, got {post_dist:.3}m"
        );
        let cmds = world.available_commands();
        assert!(
            cmds.contains(&PlayerCommand::Strike {
                target_id: 1,
                zone: StrikeZone::High
            }),
            "Counterattack strike options must be immediately available after ParrySlip without needing Approach, got {cmds:?}"
        );
        assert!(world.is_healthy());
    }

    #[test]
    fn close_in_on_staggered_enemy_unlocks_elbow_grapple_and_uppercut() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut enemy =
            crate::state::Enemy::new(1, "Target", Vec2::new(1.30, 0.0), 100, EnemyRole::Engager);
        // Fresh enemy at 1.30m: CloseIn must NOT be offered yet
        let world_fresh = SimulationWorld::new(player.clone(), vec![enemy.clone()]);
        assert!(
            !world_fresh
                .available_commands()
                .contains(&PlayerCommand::CloseIn { target_id: 1 }),
            "CloseIn should only unlock once the enemy is hit-stunned/knocked-down/recovering"
        );

        // Hit-stunned enemy at 1.30m: CloseIn IS offered
        enemy.state = EnemyState::Stagger {
            remaining_ticks: 16,
            reaction: HitReactionKind::SnapBack,
        };
        let mut world = SimulationWorld::new(player, vec![enemy]);
        let cmds_before = world.available_commands();
        assert!(
            cmds_before.contains(&PlayerCommand::CloseIn { target_id: 1 }),
            "CloseIn must be offered for staggered enemy outside clinch range, got {cmds_before:?}"
        );

        // Execute CloseIn -> closes cleanly to CLINCH_APPROACH_DISTANCE_M (0.78m) and pauses
        world.apply_command(PlayerCommand::CloseIn { target_id: 1 });
        let res = world.run_until_decision(10);
        assert!(res.paused_at.is_some());
        assert_eq!(world.player.state, PlayerState::Observe);

        let dist = world.player.pos.distance(world.enemies[0].pos);
        assert!(
            dist <= GRAPPLE_RANGE_M && dist >= MIN_COMBAT_DISTANCE_M - 1e-4,
            "CloseIn must bring player into Elbow/Grapple range without overlapping, got {dist:.3}m"
        );
        let cmds_after = world.available_commands();
        assert!(
            cmds_after.contains(&PlayerCommand::KravStrike {
                target_id: 1,
                technique: StrikeTechnique::Elbow,
            }),
            "Elbow strike must be unlocked after CloseIn"
        );
        assert!(
            cmds_after.contains(&PlayerCommand::Grapple { target_id: 1 }),
            "Grapple must be unlocked after CloseIn"
        );
        assert!(world.is_healthy());
    }

    #[test]
    fn groin_kick_bends_enemy_forward_and_unlocks_hammer_fist_nape_followup() {
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let mut enemy = Enemy::new(1, "Engager", Vec2::new(1.15, 0.0), 100, EnemyRole::Engager);
        enemy.state = EnemyState::Recover { remaining_ticks: 6 };
        let mut world = SimulationWorld::new(player, vec![enemy]);

        // Standing enemy: HammerFist to exposed nape must NOT be offered yet
        let cmds_before = world.available_commands();
        assert!(
            !cmds_before.contains(&PlayerCommand::KravStrike {
                target_id: 1,
                technique: StrikeTechnique::HammerFist,
            }),
            "HammerFist must only unlock once target is doubled over forward"
        );

        // Execute GroinKick -> target bends forward into GroinClutch stagger
        world.apply_command(PlayerCommand::KravStrike {
            target_id: 1,
            technique: StrikeTechnique::GroinKick,
        });
        let res = world.run_until_decision(20);
        assert!(res.paused_at.is_some());
        assert_eq!(world.player.state, PlayerState::Observe);
        assert!(
            matches!(
                world.enemies[0].state,
                EnemyState::Stagger {
                    reaction: HitReactionKind::GroinClutch,
                    ..
                }
            ),
            "GroinKick must put enemy into GroinClutch forward-bend stagger, got {:?}",
            world.enemies[0].state
        );
        let groin_impact = world.enemies[0].last_impact.expect("GroinKick impact recorded");
        assert!(
            groin_impact.height_factor <= -0.9,
            "GroinKick must record low/groin impact elevation (-1.0), got {}",
            groin_impact.height_factor
        );

        // HammerFist follow-up must now be unlocked immediately at the top of available attacks
        let cmds_after_groin = world.available_commands();
        assert!(
            cmds_after_groin.contains(&PlayerCommand::KravStrike {
                target_id: 1,
                technique: StrikeTechnique::HammerFist,
            }),
            "HammerFist follow-up must unlock immediately after GroinKick bends opponent forward"
        );

        let hp_before_hammer = world.enemies[0].hp;
        let pos_before_hammer = world.enemies[0].pos;
        world.apply_command(PlayerCommand::KravStrike {
            target_id: 1,
            technique: StrikeTechnique::HammerFist,
        });
        let _ = world.run_until_decision(20);
        assert!(
            world.enemies[0].hp <= hp_before_hammer - 30,
            "HammerFist nape smash must deal heavy follow-up damage: before={hp_before_hammer}, after={}",
            world.enemies[0].hp
        );
        assert!(
            matches!(
                world.enemies[0].state,
                EnemyState::Stagger {
                    reaction: HitReactionKind::DoubleOver,
                    ..
                }
            ),
            "HammerFist must keep enemy driven forward (DoubleOver), got {:?}",
            world.enemies[0].state
        );
        assert!(
            world.enemies[0].pos.distance(pos_before_hammer) < 0.25,
            "Downward HammerFist must not blow enemy backward horizontally (got {:.3}m)",
            world.enemies[0].pos.distance(pos_before_hammer)
        );
        assert!(world.is_healthy());
    }

    #[test]
    fn weapon_reach_and_guard_penetration_differentiate_unarmed_blunt_bladed_and_firearm() {
        // 1) Blunt (2.1m reach) hits at 1.85m while Unarmed (1.6m reach) misses out of range.
        let mut blunt_world = SimulationWorld::profiled_duel(
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Blunt),
            1.85,
        );
        blunt_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        blunt_world.step_tick();
        assert!(
            blunt_world.player.hp < 100,
            "Blunt weapon must connect at 1.85m"
        );
        assert!(blunt_world.is_healthy());

        let mut unarmed_world = SimulationWorld::profiled_duel(EnemyProfile::default(), 1.85);
        unarmed_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        unarmed_world.step_tick();
        assert_eq!(
            unarmed_world.player.hp, 100,
            "Unarmed strike must miss out of range at 1.85m"
        );

        // 2) Frontal GuardCounter cleanly blocks Unarmed, takes chip from Bladed, and fails vs Firearm.
        let mut blade_world = SimulationWorld::profiled_duel(
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Bladed),
            1.4,
        );
        blade_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        blade_world.apply_command(PlayerCommand::GuardCounter);
        blade_world.step_tick();
        assert_eq!(
            blade_world.player.hp,
            100 - EnemyWeapon::Bladed.spec().guard_chip_damage
        );
        assert!(blade_world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::EnemyAttackResolved {
                outcome: EnemyAttackOutcome::GuardPenetrated { chip_damage },
                ..
            } if chip_damage == EnemyWeapon::Bladed.spec().guard_chip_damage
        )));
        assert!(blade_world.is_healthy());

        let mut gun_world = SimulationWorld::profiled_duel(
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
            3.5,
        );
        gun_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        gun_world.apply_command(PlayerCommand::GuardCounter);
        gun_world.step_tick();
        assert_eq!(
            gun_world.player.hp,
            100 - EnemyWeapon::Firearm.spec().strike_damage,
            "Bare-handed GuardCounter must not block a Firearm shot"
        );
        assert!(gun_world.is_healthy());
    }

    #[test]
    fn firearm_ranged_threat_pauses_scales_telegraph_blocks_escape_and_allows_ranged_slip() {
        let untrained_gun = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Untrained,
            EnemyWeapon::Firearm,
        );
        let veteran_gun = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Veteran,
            EnemyWeapon::Firearm,
        );

        let mut world_u = SimulationWorld::profiled_duel(untrained_gun, 4.2);
        let mut world_v = SimulationWorld::profiled_duel(veteran_gun, 4.2);

        // Armed shooter at 4.2m blocks ESCAPE (unlike an unarmed enemy at 4.2m).
        assert!(!world_u.is_escape_unlocked());
        let unarmed_far = SimulationWorld::profiled_duel(EnemyProfile::default(), 4.2);
        assert!(unarmed_far.is_escape_unlocked());

        // Advancing 1 tick initiates ranged Telegraph + Active-Pause DecisionPoint.
        let step_u = world_u.step_tick();
        let step_v = world_v.step_tick();
        assert_eq!(
            step_u.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        assert_eq!(
            step_v.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 })
        );
        match (&world_u.enemies[0].state, &world_v.enemies[0].state) {
            (
                EnemyState::Telegraph {
                    remaining_ticks: t_u,
                },
                EnemyState::Telegraph {
                    remaining_ticks: t_v,
                },
            ) => {
                assert!(
                    t_u > t_v,
                    "Untrained shooter must have longer telegraph than Veteran ({t_u} vs {t_v})"
                );
            }
            other => panic!("expected both gunmen in Telegraph, got {other:?}"),
        }

        // Ranged ParrySlip dodges the shot without teleporting across the arena.
        world_v.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        world_v.apply_command(PlayerCommand::ParrySlip {
            dir: Direction::Left,
        });
        let slip_step = world_v.step_tick();
        assert_eq!(world_v.player.hp, 100);
        assert!(
            world_v.player.pos.distance(world_v.enemies[0].pos) > 3.0,
            "Ranged ParrySlip must sidestep off the line of fire instead of teleporting into melee"
        );
        assert_eq!(slip_step.paused_at, Some(DecisionPoint::PlayerActionComplete));
        assert!(world_v.is_healthy());
    }

    #[test]
    fn disarm_command_flow_strips_weapon_updates_snapshot_and_handles_resisted_path() {
        let firearm_profile = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Untrained,
            EnemyWeapon::Firearm,
        );

        // Out of disarm range (3.0m > 1.45m): Disarm is not offered.
        let far_world = SimulationWorld::profiled_duel(firearm_profile, 3.0);
        assert!(!far_world
            .available_commands()
            .contains(&PlayerCommand::Disarm { target_id: 1 }));

        // Inside disarm range (1.2m <= 1.45m): Disarm is offered and strips weapon to Unarmed.
        let mut world = SimulationWorld::profiled_duel(firearm_profile, 1.2);
        world.enemies[0].state = EnemyState::Stagger {
            remaining_ticks: 20,
            reaction: HitReactionKind::DoubleOver,
        };
        world.player.feint_primed = true;
        let disarm_cmd = PlayerCommand::Disarm { target_id: 1 };
        assert!(world.available_commands().contains(&disarm_cmd));
        let chance = world
            .command_success_chance_pct(&disarm_cmd)
            .expect("armed enemy must yield disarm probability");
        assert!(chance >= 85, "staggered feinted untrained shooter should have high disarm chance, got {chance}");

        world.apply_command(disarm_cmd.clone());
        let mut safety = 0;
        while !matches!(world.player.state, PlayerState::Observe) && safety < 25 {
            world.step_tick();
            safety += 1;
        }
        assert_eq!(world.enemies[0].profile.weapon, EnemyWeapon::Unarmed);
        assert!(!world.available_commands().contains(&disarm_cmd));
        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerDisarmResolved {
                target_id: 1,
                weapon_before: EnemyWeapon::Firearm,
                weapon_after: EnemyWeapon::Unarmed,
                resolution: DisarmResolution::Disarmed {
                    weapon: EnemyWeapon::Firearm,
                    ..
                },
                ..
            }
        )));
        let latest_frame = world.replay.frames().last().expect("replay frame recorded");
        assert_eq!(latest_frame.enemies[0].profile.weapon, EnemyWeapon::Unarmed);
        assert!(world.is_healthy());

        // Resisted disarm path against Veteran Grappler with Bladed weapon (force a high RNG roll).
        let hard_profile = EnemyProfile::new(
            CombatStyle::Grappler,
            SkillTier::Veteran,
            EnemyWeapon::Bladed,
        );
        let mut hard_world = SimulationWorld::profiled_duel(hard_profile, 1.1);
        // Find a deterministic rng_state whose next_roll_pct() returns > 95 (guaranteed resist).
        let mut seed = 1u64;
        loop {
            hard_world.rng_state = seed;
            let mut probe = hard_world.clone();
            if probe.next_roll_pct() > 95 {
                break;
            }
            seed += 1;
        }
        let hp_before = hard_world.player.hp;
        let res = hard_world.resolve_player_disarm_probabilistic(1, false);
        assert_eq!(
            res,
            DisarmResolution::Resisted {
                chip_damage: EnemyWeapon::Bladed.spec().disarm_resist_chip_damage
            }
        );
        assert_eq!(
            hard_world.player.hp,
            hp_before - EnemyWeapon::Bladed.spec().disarm_resist_chip_damage
        );
        assert_eq!(hard_world.enemies[0].profile.weapon, EnemyWeapon::Bladed);
        assert!(hard_world.is_healthy());
    }

    #[test]
    fn firearm_guard_counter_excluded_from_commands_displays_zero_and_never_blocks() {
        let firearm_profile = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Novice,
            EnemyWeapon::Firearm,
        );
        let mut base_world = SimulationWorld::profiled_duel(firearm_profile, 3.5);
        base_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };

        // Solo Firearm threat: GuardCounter must not be offered in Observe or Approach,
        // while ParrySlip remains available.
        let observe_cmds = base_world.available_commands();
        assert!(
            !observe_cmds.contains(&PlayerCommand::GuardCounter),
            "GuardCounter must not be offered against solo unguardable Firearm threat, got {observe_cmds:?}"
        );
        assert!(observe_cmds.contains(&PlayerCommand::ParrySlip {
            dir: Direction::Left
        }));

        let mut approach_world = base_world.clone();
        approach_world.apply_command(PlayerCommand::Approach { target_id: 1 });
        assert!(
            !approach_world
                .available_commands()
                .contains(&PlayerCommand::GuardCounter),
            "GuardCounter must not be offered during Approach when no active enemy is guardable"
        );

        // Displayed chance for GuardCounter must be 0% and match 0/200 actual blocks.
        assert_eq!(
            base_world.command_success_chance_pct(&PlayerCommand::GuardCounter),
            Some(0)
        );
        let expected_shot_dmg = enemy_strike_damage(&base_world.enemies[0]);
        let mut guard_blocks = 0usize;
        for seed in 1u64..=200 {
            let mut w = base_world.clone();
            w.rng_state = seed;
            w.apply_command(PlayerCommand::GuardCounter);
            w.step_tick();
            if w.player.hp == 100 {
                guard_blocks += 1;
            } else {
                assert_eq!(w.player.hp, 100 - expected_shot_dmg);
            }
        }
        assert_eq!(
            guard_blocks, 0,
            "GuardCounter must never block a Firearm shot (0% displayed == 0% actual)"
        );

        // ParrySlip displays defense_success_chance_pct (71% here) and rolls against that exact threshold.
        let slip_cmd = PlayerCommand::ParrySlip {
            dir: Direction::Left,
        };
        let displayed_slip = base_world
            .command_success_chance_pct(&slip_cmd)
            .expect("Firearm threat must report ParrySlip chance");
        assert!(displayed_slip > 0 && displayed_slip < 100);

        let mut slip_successes = 0usize;
        for seed in 1u64..=200 {
            let mut w = base_world.clone();
            w.rng_state = seed;
            let mut probe = w.clone();
            let roll = probe.next_roll_pct();
            w.apply_command(slip_cmd.clone());
            w.step_tick();
            let succeeded = w.player.hp == 100;
            assert_eq!(
                succeeded,
                roll <= displayed_slip,
                "ParrySlip resolution must match roll ({roll}) <= displayed chance ({displayed_slip}%)"
            );
            if succeeded {
                slip_successes += 1;
            }
        }
        assert!(
            slip_successes > 100 && slip_successes < 180,
            "ParrySlip empirical successes ({slip_successes}/200) should reflect displayed {displayed_slip}%"
        );
    }

    #[test]
    fn defense_displayed_chance_targets_imminent_attacker_and_matches_live_rolls() {
        fn find_seed_for_roll(target_roll: u8) -> u64 {
            let mut probe = SimulationWorld::profiled_duel(EnemyProfile::default(), 1.4);
            for seed in 1u64..=10_000 {
                probe.rng_state = seed;
                if probe.next_roll_pct() == target_roll {
                    return seed;
                }
            }
            panic!("could not find seed producing roll {target_roll}");
        }

        // 1) Imminent attacker priority: target_id is non-attacking Unarmed #1, while #2 attacks.
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let e1 = Enemy::new(1, "IdleTarget", Vec2::new(1.8, 0.0), 80, EnemyRole::Circler);
        let mut e2 = Enemy::new_with_profile(
            2,
            "VetBlade",
            Vec2::new(1.4, 0.2),
            80,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Bladed),
        );
        e2.state = EnemyState::Strike { remaining_ticks: 1 };
        let multi_world = SimulationWorld::new(player.clone(), vec![e1.clone(), e2.clone()]);
        assert_eq!(
            multi_world.primary_defense_threat_enemy().map(|e| e.id),
            Some(2),
            "Imminent Strike attacker must take precedence over idle player.target_id"
        );
        let expected_e2 = defense_success_chance_pct(
            &multi_world.player,
            &multi_world.enemies[1],
            multi_world.nearby_active_enemy_count(2.0),
        );
        assert_eq!(
            multi_world.command_success_chance_pct(&PlayerCommand::GuardCounter),
            Some(expected_e2)
        );
        assert_eq!(
            multi_world.command_success_chance_pct(&PlayerCommand::ParrySlip {
                dir: Direction::Left
            }),
            Some(expected_e2)
        );

        // When imminent attacker #2 is a telegraphing Firearm while target_id is idle Unarmed #1,
        // GuardCounter must report 0%.
        let mut gun_e2 = Enemy::new_with_profile(
            2,
            "Gunner",
            Vec2::new(3.5, 0.1),
            80,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
        );
        gun_e2.state = EnemyState::Telegraph { remaining_ticks: 2 };
        let gun_multi = SimulationWorld::new(player, vec![e1, gun_e2]);
        assert_eq!(
            gun_multi.primary_defense_threat_enemy().map(|e| e.id),
            Some(2)
        );
        assert_eq!(
            gun_multi.command_success_chance_pct(&PlayerCommand::GuardCounter),
            Some(0)
        );

        // 2) Mixed/Veteran/Bladed vs Thug/Untrained/Unarmed: exact threshold & multi-seed parity
        //    for both ParrySlip and GuardCounter.
        let vet_profile =
            EnemyProfile::new(CombatStyle::Mixed, SkillTier::Veteran, EnemyWeapon::Bladed);
        let untrained_profile = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Untrained,
            EnemyWeapon::Unarmed,
        );
        let mut vet_base = SimulationWorld::profiled_duel(vet_profile, 1.4);
        vet_base.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        let mut untrained_base = SimulationWorld::profiled_duel(untrained_profile, 1.4);
        untrained_base.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };

        let slip_cmd = PlayerCommand::ParrySlip {
            dir: Direction::Left,
        };
        let vet_chance = vet_base
            .command_success_chance_pct(&slip_cmd)
            .expect("veteran slip chance");
        let untrained_chance = untrained_base
            .command_success_chance_pct(&slip_cmd)
            .expect("untrained slip chance");
        assert_eq!(
            vet_base.command_success_chance_pct(&PlayerCommand::GuardCounter),
            Some(vet_chance)
        );
        assert!(
            vet_chance < untrained_chance,
            "Mixed/Veteran/Bladed ({vet_chance}%) must be harder to defend than Thug/Untrained ({untrained_chance}%)"
        );

        // Exact roll boundary tests (roll == vet_chance succeeds, roll == vet_chance + 1 fails).
        let pass_seed = find_seed_for_roll(vet_chance);
        let fail_seed = find_seed_for_roll(vet_chance + 1);

        let mut vet_slip_pass = vet_base.clone();
        vet_slip_pass.rng_state = pass_seed;
        vet_slip_pass.apply_command(slip_cmd.clone());
        vet_slip_pass.step_tick();
        assert_eq!(vet_slip_pass.player.hp, 100);
        assert!(matches!(
            vet_slip_pass.enemies[0].state,
            EnemyState::Stagger { .. }
        ));

        let mut vet_slip_fail = vet_base.clone();
        vet_slip_fail.rng_state = fail_seed;
        vet_slip_fail.apply_command(slip_cmd.clone());
        vet_slip_fail.step_tick();
        assert_eq!(
            vet_slip_fail.player.hp,
            100 - enemy_strike_damage(&vet_base.enemies[0])
        );
        assert!(matches!(
            vet_slip_fail.player.state,
            PlayerState::Stagger { .. }
        ));

        let mut vet_guard_pass = vet_base.clone();
        vet_guard_pass.rng_state = pass_seed;
        vet_guard_pass.apply_command(PlayerCommand::GuardCounter);
        vet_guard_pass.step_tick();
        assert_eq!(
            vet_guard_pass.player.hp,
            100 - EnemyWeapon::Bladed.spec().guard_chip_damage
        );

        let mut vet_guard_fail = vet_base.clone();
        vet_guard_fail.rng_state = fail_seed;
        vet_guard_fail.apply_command(PlayerCommand::GuardCounter);
        vet_guard_fail.step_tick();
        assert_eq!(
            vet_guard_fail.player.hp,
            100 - enemy_strike_damage(&vet_base.enemies[0])
        );
        assert!(matches!(
            vet_guard_fail.player.state,
            PlayerState::Stagger { .. }
        ));

        // 200-seed sweep proving Veteran actual defense/evasion rates drop below Untrained
        // and match displayed probabilities.
        let mut vet_slip_wins = 0usize;
        let mut vet_guard_wins = 0usize;
        let mut untrained_slip_wins = 0usize;
        let mut untrained_guard_wins = 0usize;
        for seed in 1u64..=200 {
            let mut ws_v = vet_base.clone();
            ws_v.rng_state = seed;
            ws_v.apply_command(slip_cmd.clone());
            ws_v.step_tick();
            if ws_v.player.hp == 100 {
                vet_slip_wins += 1;
            }

            let mut wg_v = vet_base.clone();
            wg_v.rng_state = seed;
            wg_v.apply_command(PlayerCommand::GuardCounter);
            wg_v.step_tick();
            if wg_v.player.hp == 100 - EnemyWeapon::Bladed.spec().guard_chip_damage {
                vet_guard_wins += 1;
            }

            let mut ws_u = untrained_base.clone();
            ws_u.rng_state = seed;
            ws_u.apply_command(slip_cmd.clone());
            ws_u.step_tick();
            if ws_u.player.hp == 100 {
                untrained_slip_wins += 1;
            }

            let mut wg_u = untrained_base.clone();
            wg_u.rng_state = seed;
            wg_u.apply_command(PlayerCommand::GuardCounter);
            wg_u.step_tick();
            if wg_u.player.hp == 100 {
                untrained_guard_wins += 1;
            }
        }
        assert_eq!(
            vet_slip_wins, vet_guard_wins,
            "Same defense_success_chance_pct roll must produce identical success counts across identical seeds"
        );
        assert!(
            vet_slip_wins < untrained_slip_wins && vet_guard_wins < untrained_guard_wins,
            "Veteran actual defense/evasion successes ({vet_slip_wins}/200) must be lower than Untrained ({untrained_slip_wins}/200)"
        );
        assert!(
            vet_slip_wins > 60 && vet_slip_wins < 120,
            "Veteran empirical wins ({vet_slip_wins}/200) should track displayed {vet_chance}%"
        );

        // 3) Grapple defense parity: GuardCounter displays 0%, ParrySlip rolls defense_success_chance_pct.
        let mut grapple_world = SimulationWorld::profiled_duel(
            EnemyProfile::new(
                CombatStyle::Grappler,
                SkillTier::Veteran,
                EnemyWeapon::Unarmed,
            ),
            0.75,
        );
        grapple_world.enemies[0].state = EnemyState::Grapple { remaining_ticks: 1 };
        assert_eq!(
            grapple_world.command_success_chance_pct(&PlayerCommand::GuardCounter),
            Some(0)
        );
        let grapple_slip_chance = grapple_world
            .command_success_chance_pct(&slip_cmd)
            .expect("grapple slip chance");

        let mut g_pass = grapple_world.clone();
        g_pass.rng_state = find_seed_for_roll(grapple_slip_chance);
        g_pass.apply_command(slip_cmd.clone());
        g_pass.step_tick();
        assert_eq!(g_pass.player.hp, 100);

        let mut g_fail = grapple_world.clone();
        g_fail.rng_state = find_seed_for_roll(grapple_slip_chance + 1);
        g_fail.apply_command(slip_cmd);
        g_fail.step_tick();
        assert_eq!(
            g_fail.player.hp,
            100 - enemy_grapple_damage(&grapple_world.enemies[0])
        );
    }

    #[test]
    fn disarm_stamina_consistency_neutralized_target_and_mid_windup_out_of_range() {
        let gun_profile = EnemyProfile::new(
            CombatStyle::Thug,
            SkillTier::Novice,
            EnemyWeapon::Firearm,
        );

        // 1) Stamina deduction happens after the roll: at stamina=35 (just above <30 penalty),
        //    a roll equal to displayed chance must still succeed, then deduct DISARM_STAMINA_COST.
        let mut stamina_world = SimulationWorld::profiled_duel(gun_profile, 1.2);
        stamina_world.player.stats.stamina = 35;
        stamina_world.enemies[0].state = EnemyState::Stagger {
            remaining_ticks: 20,
            reaction: HitReactionKind::DoubleOver,
        };
        let disarm_cmd = PlayerCommand::Disarm { target_id: 1 };
        let displayed_chance = stamina_world
            .command_success_chance_pct(&disarm_cmd)
            .expect("disarm chance");
        let mut seed = 1u64;
        loop {
            let mut probe = stamina_world.clone();
            probe.rng_state = seed;
            if probe.next_roll_pct() == displayed_chance {
                break;
            }
            seed += 1;
        }
        stamina_world.rng_state = seed;
        stamina_world.apply_command(disarm_cmd.clone());
        for _ in 0..DISARM_WINDUP_TICKS {
            stamina_world.step_tick();
        }
        assert_eq!(
            stamina_world.enemies[0].profile.weapon,
            EnemyWeapon::Unarmed,
            "Disarm roll at displayed boundary ({displayed_chance}%) must succeed before stamina drops below 30"
        );
        assert_eq!(
            stamina_world.player.stats.stamina,
            35 - DISARM_STAMINA_COST
        );
        assert!(stamina_world.is_healthy());

        // 2) Neutralized target: Disarm is not offered, chance is None, direct resolution returns OutOfRange cleanly.
        let mut dead_world = SimulationWorld::profiled_duel(gun_profile, 1.1);
        dead_world.enemies[0].hp = 0;
        dead_world.enemies[0].state = EnemyState::Neutralized;
        assert!(!dead_world.available_commands().contains(&disarm_cmd));
        assert_eq!(dead_world.command_success_chance_pct(&disarm_cmd), None);
        let dead_res = dead_world.resolve_player_disarm_probabilistic(1, false);
        assert_eq!(dead_res, DisarmResolution::OutOfRange);
        assert_eq!(dead_world.player.hp, 100);
        assert_eq!(dead_world.enemies[0].state, EnemyState::Neutralized);
        assert!(dead_world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerDisarmResolved {
                target_id: 1,
                resolution: DisarmResolution::OutOfRange,
                ..
            }
        )));
        assert!(dead_world.is_healthy());

        // 3) Target moves outside disarm_range_m mid-windup (during the 4-tick Disarm windup) -> OutOfRange.
        let mut windup_world = SimulationWorld::profiled_duel(gun_profile, 1.2);
        windup_world.enemies[0].state = EnemyState::Recover {
            remaining_ticks: 10,
        };
        windup_world.apply_command(disarm_cmd);
        windup_world.step_tick();
        windup_world.step_tick();
        // Enemy escapes beyond Firearm disarm_range_m (1.45m) before windup completes.
        windup_world.enemies[0].pos = Vec2::new(2.5, 0.0);
        windup_world.step_tick();
        windup_world.step_tick();
        assert_eq!(
            windup_world.enemies[0].profile.weapon,
            EnemyWeapon::Firearm,
            "Enemy outside disarm_range_m when windup ends must keep weapon"
        );
        assert_eq!(
            windup_world.player.hp, 100,
            "Mid-windup OutOfRange Disarm must not inflict resist chip damage"
        );
        assert!(windup_world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerDisarmResolved {
                target_id: 1,
                weapon_before: EnemyWeapon::Firearm,
                weapon_after: EnemyWeapon::Firearm,
                resolution: DisarmResolution::OutOfRange,
                ..
            }
        )));
        assert!(windup_world.is_healthy());
    }

    #[test]
    fn profiled_1v3_combat_stays_healthy_without_anomalies() {
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let enemies = vec![
            Enemy::new_with_profile(
                1,
                "BoxerEngager",
                Vec2::new(2.0, 0.1),
                80,
                EnemyRole::Engager,
                EnemyProfile::new(CombatStyle::Boxer, SkillTier::Veteran, EnemyWeapon::Unarmed),
            ),
            Enemy::new_with_profile(
                2,
                "KnifeFlanker",
                Vec2::new(1.7, 2.2),
                70,
                EnemyRole::Flanker,
                EnemyProfile::new(
                    CombatStyle::Kickboxer,
                    SkillTier::Trained,
                    EnemyWeapon::Bladed,
                ),
            ),
            Enemy::new_with_profile(
                3,
                "GunCircler",
                Vec2::new(3.8, -1.6),
                75,
                EnemyRole::Circler,
                EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
            ),
        ];
        let mut world = SimulationWorld::new(player, enemies);
        for step in 0..18 {
            if world.outcome != GameOutcome::Ongoing {
                break;
            }
            let cmds = world.available_commands();
            assert!(!cmds.is_empty());
            let choice = cmds[step % cmds.len()].clone();
            world.apply_command(choice);
            world.run_until_decision(12);
        }
        assert!(
            world.is_healthy(),
            "profiled 1v3 scenario must stay healthy, got anomalies: {:?}",
            world.anomalies()
        );
    }

    #[test]
    fn exit_discovery_requires_fov_scan_and_clear_los_before_move_toward_exit_unlocks() {
        use crate::terrain::{ObstacleKind, ObstacleRect, TerrainPreset};

        // 1) RoomWithDoor: exit starts behind player (undiscovered); TurnHead::Back discovers it.
        let mut room = SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::RoomWithDoor);
        assert!(!room.terrain.exits[0].discovered);
        assert!(!room
            .available_commands()
            .contains(&PlayerCommand::MoveTowardExit { exit_id: 1 }));

        // Issuing MoveTowardExit on an undiscovered exit must be ignored.
        let pos_before = room.player.pos;
        room.apply_command(PlayerCommand::MoveTowardExit { exit_id: 1 });
        assert_eq!(room.player.pos, pos_before);
        assert_eq!(room.player.state, PlayerState::Observe);

        // Scan backward to face the West doorway.
        room.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Back,
        });
        for _ in 0..3 {
            room.step_tick();
        }
        assert!(
            room.terrain.exits[0].discovered,
            "RoomWithDoor exit must be discovered after TurnHead::Back brings it into IN_FOV + LOS"
        );
        assert!(room
            .available_commands()
            .contains(&PlayerCommand::MoveTowardExit { exit_id: 1 }));
        assert!(room.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::ExitDiscovered { exit_id: 1, .. }
        )));
        assert!(room
            .replay
            .frames()
            .last()
            .unwrap()
            .discovered_exit_ids
            .contains(&1));
        assert!(room.is_healthy());

        // 2) AlleyDeadEnd: exit starts outside ±55° FOV; TurnHead::Right discovers it.
        let mut alley =
            SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::AlleyDeadEnd);
        assert!(!alley.terrain.exits[0].discovered);
        alley.apply_command(PlayerCommand::TurnHead {
            dir: Direction::Right,
        });
        for _ in 0..3 {
            alley.step_tick();
        }
        assert!(
            alley.terrain.exits[0].discovered,
            "AlleyDeadEnd exit must be discovered after TurnHead::Right scans down the alley"
        );
        assert!(alley.is_healthy());

        // 3) LOS occlusion prevents exit discovery even when facing directly toward the exit.
        let mut occluded_terrain = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        occluded_terrain.obstacles.push(ObstacleRect::new(
            99,
            "Partition Wall",
            ObstacleKind::Wall,
            Vec2::new(-2.6, -1.0),
            Vec2::new(-2.2, 1.0),
            2.8,
            true,
            true,
        ));
        let player = crate::state::Player::new(Vec2::new(-0.8, 0.0), 180.0, 100);
        let enemy = Enemy::new(1, "Engager", Vec2::new(1.5, 0.0), 80, EnemyRole::Engager);
        let occluded_world = SimulationWorld::new_with_terrain(player, vec![enemy], occluded_terrain);
        assert!(
            !occluded_world.terrain.exits[0].discovered,
            "blocks_los obstacle between player and exit must block discovery even when facing exit"
        );
        assert!(occluded_world.is_healthy());
    }

    #[test]
    fn walls_furniture_and_pillars_block_movement_recoil_slip_and_trigger_knockback_wall_trip() {
        use crate::terrain::TerrainPreset;

        // 1) RoomWithDoor: Disengage, Approach, and ParrySlip must stay within walls and outside furniture.
        let mut room = SimulationWorld::preset_scenario_with_terrain(1, TerrainPreset::RoomWithDoor);
        // Position player near East wall facing West, then Disengage backward into East wall.
        room.player.pos = Vec2::new(3.6, 0.0);
        room.player.look_angle_deg = 180.0;
        room.apply_command(PlayerCommand::Disengage);
        assert!(
            room.player.pos.x <= 4.25 - ENTITY_COLLISION_RADIUS_M + 1e-3,
            "Disengage must be stopped by East wall, got x={}",
            room.player.pos.x
        );
        assert!(room.is_healthy());

        // 2) Knockback slide colliding with a room wall triggers COLLISION_TRIP_THRESHOLD_FACTOR knockdown.
        let terrain = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        let mut player = crate::state::Player::new(Vec2::new(2.0, 0.0), 0.0, 100);
        player.target_id = Some(1);
        player.stats.strength = 62;
        // Heavy enemy placed near East wall (x=4.25): normal open-ground threshold exceeds push-kick impulse,
        // but colliding with the wall lowers the threshold via COLLISION_TRIP_THRESHOLD_FACTOR.
        let mut enemy = Enemy::new(1, "HeavyNearWall", Vec2::new(3.25, 0.0), 100, EnemyRole::Engager);
        enemy.stats.weight_kg = 92;
        enemy.state = EnemyState::Recover { remaining_ticks: 10 };
        let mut wall_world = SimulationWorld::new_with_terrain(player, vec![enemy], terrain);
        let res = wall_world.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(matches!(res, StrikeResolution::Hit { .. }));
        for _ in 0..8 {
            wall_world.step_tick();
            if matches!(wall_world.enemies[0].state, EnemyState::Knockdown { .. }) {
                break;
            }
        }
        assert!(
            matches!(wall_world.enemies[0].state, EnemyState::Knockdown { .. }),
            "PushKick into RoomWithDoor wall must trip enemy into Knockdown, got {:?}",
            wall_world.enemies[0].state
        );
        assert!(wall_world.enemies[0].pos.x <= 4.25 - ENTITY_COLLISION_RADIUS_M + 1e-3);
        assert!(wall_world.is_healthy());
    }

    #[test]
    fn firearm_line_of_fire_blocked_by_cover_and_gunman_repositions_for_los() {
        use crate::terrain::TerrainPreset;

        // Place player and Firearm enemy on opposite sides of the Concrete Pillar in AlleyDeadEnd
        // (`x: 0.40..1.20, y: 0.95..1.75`).
        let terrain = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        let player = crate::state::Player::new(Vec2::new(-0.8, 1.35), 0.0, 100);
        let gunman = Enemy::new_with_profile(
            1,
            "Gunman",
            Vec2::new(2.4, 1.35),
            80,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
        );
        assert!(
            !terrain.has_line_of_sight(gunman.pos, player.pos),
            "pillar must block initial line of fire"
        );

        // 1) A Firearm Strike behind cover is intercepted by cover with 0 damage.
        let mut strike_world =
            SimulationWorld::new_with_terrain(player.clone(), vec![gunman.clone()], terrain.clone());
        strike_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        strike_world.step_tick();
        assert_eq!(strike_world.player.hp, 100, "cover must block firearm damage");
        assert!(strike_world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::EnemyAttackResolved {
                enemy_id: 1,
                outcome: EnemyAttackOutcome::BlockedByCover,
                ..
            }
        )));
        assert!(strike_world.is_healthy());

        // 2) Starting in Stalk behind cover, the gunman must not telegraph blindly into the pillar;
        //    instead they reposition until LOS clears, then enter Telegraph.
        let mut repo_world = SimulationWorld::new_with_terrain(player, vec![gunman], terrain);
        let start_pos = repo_world.enemies[0].pos;
        repo_world.step_tick();
        assert!(
            !matches!(repo_world.enemies[0].state, EnemyState::Telegraph { .. }),
            "gunman behind cover must not telegraph without line of fire"
        );
        let mut acquired_los_and_aimed = false;
        for _ in 0..20 {
            repo_world.step_tick();
            if repo_world
                .terrain
                .has_line_of_sight(repo_world.enemies[0].pos, repo_world.player.pos)
                && matches!(repo_world.enemies[0].state, EnemyState::Telegraph { .. })
            {
                acquired_los_and_aimed = true;
                break;
            }
        }
        assert!(
            repo_world.enemies[0].pos.distance(start_pos) > 0.3,
            "gunman must physically move to clear cover"
        );
        assert!(
            acquired_los_and_aimed,
            "gunman must reposition around pillar to acquire clear LOS and enter Telegraph"
        );
        assert!(repo_world.is_healthy());
    }

    #[test]
    fn enemy_body_blocks_exit_path_until_opened_by_push_kick_groin_kick_parry_slip_or_neutralize() {
        use crate::terrain::TerrainPreset;

        // RoomWithDoor: exit at (-4.05, 0.0). Player at (-1.5, 0.0) facing West (180 deg) so exit is discovered.
        // Blocker #1 stands directly on the doorway corridor at (-2.7, 0.0); Enemy #2 stands far East at (3.0, 0.0)
        // so neutralizing Blocker #1 does not immediately trigger VictoryAllNeutralized.
        let make_blocked_world = || {
            let terrain = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
            let mut player = crate::state::Player::new(Vec2::new(-1.5, 0.0), 180.0, 100);
            player.target_id = Some(1);
            let blocker = Enemy::new(1, "DoorBlocker", Vec2::new(-2.7, 0.0), 80, EnemyRole::Engager);
            let rear = Enemy::new(2, "FarCircler", Vec2::new(3.0, 0.0), 80, EnemyRole::Circler);
            let world = SimulationWorld::new_with_terrain(player, vec![blocker, rear], terrain);
            assert!(world.terrain.exits[0].discovered);
            world
        };

        // 1) Active un-staggered blocker stops MoveTowardExit and logs ExitBlocked.
        let mut blocked = make_blocked_world();
        let start_pos = blocked.player.pos;
        blocked.apply_command(PlayerCommand::MoveTowardExit { exit_id: 1 });
        assert_eq!(blocked.player.pos, start_pos);
        assert_eq!(blocked.outcome, GameOutcome::Ongoing);
        assert!(blocked.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::ExitBlocked {
                exit_id: 1,
                blocker_enemy_id: Some(1),
                ..
            }
        )));
        assert!(blocked.is_healthy());

        // Helper: drive MoveTowardExit steps until escape victory or cap.
        let run_to_exit = |w: &mut SimulationWorld| {
            for _ in 0..8 {
                if w.outcome != GameOutcome::Ongoing {
                    break;
                }
                if matches!(w.player.state, PlayerState::Observe) {
                    w.apply_command(PlayerCommand::MoveTowardExit { exit_id: 1 });
                }
                w.step_tick();
            }
        };

        // 2) GroinKick stagger (>= 10 ticks) opens the path to VictoryEscape.
        let mut groin_world = make_blocked_world();
        groin_world.enemies[0].state = EnemyState::Recover { remaining_ticks: 5 };
        let res = groin_world.resolve_player_krav_strike(1, StrikeTechnique::GroinKick, false);
        assert!(matches!(res, StrikeResolution::Hit { .. }));
        assert!(groin_world.enemies[0].stagger_remaining() >= crate::combat::EXIT_BYPASS_STAGGER_TICKS);
        run_to_exit(&mut groin_world);
        assert_eq!(groin_world.outcome, GameOutcome::VictoryEscape);
        assert!(groin_world.is_healthy());

        // 3) PushKick opens the path (stagger/knockback) to VictoryEscape.
        let mut push_world = make_blocked_world();
        push_world.enemies[0].state = EnemyState::Recover { remaining_ticks: 5 };
        let res = push_world.resolve_player_krav_strike(1, StrikeTechnique::PushKick, false);
        assert!(matches!(res, StrikeResolution::Hit { .. }));
        run_to_exit(&mut push_world);
        assert_eq!(push_world.outcome, GameOutcome::VictoryEscape);
        assert!(push_world.is_healthy());

        // 4) ParrySlip pivots past & staggers the blocker (>= 10 ticks), opening the exit path.
        let mut slip_world = make_blocked_world();
        slip_world.enemies[0].state = EnemyState::Strike { remaining_ticks: 1 };
        // Pick deterministic seed guaranteeing ParrySlip success.
        let slip_cmd = PlayerCommand::ParrySlip {
            dir: Direction::Left,
        };
        let chance = slip_world
            .command_success_chance_pct(&slip_cmd)
            .expect("slip chance");
        let mut seed = 1u64;
        loop {
            let mut probe = slip_world.clone();
            probe.rng_state = seed;
            if probe.next_roll_pct() <= chance {
                break;
            }
            seed += 1;
        }
        slip_world.rng_state = seed;
        slip_world.apply_command(slip_cmd);
        slip_world.step_tick();
        assert!(
            slip_world.enemies[0].stagger_remaining() >= crate::combat::EXIT_BYPASS_STAGGER_TICKS
        );
        run_to_exit(&mut slip_world);
        assert_eq!(slip_world.outcome, GameOutcome::VictoryEscape);
        assert!(slip_world.is_healthy());

        // 5) Neutralizing the blocker opens the path to VictoryEscape (while enemy #2 remains active).
        let mut neut_world = make_blocked_world();
        neut_world.enemies[0].hp = 0;
        neut_world.enemies[0].state = EnemyState::Neutralized;
        run_to_exit(&mut neut_world);
        assert_eq!(neut_world.outcome, GameOutcome::VictoryEscape);
        assert!(neut_world.is_healthy());
    }

    #[test]
    fn terrain_victory_conditions_disable_abstract_4m_escape_on_exit_maps_but_preserve_open_field() {
        use crate::terrain::TerrainPreset;

        // 1) RoomWithDoor: being >4.5m away from an enemy does NOT unlock Escape.
        let room_terrain = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        let player = crate::state::Player::new(Vec2::new(-1.5, 0.0), 0.0, 100);
        let far_enemy = Enemy::new(1, "Far", Vec2::new(3.5, 0.0), 80, EnemyRole::Circler);
        let mut room = SimulationWorld::new_with_terrain(player, vec![far_enemy], room_terrain);
        assert!(room.player.pos.distance(room.enemies[0].pos) >= 4.5);
        assert!(
            !room.is_escape_unlocked(),
            "abstract 4m escape must be disabled on RoomWithDoor"
        );
        assert!(!room.available_commands().contains(&PlayerCommand::Escape));
        // Neutralizing all enemies still yields VictoryAllNeutralized.
        room.enemies[0].hp = 0;
        room.enemies[0].state = EnemyState::Neutralized;
        room.step_tick();
        assert_eq!(room.outcome, GameOutcome::VictoryAllNeutralized);

        // 2) AlleyDeadEnd: being >5m away does NOT unlock Escape; reaching discovered StreetEnd wins.
        let alley_terrain = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        let alley_player = crate::state::Player::new(Vec2::new(3.8, 0.0), 0.0, 100);
        let far_alley_enemy = Enemy::new(1, "Far", Vec2::new(-3.5, 0.0), 80, EnemyRole::Circler);
        let mut alley =
            SimulationWorld::new_with_terrain(alley_player, vec![far_alley_enemy], alley_terrain);
        assert!(alley.terrain.exits[0].discovered);
        assert!(alley.player.pos.distance(alley.enemies[0].pos) >= 6.0);
        assert!(!alley.is_escape_unlocked());
        for _ in 0..8 {
            if alley.outcome != GameOutcome::Ongoing {
                break;
            }
            if matches!(alley.player.state, PlayerState::Observe) {
                alley.apply_command(PlayerCommand::MoveTowardExit { exit_id: 1 });
            }
            alley.step_tick();
        }
        assert_eq!(alley.outcome, GameOutcome::VictoryEscape);
        assert!(alley.is_healthy());

        // 3) OpenField: legacy 4.0m distance escape remains active and wins with VictoryEscape.
        let open_player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        let open_far = Enemy::new(1, "Far", Vec2::new(4.5, 0.0), 80, EnemyRole::Circler);
        let mut open = SimulationWorld::new(open_player, vec![open_far]);
        assert!(open.is_escape_unlocked());
        assert!(open.available_commands().contains(&PlayerCommand::Escape));
        open.apply_command(PlayerCommand::Escape);
        assert_eq!(open.outcome, GameOutcome::VictoryEscape);
        assert!(open.is_healthy());
    }

    #[test]
    fn protracted_fight_attrition_escalates_stamina_drain_encirclement_and_attack_tempo() {
        use crate::combat::ATTRITION_GRACE_TICKS;
        use crate::terrain::TerrainPreset;

        // Place 2 Circlers + 1 Flanker in OpenField at mid/far distance so we can observe
        // attrition escalation past ATTRITION_GRACE_TICKS without player defeat.
        let player = crate::state::Player::new(Vec2::ZERO, 0.0, 500);
        let enemies = vec![
            Enemy::new(1, "CirclerA", Vec2::new(5.5, 0.5), 80, EnemyRole::Circler),
            Enemy::new(2, "CirclerB", Vec2::new(-5.5, -0.5), 80, EnemyRole::Circler),
        ];
        let mut world = SimulationWorld::new(player, enemies);
        let circler_initial_dist = world.player.pos.distance(world.enemies[0].pos);

        // Grace window (ticks 1..=30): attrition stays 0, Circlers remain passive, stamina regens cleanly.
        world.player.stats.stamina = 40;
        for _ in 0..ATTRITION_GRACE_TICKS {
            world.step_tick();
            assert_eq!(world.protracted_pressure(), 0);
        }
        assert_eq!(world.player.stats.stamina, 100, "full regen during grace ticks");
        assert!(
            (world.player.pos.distance(world.enemies[0].pos) - circler_initial_dist).abs() < 1e-3,
            "Circlers stay back during grace window"
        );

        // Advance well into protracted combat (ticks 31..=75): attrition escalates, Circlers close in,
        // and passive stamina drain activates at attrition >= 3.
        for _ in 0..45 {
            world.step_tick();
        }
        assert!(
            world.protracted_pressure() >= 3,
            "expected attrition >= 3 by tick {}, got {}",
            world.tick,
            world.protracted_pressure()
        );
        assert_eq!(
            world.replay.frames().last().unwrap().attrition_level,
            world.protracted_pressure()
        );
        assert!(
            world.player.pos.distance(world.enemies[0].pos) < circler_initial_dist - 1.5,
            "protracted fight must drive Circlers to close in and encircle"
        );

        // Measure stamina regen/drain at attrition >= 3: stamina should not recover and should passively drain.
        let stamina_before = world.player.stats.stamina;
        world.player.state = PlayerState::Observe;
        for _ in 0..8 {
            world.step_tick();
        }
        assert!(
            world.player.stats.stamina < stamina_before,
            "at attrition >= 3 stamina must passively drain instead of regenerating (before={stamina_before}, after={})",
            world.player.stats.stamina
        );

        // Verify all 3 terrain presets stay healthy through multi-tick scripted runs.
        for preset in TerrainPreset::ALL {
            let mut w = SimulationWorld::preset_scenario_with_terrain(3, preset);
            for step in 0..16 {
                if w.outcome != GameOutcome::Ongoing {
                    break;
                }
                let cmds = w.available_commands();
                assert!(!cmds.is_empty());
                let cmd = cmds[step % cmds.len()].clone();
                w.apply_command(cmd);
                w.run_until_decision(10);
            }
            assert!(
                w.is_healthy(),
                "multi-tick simulation on {preset:?} must remain healthy, got {:?}",
                w.anomalies()
            );
        }
    }

    #[test]
    fn wall_contact_enemy_push_and_diagonal_corner_entry_never_stick_or_penetrate() {
        use crate::terrain::TerrainPreset;

        // 1) AlleyDeadEnd: enemy near North Alley Wall (y=1.55) pushes player toward wall midline
        //    during diagonal movement & separation; neither entity may stick in the wall or fail is_healthy.
        let alley = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        let enemy_pos = Vec2::new(0.0, 1.55);
        let start = Vec2::new(-0.55, 1.50);
        let moved = move_with_terrain_collision(
            start,
            Vec2::new(0.35, 2.35),
            &[enemy_pos],
            MIN_COMBAT_DISTANCE_M,
            &alley,
        );
        assert!(
            alley.contains_bounds_with_eps(moved, 1e-4)
                && !alley.penetrates_any_movement_obstacle(moved, ENTITY_COLLISION_RADIUS_M, 1e-3),
            "diagonal wall+enemy collision must not penetrate North Alley Wall, got {moved:?}"
        );
        assert!(moved.y <= 1.95 - ENTITY_COLLISION_RADIUS_M + 1e-3);

        // Live SimulationWorld stress: player pinned beside North Alley Wall and enemy,
        // applying Disengage, ParrySlip, and Approach across ticks.
        let player = crate::state::Player::new(Vec2::new(-0.62, 1.60), -110.0, 100);
        let enemy = Enemy::new(1, "WallPin", Vec2::new(0.0, 1.55), 80, EnemyRole::Engager);
        let mut world = SimulationWorld::new_with_terrain(player, vec![enemy], alley.clone());
        world.apply_command(PlayerCommand::Disengage);
        assert!(world.player.pos.y <= 1.95 - ENTITY_COLLISION_RADIUS_M + 1e-3);
        assert!(world.is_healthy(), "anomalies: {:?}", world.anomalies());

        // 2) Diagonal corner entry against flush obstacles & room/alley corners.
        let room = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        let corner_probes = [
            (&room, Vec2::new(3.5, 2.5), Vec2::new(4.8, 3.8)), // NE room corner
            (&room, Vec2::new(-2.9, 2.6), Vec2::new(-1.8, 3.5)), // Side Counter + North Wall corner
            (&alley, Vec2::new(0.0, 1.4), Vec2::new(1.0, 2.3)), // Concrete Pillar + North Alley Wall
            (&alley, Vec2::new(2.0, -1.4), Vec2::new(3.0, -2.3)), // Alley Dumpster + South Alley Wall
        ];
        for (terrain, from, to) in corner_probes {
            let res = move_with_terrain_collision(from, to, &[], MIN_COMBAT_DISTANCE_M, terrain);
            assert!(
                terrain.contains_bounds_with_eps(res, 1e-4)
                    && !terrain.penetrates_any_movement_obstacle(
                        res,
                        ENTITY_COLLISION_RADIUS_M,
                        1e-3
                    ),
                "corner entry {from:?}->{to:?} on {:?} penetrated obstacle: {res:?}",
                terrain.preset
            );
        }
    }

    #[test]
    fn knockback_slide_triggers_wall_trip_only_on_actual_collision() {
        use crate::state::KnockbackSlide;
        use crate::terrain::TerrainPreset;

        // Configure a slide whose impulse is below open-ground knockdown threshold (0.30 < 0.36)
        // but above collision-trip threshold (0.30 >= 0.36 * 0.65 = 0.234), so ONLY a real
        // collision triggers Knockdown.
        let run_slide = |start: Vec2, vel: Vec2| -> SimulationWorld {
            let terrain = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
            let player = crate::state::Player::new(Vec2::new(-4.5, -1.2), 0.0, 100);
            let mut enemy = Enemy::new(1, "Slider", start, 100, EnemyRole::Circler);
            enemy.state = EnemyState::Stagger {
                remaining_ticks: 15,
                reaction: HitReactionKind::Knockback,
            };
            enemy.vel = vel;
            enemy.knockback_slide = Some(KnockbackSlide {
                impulse: 0.30,
                threshold: 0.36,
                slide_ticks: 0,
                collided_on_impact: false,
            });
            let mut world = SimulationWorld::new_with_terrain(player, vec![enemy], terrain);
            for _ in 0..8 {
                world.step_tick();
            }
            world
        };

        // (a) Parallel slide while touching North Alley Wall (y=1.65, distance_to == 0.30): NO trip.
        let parallel = run_slide(Vec2::new(-2.0, 1.65), Vec2::new(0.32, 0.0));
        assert!(
            !matches!(parallel.enemies[0].state, EnemyState::Knockdown { .. }),
            "parallel slide along North Alley Wall must not falsely trigger wall-trip Knockdown"
        );
        assert!(parallel.is_healthy());

        // (b) Slide moving away from North Alley Wall (y=1.65 -> -Y): NO trip.
        let away = run_slide(Vec2::new(-2.0, 1.65), Vec2::new(0.0, -0.32));
        assert!(
            !matches!(away.enemies[0].state, EnemyState::Knockdown { .. }),
            "slide moving away from wall must not falsely trigger wall-trip Knockdown"
        );
        assert!(away.is_healthy());

        // (c) Grazing pass around Concrete Pillar corner (0.40, 1.15) at 0.35m radial clearance
        //     (inside expanded AABB square corner 0.424m, outside true 0.30m circle radius): NO trip.
        //     Line x + y = 1.55 - 0.35*sqrt(2) ≈ 1.055 passes (0.40, 1.15) at exact distance 0.35m.
        let graze = run_slide(Vec2::new(0.0, 1.055), Vec2::new(0.28, -0.28));
        assert!(
            !matches!(graze.enemies[0].state, EnemyState::Knockdown { .. }),
            "non-colliding 0.35m corner graze must not falsely trigger wall-trip Knockdown"
        );
        assert!(graze.is_healthy());

        // (d) Direct collision into North Alley Wall (+Y): MUST trigger wall-trip Knockdown.
        let impact = run_slide(Vec2::new(-2.0, 1.50), Vec2::new(0.0, 0.35));
        assert!(
            matches!(impact.enemies[0].state, EnemyState::Knockdown { .. }),
            "actual wall collision during knockback slide must trigger wall-trip Knockdown"
        );
        assert!(impact.is_healthy());
    }

    #[test]
    fn exit_blocking_allows_wide_exit_bypass_and_passed_enemies_while_blocking_front_path() {
        use crate::terrain::TerrainPreset;

        // (a1) AlleyDeadEnd wide exit (x:5.30..6.50, y:-1.85..1.85): player already reached (6.40, -1.50)
        //      while enemy lags behind on opposite side at (4.50, 1.50) (exit.distance_to == 0.80 <= 0.85).
        let mut alley = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        alley.exits[0].discovered = true;
        let player_past = crate::state::Player::new(Vec2::new(6.40, -1.50), 0.0, 100);
        let far_side_enemy = Enemy::new(1, "FarSide", Vec2::new(4.50, 1.50), 80, EnemyRole::Circler);
        assert!(alley.exits[0].distance_to(far_side_enemy.pos) <= crate::combat::EXIT_PATH_BLOCK_RADIUS_M);
        assert_eq!(
            find_exit_blocking_enemy(
                player_past.pos,
                std::slice::from_ref(&far_side_enemy),
                &alley.exits[0],
                &alley
            ),
            None
        );
        assert!(has_reached_clear_exit(
            &player_past,
            std::slice::from_ref(&far_side_enemy),
            &alley
        ));
        assert!(can_escape_in_terrain(
            &player_past,
            std::slice::from_ref(&far_side_enemy),
            &alley
        ));

        // (a2) AlleyDeadEnd wide-exit bypass via MoveTowardExit along clear South lane while enemy
        //      guards the North lane at (5.40, 1.40).
        let bypass_player = crate::state::Player::new(Vec2::new(4.20, -1.40), 0.0, 100);
        let north_guard = Enemy::new(1, "NorthGuard", Vec2::new(5.40, 1.40), 80, EnemyRole::Circler);
        let mut bypass_world =
            SimulationWorld::new_with_terrain(bypass_player, vec![north_guard], alley.clone());
        for _ in 0..8 {
            if bypass_world.outcome != GameOutcome::Ongoing {
                break;
            }
            if matches!(bypass_world.player.state, PlayerState::Observe) {
                bypass_world.apply_command(PlayerCommand::MoveTowardExit { exit_id: 1 });
            }
            bypass_world.step_tick();
        }
        assert_eq!(bypass_world.outcome, GameOutcome::VictoryEscape);
        assert!(bypass_world.is_healthy());

        // (b) RoomWithDoor: player already inside doorway is not blocked by rear or wall-offset enemies.
        let mut room = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        room.exits[0].discovered = true;
        let player_deep_door = crate::state::Player::new(Vec2::new(-4.40, 0.0), 180.0, 100);
        let rear_enemy = Enemy::new(1, "Rear", Vec2::new(-2.80, 0.0), 80, EnemyRole::Circler);
        assert!(has_reached_clear_exit(
            &player_deep_door,
            &[rear_enemy],
            &room
        ));

        let player_south_door = crate::state::Player::new(Vec2::new(-4.05, -0.50), 180.0, 100);
        let north_wall_enemy =
            Enemy::new(1, "WallSide", Vec2::new(-3.95, 1.50), 80, EnemyRole::Circler);
        assert!(has_reached_clear_exit(
            &player_south_door,
            &[north_wall_enemy],
            &room
        ));

        // (c) Enemy directly in front of player along the doorway path still blocks!
        let player_approach = crate::state::Player::new(Vec2::new(-1.50, 0.0), 180.0, 100);
        let front_blocker = Enemy::new(1, "Front", Vec2::new(-2.70, 0.0), 80, EnemyRole::Engager);
        assert_eq!(
            find_exit_blocking_enemy(player_approach.pos, &[front_blocker], &room.exits[0], &room),
            Some(1)
        );
        let player_threshold = crate::state::Player::new(Vec2::new(-3.65, 0.0), 180.0, 100);
        let door_blocker = Enemy::new(1, "DoorGuard", Vec2::new(-4.25, 0.0), 80, EnemyRole::Engager);
        assert_eq!(
            find_exit_blocking_enemy(player_threshold.pos, &[door_blocker], &room.exits[0], &room),
            Some(1)
        );
    }

    #[test]
    fn terrain_los_revalidation_blocks_player_attacks_and_enemy_grapple_through_cover() {
        use crate::terrain::{ObstacleKind, ObstacleRect, TerrainPreset};

        let mut terrain = TerrainMap::from_preset(TerrainPreset::OpenField);
        // Thin solid partition wall between player (0.0, 0.0) and enemy (0.80, 0.0):
        // distance is 0.80m (inside melee, grapple, and disarm range), but blocks_los == true.
        terrain.obstacles.push(ObstacleRect::new(
            77,
            "ThinWall",
            ObstacleKind::Wall,
            Vec2::new(0.35, -1.5),
            Vec2::new(0.45, 1.5),
            2.8,
            true,
            true,
        ));
        let mut player = crate::state::Player::new(Vec2::ZERO, 0.0, 100);
        player.target_id = Some(1);
        let armed_enemy = Enemy::new_with_profile(
            1,
            "BehindWall",
            Vec2::new(0.80, 0.0),
            80,
            EnemyRole::Engager,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Bladed),
        );
        let mut world = SimulationWorld::new_with_terrain(player, vec![armed_enemy], terrain);
        assert!(!world.has_line_of_sight_to(world.enemies[0].pos));

        // Direct and probabilistic player strike, krav strike, grapple, and disarm must all fail cleanly.
        assert_eq!(
            world.resolve_player_strike(1, StrikeZone::High, false),
            StrikeResolution::OutOfRange
        );
        assert_eq!(
            world.resolve_player_strike_probabilistic(1, StrikeZone::Mid, false),
            StrikeResolution::OutOfRange
        );
        assert_eq!(
            world.resolve_player_krav_strike(1, StrikeTechnique::PalmHeel, false),
            StrikeResolution::OutOfRange
        );
        assert_eq!(
            world.resolve_player_krav_strike_probabilistic(1, StrikeTechnique::PushKick, false),
            StrikeResolution::OutOfRange
        );
        assert_eq!(world.resolve_player_grapple(1), GrappleResolution::OutOfRange);
        assert_eq!(
            world.resolve_player_grapple_probabilistic(1),
            GrappleResolution::OutOfRange
        );
        assert_eq!(world.resolve_player_disarm(1), DisarmResolution::OutOfRange);
        assert_eq!(
            world.resolve_player_disarm_probabilistic(1, false),
            DisarmResolution::OutOfRange
        );
        assert_eq!(world.enemies[0].hp, 80);
        assert_eq!(world.enemies[0].profile.weapon, EnemyWeapon::Bladed);
        assert_eq!(world.player.hp, 100);

        // Mid-windup LOS loss: start Disarm with clear LOS, move enemy behind ThinWall mid-windup;
        // completion must return OutOfRange with 0 resist chip damage and intact weapon.
        let mut mid_windup = SimulationWorld::new_with_terrain(
            crate::state::Player::new(Vec2::ZERO, 0.0, 100),
            vec![Enemy::new_with_profile(
                1,
                "Runner",
                Vec2::new(0.0, 0.80),
                80,
                EnemyRole::Circler,
                EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Bladed),
            )],
            world.terrain.clone(),
        );
        mid_windup.player.target_id = Some(1);
        assert!(mid_windup.has_line_of_sight_to(mid_windup.enemies[0].pos));
        mid_windup.apply_command(PlayerCommand::Disarm { target_id: 1 });
        mid_windup.step_tick();
        mid_windup.step_tick();
        mid_windup.enemies[0].pos = Vec2::new(0.80, 0.0);
        assert!(!mid_windup.has_line_of_sight_to(mid_windup.enemies[0].pos));
        mid_windup.step_tick();
        mid_windup.step_tick();
        assert_eq!(mid_windup.enemies[0].profile.weapon, EnemyWeapon::Bladed);
        assert_eq!(mid_windup.player.hp, 100);
        assert!(mid_windup.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::PlayerDisarmResolved {
                target_id: 1,
                resolution: DisarmResolution::OutOfRange,
                ..
            }
        )));
        assert!(mid_windup.is_healthy());

        // Enemy Grapple resolving across a blocks_los wall must be BlockedByCover with 0 damage.
        world.enemies[0].state = EnemyState::Grapple { remaining_ticks: 1 };
        world.step_tick();
        assert_eq!(world.player.hp, 100);
        assert!(world.combat_logs.iter().any(|e| matches!(
            e.event,
            CombatEvent::EnemyAttackResolved {
                enemy_id: 1,
                kind: EnemyAttackKind::Grapple,
                outcome: EnemyAttackOutcome::BlockedByCover,
                ..
            }
        )));
        assert!(world.is_healthy());
    }

    #[test]
    fn firearm_cover_exit_triggers_threat_pause_and_wall_grazing_steers_around_interior_pillar() {
        use crate::terrain::TerrainPreset;

        // (a) Firearm enemy within 5.0m (dist=3.2m > MELEE_RANGE_M) starts behind Concrete Pillar
        //     in AlleyDeadEnd (!has_los) while Staggered (so it does NOT emit a Telegraph windup).
        //     When knockback velocity carries it south into clear LOS on tick 1, symmetric
        //     prev_in_threat must detect the LOS opening and trigger InFovThreatStarted.
        let alley = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        let player = crate::state::Player::new(Vec2::new(-0.8, 1.35), 0.0, 100);
        let mut gunman = Enemy::new_with_profile(
            1,
            "CoverGunman",
            Vec2::new(2.4, 1.20),
            80,
            EnemyRole::Circler,
            EnemyProfile::new(CombatStyle::Thug, SkillTier::Novice, EnemyWeapon::Firearm),
        );
        gunman.state = EnemyState::Stagger {
            remaining_ticks: 10,
            reaction: HitReactionKind::Knockback,
        };
        gunman.vel = Vec2::new(0.0, -0.55);
        let mut world = SimulationWorld::new_with_terrain(player, vec![gunman], alley.clone());
        assert!(!world.has_line_of_sight_to(world.enemies[0].pos));
        let res = world.step_tick();
        assert!(
            world.has_line_of_sight_to(world.enemies[0].pos),
            "gunman must have cleared Concrete Pillar LOS on tick 1 (pos={:?})",
            world.enemies[0].pos
        );
        assert_eq!(
            res.paused_at,
            Some(DecisionPoint::InFovThreatStarted { enemy_id: 1 }),
            "symmetric prev_in_threat must pause immediately when occluded Firearm enters clear LOS"
        );
        assert!(world.is_healthy());

        // (b) Entity touching North Alley Wall (y=1.65) and West face of flush Concrete Pillar
        //     (x=0.10) steering East must select Concrete Pillar's SW corner (dx < 0, dy < 0)
        //     rather than selecting North Alley Wall and falling back to fixed +X-biased angles.
        let start = Vec2::new(0.10, 1.65);
        let target = Vec2::new(5.30, 1.65);
        let first_step = move_toward_target_with_sliding(start, target, 0.45, 0.0, &[], &alley);
        assert!(
            first_step.x < start.x - 0.02 && first_step.y < 1.30,
            "first step must steer toward Concrete Pillar's SW corner, got {first_step:?}"
        );
        let mut cur = first_step;
        for _ in 0..10 {
            cur = move_toward_target_with_sliding(cur, target, 0.45, 0.0, &[], &alley);
        }
        assert!(
            cur.x > 1.50,
            "wall-touching entity must steer cleanly around Concrete Pillar toward East target, ended at {cur:?}"
        );
        assert!(!alley.penetrates_any_movement_obstacle(cur, ENTITY_COLLISION_RADIUS_M, 1e-3));
    }
}
