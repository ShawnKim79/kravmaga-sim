//! Localization resource loader and formatting helpers (`en.json` / `ko.json`).

use std::fs;
use std::path::Path;

use game_core::combat::{DisarmResolution, GameOutcome, GrappleResolution, StrikeResolution};
use game_core::log::{
    AnomalyKind, CombatEvent, CombatLogEntry, EnemyAttackKind, EnemyAttackOutcome,
};
use game_core::state::{
    CombatStyle, DefenseState, Direction, EnemyRole, EnemyState, EnemyWeapon, EngagingState,
    OffenseState, PlayerState, SkillTier, StrikeTechnique, StrikeZone,
};
use game_core::terrain::{ExitKind, TerrainPreset};
use game_core::timeline::{DecisionPoint, PlayerCommand};
use serde::Deserialize;

const EN_EMBEDDED: &str = include_str!("../locales/en.json");
const KO_EMBEDDED: &str = include_str!("../locales/ko.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Locale {
    En,
    Ko,
}

impl Locale {
    pub fn toggle(self) -> Self {
        match self {
            Locale::En => Locale::Ko,
            Locale::Ko => Locale::En,
        }
    }

    pub fn from_arg(arg: &str) -> Option<Self> {
        match arg.to_ascii_lowercase().as_str() {
            "en" | "eng" | "english" => Some(Locale::En),
            "ko" | "kr" | "kor" | "korean" => Some(Locale::Ko),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LocaleStrings {
    pub fpv_title: String,
    pub timeline_title: String,
    pub menu_title: String,
    pub terrain_open: String,
    pub terrain_room: String,
    pub terrain_alley: String,
    pub terrain_status_line: String,
    pub exit_none: String,
    pub exit_undiscovered: String,
    pub exit_discovered_clear: String,
    pub exit_discovered_blocked: String,
    pub exit_kind_door: String,
    pub exit_kind_street: String,
    pub replay_terrain_line: String,
    pub replay_map_legend: String,
    pub in_fov_header: String,
    pub blind_radar_line: String,
    pub recent_cues_prefix: String,
    pub escape_unlocked: String,
    pub timeline_bar: String,
    pub dist_label: String,
    pub bearing_label: String,
    pub hp_label: String,
    pub replay_header: String,
    pub replay_title: String,
    pub replay_body_title: String,
    pub replay_empty: String,
    pub replay_player_line: String,
    pub replay_enemy_line: String,
    pub outcome_ongoing: String,
    pub outcome_all_neutralized: String,
    pub outcome_escape: String,
    pub outcome_subdued: String,
    pub dir_left: String,
    pub dir_right: String,
    pub dir_back: String,
    pub dir_front: String,
    pub zone_high: String,
    pub zone_mid: String,
    pub zone_low: String,
    pub tech_palm_heel: String,
    pub tech_push_kick: String,
    pub tech_groin_kick: String,
    pub tech_elbow: String,
    pub tech_hammer_fist: String,
    pub cmd_continue: String,
    pub cmd_wait: String,
    pub cmd_turn_head: String,
    pub cmd_select_target: String,
    pub cmd_approach: String,
    pub cmd_strike: String,
    pub cmd_krav_strike: String,
    pub cmd_feint: String,
    pub cmd_grapple: String,
    pub cmd_guard_counter: String,
    pub cmd_parry_slip: String,
    pub cmd_switch_defend: String,
    pub cmd_commit_original: String,
    pub cmd_disengage: String,
    pub cmd_escape: String,
    pub role_engager: String,
    pub role_flanker: String,
    pub role_circler: String,
    pub enemy_stalk: String,
    pub enemy_advance: String,
    pub enemy_guard: String,
    pub enemy_telegraph: String,
    pub enemy_strike: String,
    pub enemy_grapple: String,
    pub enemy_recover: String,
    pub enemy_stagger: String,
    pub enemy_knockdown: String,
    pub enemy_blocked: String,
    pub enemy_neutralized: String,
    pub player_observe: String,
    pub player_turn_head: String,
    pub player_target_select: String,
    pub player_approach: String,
    pub player_strike: String,
    pub player_krav_strike: String,
    pub player_feint: String,
    pub player_grapple: String,
    pub player_guard_counter: String,
    pub player_parry_slip: String,
    pub player_intercept_react: String,
    pub player_recovery: String,
    pub player_stagger: String,
    pub log_panel_title: String,
    pub health_status_healthy: String,
    pub health_status_anomaly: String,
    pub log_file_path_line: String,
    pub log_empty: String,
    pub anomaly_alert_prefix: String,
    pub anomaly_min_dist: String,
    pub anomaly_empty_cmds: String,
    pub anomaly_invalid_hp_player: String,
    pub anomaly_invalid_hp_enemy: String,
    pub anomaly_non_finite_player: String,
    pub anomaly_non_finite_enemy: String,
    pub anomaly_inconsistent_neutralized: String,
    pub log_init: String,
    pub log_cmd: String,
    pub log_player_state: String,
    pub log_enemy_state: String,
    pub log_player_strike: String,
    pub log_player_krav_strike: String,
    pub log_player_grapple: String,
    pub log_enemy_attack: String,
    pub log_decision: String,
    pub log_outcome: String,
    pub log_tick: String,
    pub log_anomaly: String,
    pub strike_res_hit: String,
    pub strike_res_counter: String,
    pub strike_res_guarded: String,
    pub res_out_of_range: String,
    pub grapple_res_clinched: String,
    pub enemy_atk_strike: String,
    pub enemy_atk_grapple: String,
    pub enemy_res_hit: String,
    pub enemy_res_blind_hit: String,
    pub enemy_res_guarded: String,
    pub enemy_res_slipped: String,
    pub decision_action_done: String,
    pub decision_fov_threat: String,
    pub decision_blind_cue: String,
    pub decision_intercept: String,
    pub state_code_turn_head: String,
    pub state_code_approach: String,
    pub state_code_strike: String,
    pub state_code_palm_heel: String,
    pub state_code_push_kick: String,
    pub state_code_groin_kick: String,
    pub state_code_elbow: String,
    pub state_code_feint: String,
    pub state_code_grapple: String,
    pub state_code_guard_counter: String,
    pub state_code_parry_slip: String,
    pub state_code_intercept_react: String,
    pub state_code_recovery: String,
    pub state_code_stagger: String,
    pub state_code_knockdown: String,
    pub state_code_advance: String,
    pub state_code_guard: String,
    pub state_code_telegraph: String,
    pub state_code_recover: String,
}

/// Holds both English and Korean resource bundles loaded from `locales/*.json`.
pub struct I18n {
    pub locale: Locale,
    en: LocaleStrings,
    ko: LocaleStrings,
}

impl I18n {
    pub fn load(initial: Locale) -> Self {
        let en = load_bundle("en.json", EN_EMBEDDED);
        let ko = load_bundle("ko.json", KO_EMBEDDED);
        Self {
            locale: initial,
            en,
            ko,
        }
    }

    pub fn toggle(&mut self) {
        self.locale = self.locale.toggle();
    }

    pub fn s(&self) -> &LocaleStrings {
        match self.locale {
            Locale::En => &self.en,
            Locale::Ko => &self.ko,
        }
    }

    pub fn fmt_direction(&self, dir: Direction) -> &str {
        let s = self.s();
        match dir {
            Direction::Left => &s.dir_left,
            Direction::Right => &s.dir_right,
            Direction::Back => &s.dir_back,
            Direction::Front => &s.dir_front,
        }
    }

    pub fn fmt_terrain(&self, preset: TerrainPreset) -> &str {
        let s = self.s();
        match preset {
            TerrainPreset::OpenField => &s.terrain_open,
            TerrainPreset::RoomWithDoor => &s.terrain_room,
            TerrainPreset::AlleyDeadEnd => &s.terrain_alley,
        }
    }

    pub fn fmt_exit_kind(&self, kind: ExitKind) -> &str {
        let s = self.s();
        match kind {
            ExitKind::Door => &s.exit_kind_door,
            ExitKind::StreetEnd => &s.exit_kind_street,
        }
    }

    pub fn fmt_zone(&self, zone: StrikeZone) -> &str {
        let s = self.s();
        match zone {
            StrikeZone::High => &s.zone_high,
            StrikeZone::Mid => &s.zone_mid,
            StrikeZone::Low => &s.zone_low,
        }
    }

    pub fn fmt_technique(&self, tech: StrikeTechnique) -> &str {
        let s = self.s();
        match tech {
            StrikeTechnique::PalmHeel => &s.tech_palm_heel,
            StrikeTechnique::PushKick => &s.tech_push_kick,
            StrikeTechnique::GroinKick => &s.tech_groin_kick,
            StrikeTechnique::Elbow => &s.tech_elbow,
            StrikeTechnique::HammerFist => &s.tech_hammer_fist,
        }
    }

    pub fn fmt_role(&self, role: EnemyRole) -> &str {
        let s = self.s();
        match role {
            EnemyRole::Engager => &s.role_engager,
            EnemyRole::Flanker => &s.role_flanker,
            EnemyRole::Circler => &s.role_circler,
        }
    }

    pub fn fmt_outcome(&self, outcome: GameOutcome) -> &str {
        let s = self.s();
        match outcome {
            GameOutcome::Ongoing => &s.outcome_ongoing,
            GameOutcome::VictoryAllNeutralized => &s.outcome_all_neutralized,
            GameOutcome::VictoryEscape => &s.outcome_escape,
            GameOutcome::DefeatPlayerSubdued => &s.outcome_subdued,
        }
    }

    pub fn fmt_command(&self, cmd: &PlayerCommand) -> String {
        let s = self.s();
        match cmd {
            PlayerCommand::Continue => s.cmd_continue.clone(),
            PlayerCommand::Wait { ticks } => s.cmd_wait.replace("{ticks}", &ticks.to_string()),
            PlayerCommand::TurnHead { dir } => {
                s.cmd_turn_head.replace("{dir}", self.fmt_direction(*dir))
            }
            PlayerCommand::SelectTarget { target_id } => {
                s.cmd_select_target.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::Approach { target_id } => {
                s.cmd_approach.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::CloseIn { target_id } => match self.locale {
                Locale::Ko => format!("밀착 진입 (팔꿈치·잡기) -> 적 #{target_id}"),
                Locale::En => format!("Close In (Elbow/Grapple) -> Enemy #{target_id}"),
            },
            PlayerCommand::Strike { target_id, zone } => s
                .cmd_strike
                .replace("{id}", &target_id.to_string())
                .replace("{zone}", self.fmt_zone(*zone)),
            PlayerCommand::KravStrike {
                target_id,
                technique,
            } => s
                .cmd_krav_strike
                .replace("{id}", &target_id.to_string())
                .replace("{tech}", self.fmt_technique(*technique)),
            PlayerCommand::Feint { target_id } => {
                s.cmd_feint.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::Grapple { target_id } => {
                s.cmd_grapple.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::Disarm { target_id } => match self.locale {
                Locale::Ko => format!("무장 해제 (Disarm) -> 적 #{target_id}"),
                Locale::En => format!("Disarm Weapon -> Enemy #{target_id}"),
            },
            PlayerCommand::GuardCounter => s.cmd_guard_counter.clone(),
            PlayerCommand::ParrySlip { dir } => {
                s.cmd_parry_slip.replace("{dir}", self.fmt_direction(*dir))
            }
            PlayerCommand::SwitchToDefend { intruder_id } => s
                .cmd_switch_defend
                .replace("{id}", &intruder_id.to_string()),
            PlayerCommand::CommitOriginal => s.cmd_commit_original.clone(),
            PlayerCommand::Disengage => s.cmd_disengage.clone(),
            PlayerCommand::MoveTowardExit { exit_id } => match self.locale {
                Locale::Ko => format!("출구 방향으로 이동 (출구 #{exit_id})"),
                Locale::En => format!("Move Toward Exit #{exit_id}"),
            },
            PlayerCommand::Escape => s.cmd_escape.clone(),
        }
    }

    pub fn fmt_enemy_state(&self, state: &EnemyState) -> String {
        let s = self.s();
        match state {
            EnemyState::Stalk => s.enemy_stalk.clone(),
            EnemyState::Advance { remaining_ticks } => s
                .enemy_advance
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Guard { remaining_ticks } => s
                .enemy_guard
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Telegraph { remaining_ticks } => s
                .enemy_telegraph
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Strike { remaining_ticks } => s
                .enemy_strike
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Grapple { remaining_ticks } => s
                .enemy_grapple
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Recover { remaining_ticks } => s
                .enemy_recover
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Stagger {
                remaining_ticks, ..
            } => s
                .enemy_stagger
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Knockdown { remaining_ticks } => s
                .enemy_knockdown
                .replace("{ticks}", &remaining_ticks.to_string()),
            EnemyState::Blocked => s.enemy_blocked.clone(),
            EnemyState::Neutralized => s.enemy_neutralized.clone(),
        }
    }

    pub fn fmt_player_state(&self, state: &PlayerState) -> String {
        let s = self.s();
        match state {
            PlayerState::Observe => s.player_observe.clone(),
            PlayerState::TurnHead {
                dir,
                remaining_ticks,
            } => s
                .player_turn_head
                .replace("{dir}", self.fmt_direction(*dir))
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::TargetSelect => s.player_target_select.clone(),
            PlayerState::MoveTowardExit {
                exit_id,
                remaining_ticks,
            } => match self.locale {
                Locale::Ko => format!("출구 #{exit_id} 이동 ({remaining_ticks}틱)"),
                Locale::En => format!("MOVE TO EXIT #{exit_id} ({remaining_ticks}t)"),
            },
            PlayerState::Engaging(EngagingState::Approach {
                target_id,
                remaining_ticks,
                ..
            }) => s
                .player_approach
                .replace("{id}", &target_id.to_string())
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Strike {
                zone,
                remaining_ticks,
                ..
            })) => s
                .player_strike
                .replace("{zone}", self.fmt_zone(*zone))
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::KravStrike {
                technique,
                remaining_ticks,
                ..
            })) => s
                .player_krav_strike
                .replace("{tech}", self.fmt_technique(*technique))
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Feint {
                remaining_ticks,
                ..
            })) => s
                .player_feint
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Grapple {
                remaining_ticks,
                ..
            })) => s
                .player_grapple
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Offense(OffenseState::Disarm {
                remaining_ticks,
                ..
            })) => match self.locale {
                Locale::Ko => format!("무장 해제 ({remaining_ticks}틱)"),
                Locale::En => format!("DISARM ({remaining_ticks}t)"),
            },
            PlayerState::Engaging(EngagingState::Defense(DefenseState::GuardCounter {
                remaining_ticks,
                ..
            })) => s
                .player_guard_counter
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::Defense(DefenseState::ParrySlip {
                dir,
                remaining_ticks,
            })) => s
                .player_parry_slip
                .replace("{dir}", self.fmt_direction(*dir))
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Engaging(EngagingState::InterceptReact { intruder_id, .. }) => s
                .player_intercept_react
                .replace("{id}", &intruder_id.to_string()),
            PlayerState::Recovery { remaining_ticks } => s
                .player_recovery
                .replace("{ticks}", &remaining_ticks.to_string()),
            PlayerState::Stagger {
                remaining_ticks, ..
            } => s
                .player_stagger
                .replace("{ticks}", &remaining_ticks.to_string()),
        }
    }

    /// Formats canonical state label strings emitted in `CombatEvent` transitions.
    pub fn fmt_state_code<'a>(&'a self, code: &'a str) -> &'a str {
        let s = self.s();
        match code {
            "OBSERVE" => &s.player_observe,
            "TURN_HEAD" => &s.state_code_turn_head,
            "TARGET_SELECT" => &s.player_target_select,
            "MOVE_TOWARD_EXIT" => match self.locale {
                Locale::Ko => "출구 이동",
                Locale::En => "MOVE_TOWARD_EXIT",
            },
            "APPROACH" => &s.state_code_approach,
            "STRIKE" => &s.state_code_strike,
            "STRIKE_PALM_HEEL" => &s.state_code_palm_heel,
            "STRIKE_PUSH_KICK" => &s.state_code_push_kick,
            "STRIKE_GROIN_KICK" => &s.state_code_groin_kick,
            "STRIKE_ELBOW" => &s.state_code_elbow,
            "FEINT" => &s.state_code_feint,
            "GRAPPLE" => &s.state_code_grapple,
            "DISARM" => match self.locale {
                Locale::Ko => "무장 해제",
                Locale::En => "DISARM",
            },
            "GUARD_COUNTER" => &s.state_code_guard_counter,
            "PARRY_SLIP" => &s.state_code_parry_slip,
            "INTERCEPT_REACT" => &s.state_code_intercept_react,
            "RECOVERY" => &s.state_code_recovery,
            "STAGGER" => &s.state_code_stagger,
            "KNOCKDOWN" => &s.state_code_knockdown,
            "STALK" => &s.enemy_stalk,
            "ADVANCE" => &s.state_code_advance,
            "GUARD" => &s.state_code_guard,
            "TELEGRAPH" => &s.state_code_telegraph,
            "RECOVER" => &s.state_code_recover,
            "BLOCKED" => &s.enemy_blocked,
            "NEUTRALIZED" => &s.enemy_neutralized,
            other => other,
        }
    }

    /// Formats a simulation [`AnomalyKind`] into localized Korean or English text.
    pub fn fmt_anomaly(&self, kind: &AnomalyKind) -> String {
        let s = self.s();
        match kind {
            AnomalyKind::MinDistanceViolation {
                enemy_id,
                distance_m,
                min_allowed_m,
            } => s
                .anomaly_min_dist
                .replace("{id}", &enemy_id.to_string())
                .replace("{dist}", &format!("{distance_m:.2}"))
                .replace("{min}", &format!("{min_allowed_m:.2}")),
            AnomalyKind::EmptyCommandsWhileOngoing => s.anomaly_empty_cmds.clone(),
            AnomalyKind::InvalidHpRange {
                entity_id: None,
                hp,
                max_hp,
            } => s
                .anomaly_invalid_hp_player
                .replace("{hp}", &hp.to_string())
                .replace("{max_hp}", &max_hp.to_string()),
            AnomalyKind::InvalidHpRange {
                entity_id: Some(id),
                hp,
                max_hp,
            } => s
                .anomaly_invalid_hp_enemy
                .replace("{id}", &id.to_string())
                .replace("{hp}", &hp.to_string())
                .replace("{max_hp}", &max_hp.to_string()),
            AnomalyKind::NonFiniteSpatialState { entity_id: None } => {
                s.anomaly_non_finite_player.clone()
            }
            AnomalyKind::NonFiniteSpatialState {
                entity_id: Some(id),
            } => s.anomaly_non_finite_enemy.replace("{id}", &id.to_string()),
            AnomalyKind::InconsistentNeutralizedState {
                enemy_id,
                hp,
                state_label,
            } => s
                .anomaly_inconsistent_neutralized
                .replace("{id}", &enemy_id.to_string())
                .replace("{state}", self.fmt_state_code(state_label))
                .replace("{hp}", &hp.to_string()),
            AnomalyKind::OutOfTerrainBounds { entity_id, pos } => match (self.locale, entity_id) {
                (Locale::Ko, Some(id)) => {
                    format!("적 #{id} 지형 경계 이탈 ({:.2},{:.2})", pos.x, pos.y)
                }
                (Locale::Ko, None) => {
                    format!("플레이어 지형 경계 이탈 ({:.2},{:.2})", pos.x, pos.y)
                }
                (Locale::En, Some(id)) => {
                    format!("Enemy #{id} out of terrain bounds ({:.2},{:.2})", pos.x, pos.y)
                }
                (Locale::En, None) => {
                    format!("Player out of terrain bounds ({:.2},{:.2})", pos.x, pos.y)
                }
            },
            AnomalyKind::ObstaclePenetration {
                entity_id,
                obstacle_id,
            } => match (self.locale, entity_id) {
                (Locale::Ko, Some(id)) => {
                    format!("적 #{id} 장애물 #{obstacle_id} 내부 침투")
                }
                (Locale::Ko, None) => {
                    format!("플레이어 장애물 #{obstacle_id} 내부 침투")
                }
                (Locale::En, Some(id)) => {
                    format!("Enemy #{id} penetrated obstacle #{obstacle_id}")
                }
                (Locale::En, None) => {
                    format!("Player penetrated obstacle #{obstacle_id}")
                }
            },
        }
    }

    /// Formats a single [`CombatLogEntry`] line in the active locale.
    pub fn fmt_combat_log(&self, entry: &CombatLogEntry) -> String {
        let s = self.s();
        let tick_str = format!("{:04}", entry.tick);
        match &entry.event {
            CombatEvent::ScenarioInitialized {
                player_hp,
                enemy_count,
            } => s
                .log_init
                .replace("{tick}", &tick_str)
                .replace("{hp}", &player_hp.to_string())
                .replace("{enemies}", &enemy_count.to_string()),
            CombatEvent::EnemyProfileAssigned { enemy_id, profile } => match self.locale {
                Locale::Ko => format!(
                    "[T{tick_str}] 적 #{enemy_id} 속성: {} / {} / {}",
                    self.fmt_combat_style(profile.style),
                    self.fmt_skill_tier(profile.skill),
                    self.fmt_enemy_weapon(profile.weapon),
                ),
                Locale::En => format!(
                    "[T{tick_str}] Enemy #{enemy_id} profile: {} / {} / {}",
                    self.fmt_combat_style(profile.style),
                    self.fmt_skill_tier(profile.skill),
                    self.fmt_enemy_weapon(profile.weapon),
                ),
            },
            CombatEvent::CommandApplied {
                command,
                prev_player_state,
                next_player_state,
                ..
            } => s
                .log_cmd
                .replace("{tick}", &tick_str)
                .replace("{cmd}", &self.fmt_command(command))
                .replace("{from}", self.fmt_state_code(prev_player_state))
                .replace("{to}", self.fmt_state_code(next_player_state)),
            CombatEvent::PlayerStateChanged { from, to } => s
                .log_player_state
                .replace("{tick}", &tick_str)
                .replace("{from}", self.fmt_state_code(from))
                .replace("{to}", self.fmt_state_code(to)),
            CombatEvent::EnemyStateChanged {
                enemy_id,
                from,
                to,
                distance_m,
            } => s
                .log_enemy_state
                .replace("{tick}", &tick_str)
                .replace("{id}", &enemy_id.to_string())
                .replace("{from}", self.fmt_state_code(from))
                .replace("{to}", self.fmt_state_code(to))
                .replace("{dist}", &format!("{distance_m:.2}")),
            CombatEvent::PlayerStrikeResolved {
                target_id,
                zone,
                resolution,
                ..
            } => s
                .log_player_strike
                .replace("{tick}", &tick_str)
                .replace("{id}", &target_id.to_string())
                .replace("{zone}", self.fmt_zone(*zone))
                .replace("{res}", &self.fmt_strike_resolution(*resolution)),
            CombatEvent::PlayerKravStrikeResolved {
                target_id,
                technique,
                resolution,
                knockback_m,
                ..
            } => s
                .log_player_krav_strike
                .replace("{tick}", &tick_str)
                .replace("{id}", &target_id.to_string())
                .replace("{tech}", self.fmt_technique(*technique))
                .replace("{kb}", &format!("{knockback_m:.2}"))
                .replace("{res}", &self.fmt_strike_resolution(*resolution)),
            CombatEvent::PlayerGrappleResolved {
                target_id,
                resolution,
                ..
            } => s
                .log_player_grapple
                .replace("{tick}", &tick_str)
                .replace("{id}", &target_id.to_string())
                .replace("{res}", &self.fmt_grapple_resolution(*resolution)),
            CombatEvent::PlayerDisarmResolved {
                target_id,
                weapon_before,
                resolution,
                ..
            } => match self.locale {
                Locale::Ko => format!(
                    "[T{tick_str}] 무장 해제 -> 적 #{target_id} [{}]: {}",
                    self.fmt_enemy_weapon(*weapon_before),
                    self.fmt_disarm_resolution(*resolution),
                ),
                Locale::En => format!(
                    "[T{tick_str}] Disarm -> Enemy #{target_id} [{}]: {}",
                    self.fmt_enemy_weapon(*weapon_before),
                    self.fmt_disarm_resolution(*resolution),
                ),
            },
            CombatEvent::EnemyAttackResolved {
                enemy_id,
                kind,
                outcome,
                player_hp_before,
                player_hp_after,
                ..
            } => s
                .log_enemy_attack
                .replace("{tick}", &tick_str)
                .replace("{id}", &enemy_id.to_string())
                .replace("{kind}", self.fmt_enemy_attack_kind(*kind))
                .replace("{res}", &self.fmt_enemy_attack_outcome(*outcome))
                .replace("{before}", &player_hp_before.to_string())
                .replace("{after}", &player_hp_after.to_string()),
            CombatEvent::ExitDiscovered {
                exit_id,
                label,
                distance_m,
                ..
            } => match self.locale {
                Locale::Ko => {
                    format!("[T{tick_str}] 출구 발견: #{exit_id} {label} ({distance_m:.1}m)")
                }
                Locale::En => {
                    format!("[T{tick_str}] Exit discovered: #{exit_id} {label} ({distance_m:.1}m)")
                }
            },
            CombatEvent::ExitBlocked {
                exit_id,
                blocker_enemy_id,
                distance_m,
            } => match (self.locale, blocker_enemy_id) {
                (Locale::Ko, Some(id)) => format!(
                    "[T{tick_str}] 출구 #{exit_id} 경로 차단 (적 #{id}, 출구 거리 {distance_m:.1}m)"
                ),
                (Locale::Ko, None) => format!(
                    "[T{tick_str}] 출구 #{exit_id} 장애물 차단 (출구 거리 {distance_m:.1}m)"
                ),
                (Locale::En, Some(id)) => format!(
                    "[T{tick_str}] Exit #{exit_id} blocked by Enemy #{id} ({distance_m:.1}m)"
                ),
                (Locale::En, None) => format!(
                    "[T{tick_str}] Exit #{exit_id} blocked by obstacle ({distance_m:.1}m)"
                ),
            },
            CombatEvent::DecisionPointTriggered { reason } => s
                .log_decision
                .replace("{tick}", &tick_str)
                .replace("{reason}", &self.fmt_decision_point(reason)),
            CombatEvent::OutcomeChanged { from, to } => s
                .log_outcome
                .replace("{tick}", &tick_str)
                .replace("{from}", self.fmt_outcome(*from))
                .replace("{to}", self.fmt_outcome(*to)),
            CombatEvent::TickStepped {
                player_state,
                player_hp,
                active_enemies,
                ..
            } => s
                .log_tick
                .replace("{tick}", &tick_str)
                .replace("{state}", self.fmt_state_code(player_state))
                .replace("{hp}", &player_hp.to_string())
                .replace("{enemies}", &active_enemies.to_string()),
            CombatEvent::AnomalyDetected { kind } => s
                .log_anomaly
                .replace("{tick}", &tick_str)
                .replace("{desc}", &self.fmt_anomaly(kind)),
        }
    }

    fn fmt_strike_resolution(&self, res: StrikeResolution) -> String {
        let s = self.s();
        match res {
            StrikeResolution::Hit {
                damage,
                stagger_ticks,
            } => s
                .strike_res_hit
                .replace("{dmg}", &damage.to_string())
                .replace("{stagger}", &stagger_ticks.to_string()),
            StrikeResolution::CounterHit {
                damage,
                stagger_ticks,
            } => s
                .strike_res_counter
                .replace("{dmg}", &damage.to_string())
                .replace("{stagger}", &stagger_ticks.to_string()),
            StrikeResolution::Guarded { penetrated_stagger } => s
                .strike_res_guarded
                .replace("{stagger}", &penetrated_stagger.to_string()),
            StrikeResolution::Evaded => match self.locale {
                Locale::Ko => "빗맞음/회피됨".to_string(),
                Locale::En => "EVADED".to_string(),
            },
            StrikeResolution::OutOfRange => s.res_out_of_range.clone(),
        }
    }

    fn fmt_grapple_resolution(&self, res: GrappleResolution) -> String {
        let s = self.s();
        match res {
            GrappleResolution::Clinched {
                damage,
                stagger_ticks,
            } => s
                .grapple_res_clinched
                .replace("{dmg}", &damage.to_string())
                .replace("{stagger}", &stagger_ticks.to_string()),
            GrappleResolution::Resisted => match self.locale {
                Locale::Ko => "저항됨/밀려남".to_string(),
                Locale::En => "RESISTED".to_string(),
            },
            GrappleResolution::OutOfRange => s.res_out_of_range.clone(),
        }
    }

    pub fn fmt_combat_style(&self, style: CombatStyle) -> &'static str {
        match (self.locale, style) {
            (Locale::Ko, CombatStyle::Thug) => "불량배",
            (Locale::Ko, CombatStyle::Boxer) => "복서",
            (Locale::Ko, CombatStyle::Kickboxer) => "킥복서",
            (Locale::Ko, CombatStyle::Grappler) => "그래플러",
            (Locale::Ko, CombatStyle::Mixed) => "MMA",
            (Locale::En, CombatStyle::Thug) => "Thug",
            (Locale::En, CombatStyle::Boxer) => "Boxer",
            (Locale::En, CombatStyle::Kickboxer) => "Kickboxer",
            (Locale::En, CombatStyle::Grappler) => "Grappler",
            (Locale::En, CombatStyle::Mixed) => "Mixed",
        }
    }

    pub fn fmt_skill_tier(&self, skill: SkillTier) -> &'static str {
        match (self.locale, skill) {
            (Locale::Ko, SkillTier::Untrained) => "비수련",
            (Locale::Ko, SkillTier::Novice) => "초급",
            (Locale::Ko, SkillTier::Trained) => "숙련",
            (Locale::Ko, SkillTier::Veteran) => "베테랑",
            (Locale::En, SkillTier::Untrained) => "Untrained",
            (Locale::En, SkillTier::Novice) => "Novice",
            (Locale::En, SkillTier::Trained) => "Trained",
            (Locale::En, SkillTier::Veteran) => "Veteran",
        }
    }

    pub fn fmt_enemy_weapon(&self, weapon: EnemyWeapon) -> &'static str {
        match (self.locale, weapon) {
            (Locale::Ko, EnemyWeapon::Unarmed) => "맨손",
            (Locale::Ko, EnemyWeapon::Blunt) => "둔기",
            (Locale::Ko, EnemyWeapon::Bladed) => "흉기",
            (Locale::Ko, EnemyWeapon::Firearm) => "총기",
            (Locale::En, EnemyWeapon::Unarmed) => "Unarmed",
            (Locale::En, EnemyWeapon::Blunt) => "Blunt",
            (Locale::En, EnemyWeapon::Bladed) => "Bladed",
            (Locale::En, EnemyWeapon::Firearm) => "Firearm",
        }
    }

    fn fmt_disarm_resolution(&self, res: DisarmResolution) -> String {
        let s = self.s();
        match res {
            DisarmResolution::Disarmed {
                weapon,
                stagger_ticks,
            } => match self.locale {
                Locale::Ko => format!(
                    "{} 해제 성공 (경직 {stagger_ticks}틱)",
                    self.fmt_enemy_weapon(weapon)
                ),
                Locale::En => format!(
                    "Disarmed {} (stagger {stagger_ticks}t)",
                    self.fmt_enemy_weapon(weapon)
                ),
            },
            DisarmResolution::Resisted { chip_damage } => match self.locale {
                Locale::Ko => format!("저항됨 (피해 -{chip_damage} HP)"),
                Locale::En => format!("Resisted (-{chip_damage} HP)"),
            },
            DisarmResolution::TargetUnarmed => match self.locale {
                Locale::Ko => "비무장 대상".to_string(),
                Locale::En => "Target unarmed".to_string(),
            },
            DisarmResolution::OutOfRange => s.res_out_of_range.clone(),
        }
    }

    fn fmt_enemy_attack_kind(&self, kind: EnemyAttackKind) -> &str {
        let s = self.s();
        match kind {
            EnemyAttackKind::Strike => &s.enemy_atk_strike,
            EnemyAttackKind::Grapple => &s.enemy_atk_grapple,
        }
    }

    fn fmt_enemy_attack_outcome(&self, outcome: EnemyAttackOutcome) -> String {
        let s = self.s();
        match outcome {
            EnemyAttackOutcome::HitPlayer {
                damage,
                blind_spot: true,
            } => s.enemy_res_blind_hit.replace("{dmg}", &damage.to_string()),
            EnemyAttackOutcome::HitPlayer {
                damage,
                blind_spot: false,
            } => s.enemy_res_hit.replace("{dmg}", &damage.to_string()),
            EnemyAttackOutcome::GuardedByPlayer => s.enemy_res_guarded.clone(),
            EnemyAttackOutcome::GuardPenetrated { chip_damage } => match self.locale {
                Locale::Ko => format!("가드 관통 피해 (-{chip_damage} HP)"),
                Locale::En => format!("Guard penetrated (-{chip_damage} HP)"),
            },
            EnemyAttackOutcome::SlippedByPlayer {
                enemy_stagger_ticks,
            } => s
                .enemy_res_slipped
                .replace("{stagger}", &enemy_stagger_ticks.to_string()),
            EnemyAttackOutcome::BlockedByCover => match self.locale {
                Locale::Ko => "엄폐물 차단 (사선 가림)".to_string(),
                Locale::En => "Blocked by cover".to_string(),
            },
            EnemyAttackOutcome::MissedOutOfRange => s.res_out_of_range.clone(),
        }
    }

    fn fmt_decision_point(&self, reason: &DecisionPoint) -> String {
        let s = self.s();
        match reason {
            DecisionPoint::PlayerActionComplete => s.decision_action_done.clone(),
            DecisionPoint::InFovThreatStarted { enemy_id } => {
                s.decision_fov_threat.replace("{id}", &enemy_id.to_string())
            }
            DecisionPoint::BlindSpotAudioCue { enemy_id } => {
                s.decision_blind_cue.replace("{id}", &enemy_id.to_string())
            }
            DecisionPoint::ThirdPartyIntercept { intruder_id } => s
                .decision_intercept
                .replace("{id}", &intruder_id.to_string()),
        }
    }
}

fn load_bundle(filename: &str, fallback: &str) -> LocaleStrings {
    let candidate_paths = [
        Path::new("crates/tui_client/locales").join(filename),
        Path::new("locales").join(filename),
    ];

    for path in &candidate_paths {
        if let Ok(content) = fs::read_to_string(path) {
            if let Ok(parsed) = serde_json::from_str::<LocaleStrings>(&content) {
                return parsed;
            }
        }
    }

    serde_json::from_str(fallback).expect("embedded locale resource must be valid JSON")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_and_disk_locale_bundles_parse_cleanly_for_ko_and_en() {
        let en: LocaleStrings =
            serde_json::from_str(EN_EMBEDDED).expect("embedded en.json must parse");
        let ko: LocaleStrings =
            serde_json::from_str(KO_EMBEDDED).expect("embedded ko.json must parse");

        assert!(en.log_panel_title.contains("Recent Combat Events"));
        assert!(ko.log_panel_title.contains("최근 전투 이벤트"));
        assert!(en.health_status_healthy.contains("HEALTHY"));
        assert!(ko.health_status_healthy.contains("정상"));
        assert!(en.health_status_anomaly.contains("ANOMALY"));
        assert!(ko.health_status_anomaly.contains("이상"));
        assert!(en.log_file_path_line.contains("{path}"));
        assert!(ko.log_file_path_line.contains("{path}"));
        assert_eq!(en.terrain_open, "Open Field");
        assert_eq!(ko.terrain_open, "개활지");
        assert_eq!(en.terrain_room, "Room with Door");
        assert_eq!(ko.terrain_room, "문이 있는 방");
        assert_eq!(en.terrain_alley, "Dead-End Alley");
        assert_eq!(ko.terrain_alley, "막다른 골목 길");
        assert!(en.exit_undiscovered.contains("Undiscovered"));
        assert!(ko.exit_undiscovered.contains("출구 미발견"));
    }

    #[test]
    fn formats_combat_events_and_anomalies_in_both_locales() {
        let mut i18n = I18n::load(Locale::Ko);

        let strike_entry = CombatLogEntry {
            seq: 4,
            tick: 12,
            event: CombatEvent::PlayerStrikeResolved {
                target_id: 1,
                zone: StrikeZone::Low,
                after_feint: true,
                distance_m: Some(0.8),
                resolution: StrikeResolution::CounterHit {
                    damage: 25,
                    stagger_ticks: 42,
                },
                enemy_hp_before: Some(80),
                enemy_hp_after: Some(55),
            },
            nearest_enemy_distance_m: Some(0.8),
            enemy_distances: vec![(1, 0.8)],
            anomaly: None,
        };

        let anomaly = AnomalyKind::MinDistanceViolation {
            enemy_id: 2,
            distance_m: 0.12,
            min_allowed_m: 0.35,
        };
        let anomaly_entry = CombatLogEntry {
            seq: 5,
            tick: 13,
            event: CombatEvent::AnomalyDetected {
                kind: anomaly.clone(),
            },
            nearest_enemy_distance_m: Some(0.12),
            enemy_distances: vec![(2, 0.12)],
            anomaly: Some(anomaly.clone()),
        };

        let ko_strike = i18n.fmt_combat_log(&strike_entry);
        assert!(ko_strike.contains("[T0012]"));
        assert!(ko_strike.contains("타격 판정"));
        assert!(ko_strike.contains("카운터 적중"));

        let ko_anom = i18n.fmt_combat_log(&anomaly_entry);
        assert!(ko_anom.contains("이상 감지"));
        assert!(ko_anom.contains("최소 교전 거리 위반"));
        assert!(i18n
            .fmt_anomaly(&AnomalyKind::EmptyCommandsWhileOngoing)
            .contains("선택 가능한 행동"));

        i18n.toggle();
        assert_eq!(i18n.locale, Locale::En);

        let en_strike = i18n.fmt_combat_log(&strike_entry);
        assert!(en_strike.contains("[T0012]"));
        assert!(en_strike.contains("Strike -> Enemy #1"));
        assert!(en_strike.contains("Counter Hit"));

        let en_anom = i18n.fmt_combat_log(&anomaly_entry);
        assert!(en_anom.contains("[ANOMALY]"));
        assert!(en_anom.contains("Min combat distance violation"));
        assert!(i18n
            .fmt_anomaly(&AnomalyKind::EmptyCommandsWhileOngoing)
            .contains("No available commands"));
    }

    #[test]
    fn all_event_and_anomaly_variants_leave_no_unreplaced_placeholders() {
        use game_core::state::Vec2;

        let sample_anomalies = vec![
            AnomalyKind::MinDistanceViolation {
                enemy_id: 1,
                distance_m: 0.20,
                min_allowed_m: 0.35,
            },
            AnomalyKind::EmptyCommandsWhileOngoing,
            AnomalyKind::InvalidHpRange {
                entity_id: None,
                hp: -1,
                max_hp: 100,
            },
            AnomalyKind::InvalidHpRange {
                entity_id: Some(2),
                hp: 999,
                max_hp: 70,
            },
            AnomalyKind::NonFiniteSpatialState { entity_id: None },
            AnomalyKind::NonFiniteSpatialState {
                entity_id: Some(3),
            },
            AnomalyKind::InconsistentNeutralizedState {
                enemy_id: 1,
                hp: 0,
                state_label: "STALK".to_string(),
            },
            AnomalyKind::OutOfTerrainBounds {
                entity_id: None,
                pos: Vec2::new(7.5, 0.0),
            },
            AnomalyKind::OutOfTerrainBounds {
                entity_id: Some(2),
                pos: Vec2::new(-7.5, 1.0),
            },
            AnomalyKind::ObstaclePenetration {
                entity_id: None,
                obstacle_id: 10,
            },
            AnomalyKind::ObstaclePenetration {
                entity_id: Some(1),
                obstacle_id: 11,
            },
        ];

        let sample_events = vec![
            CombatEvent::ScenarioInitialized {
                player_hp: 100,
                enemy_count: 3,
            },
            CombatEvent::EnemyProfileAssigned {
                enemy_id: 1,
                profile: game_core::state::EnemyProfile::new(
                    CombatStyle::Boxer,
                    SkillTier::Trained,
                    EnemyWeapon::Firearm,
                ),
            },
            CombatEvent::CommandApplied {
                command: PlayerCommand::Approach { target_id: 1 },
                prev_player_state: "OBSERVE".to_string(),
                next_player_state: "APPROACH".to_string(),
                available_command_count: 5,
            },
            CombatEvent::PlayerStateChanged {
                from: "APPROACH".to_string(),
                to: "RECOVERY".to_string(),
            },
            CombatEvent::EnemyStateChanged {
                enemy_id: 1,
                from: "STALK".to_string(),
                to: "TELEGRAPH".to_string(),
                distance_m: 0.95,
            },
            CombatEvent::PlayerStrikeResolved {
                target_id: 1,
                zone: StrikeZone::High,
                after_feint: false,
                distance_m: Some(0.95),
                resolution: StrikeResolution::Guarded {
                    penetrated_stagger: 0,
                },
                enemy_hp_before: Some(80),
                enemy_hp_after: Some(80),
            },
            CombatEvent::PlayerKravStrikeResolved {
                target_id: 1,
                technique: StrikeTechnique::PushKick,
                after_feint: false,
                distance_m: Some(1.20),
                resolution: StrikeResolution::Hit {
                    damage: 18,
                    stagger_ticks: 20,
                },
                enemy_hp_before: Some(80),
                enemy_hp_after: Some(62),
                knockback_m: 0.80,
            },
            CombatEvent::PlayerGrappleResolved {
                target_id: 1,
                distance_m: Some(0.45),
                resolution: GrappleResolution::Clinched {
                    damage: 15,
                    stagger_ticks: 24,
                },
                enemy_hp_before: Some(80),
                enemy_hp_after: Some(65),
            },
            CombatEvent::PlayerDisarmResolved {
                target_id: 1,
                enemy_profile: game_core::state::EnemyProfile::new(
                    CombatStyle::Thug,
                    SkillTier::Novice,
                    EnemyWeapon::Unarmed,
                ),
                weapon_before: EnemyWeapon::Firearm,
                weapon_after: EnemyWeapon::Unarmed,
                distance_m: Some(1.2),
                resolution: DisarmResolution::Disarmed {
                    weapon: EnemyWeapon::Firearm,
                    stagger_ticks: 18,
                },
            },
            CombatEvent::EnemyAttackResolved {
                enemy_id: 2,
                kind: EnemyAttackKind::Strike,
                distance_m: 1.5,
                outcome: EnemyAttackOutcome::GuardPenetrated { chip_damage: 14 },
                player_hp_before: 100,
                player_hp_after: 86,
            },
            CombatEvent::EnemyAttackResolved {
                enemy_id: 2,
                kind: EnemyAttackKind::Strike,
                distance_m: 1.1,
                outcome: EnemyAttackOutcome::HitPlayer {
                    damage: 18,
                    blind_spot: true,
                },
                player_hp_before: 100,
                player_hp_after: 82,
            },
            CombatEvent::EnemyAttackResolved {
                enemy_id: 1,
                kind: EnemyAttackKind::Grapple,
                distance_m: 0.45,
                outcome: EnemyAttackOutcome::SlippedByPlayer {
                    enemy_stagger_ticks: 12,
                },
                player_hp_before: 82,
                player_hp_after: 82,
            },
            CombatEvent::EnemyAttackResolved {
                enemy_id: 3,
                kind: EnemyAttackKind::Strike,
                distance_m: 3.5,
                outcome: EnemyAttackOutcome::BlockedByCover,
                player_hp_before: 82,
                player_hp_after: 82,
            },
            CombatEvent::ExitDiscovered {
                exit_id: 1,
                label: "Exit Door".to_string(),
                kind: game_core::terrain::ExitKind::Door,
                distance_m: 3.2,
            },
            CombatEvent::ExitBlocked {
                exit_id: 1,
                blocker_enemy_id: Some(2),
                distance_m: 2.1,
            },
            CombatEvent::ExitBlocked {
                exit_id: 1,
                blocker_enemy_id: None,
                distance_m: 1.5,
            },
            CombatEvent::DecisionPointTriggered {
                reason: DecisionPoint::ThirdPartyIntercept { intruder_id: 2 },
            },
            CombatEvent::OutcomeChanged {
                from: GameOutcome::Ongoing,
                to: GameOutcome::VictoryEscape,
            },
            CombatEvent::TickStepped {
                player_state: "OBSERVE".to_string(),
                player_hp: 82,
                player_pos: Vec2::ZERO,
                active_enemies: 3,
                cues_emitted: 1,
                paused_at: Some(DecisionPoint::PlayerActionComplete),
                outcome: GameOutcome::Ongoing,
            },
        ];

        for locale in [Locale::Ko, Locale::En] {
            let i18n = I18n::load(locale);
            for kind in &sample_anomalies {
                let text = i18n.fmt_anomaly(kind);
                assert!(
                    !text.contains('{') && !text.contains('}'),
                    "unreplaced placeholder in {locale:?} anomaly: {text}"
                );
            }
            for (idx, event) in sample_events.iter().enumerate() {
                let entry = CombatLogEntry {
                    seq: idx as u64,
                    tick: idx as u64,
                    event: event.clone(),
                    nearest_enemy_distance_m: Some(0.95),
                    enemy_distances: vec![(1, 0.95)],
                    anomaly: None,
                };
                let text = i18n.fmt_combat_log(&entry);
                assert!(
                    !text.contains('{') && !text.contains('}'),
                    "unreplaced placeholder in {locale:?} log: {text}"
                );
            }
        }
    }
}
