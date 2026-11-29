//! Localization resource loader and formatting helpers (`en.json` / `ko.json`).

use std::fs;
use std::path::Path;

use game_core::combat::GameOutcome;
use game_core::state::{
    DefenseState, Direction, EnemyRole, EnemyState, EngagingState, OffenseState, PlayerState,
    StrikeZone,
};
use game_core::timeline::PlayerCommand;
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
    pub cmd_continue: String,
    pub cmd_wait: String,
    pub cmd_turn_head: String,
    pub cmd_select_target: String,
    pub cmd_approach: String,
    pub cmd_strike: String,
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
    pub enemy_blocked: String,
    pub enemy_neutralized: String,
    pub player_observe: String,
    pub player_turn_head: String,
    pub player_target_select: String,
    pub player_approach: String,
    pub player_strike: String,
    pub player_feint: String,
    pub player_grapple: String,
    pub player_guard_counter: String,
    pub player_parry_slip: String,
    pub player_intercept_react: String,
    pub player_recovery: String,
    pub player_stagger: String,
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

    pub fn fmt_zone(&self, zone: StrikeZone) -> &str {
        let s = self.s();
        match zone {
            StrikeZone::High => &s.zone_high,
            StrikeZone::Mid => &s.zone_mid,
            StrikeZone::Low => &s.zone_low,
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
            PlayerCommand::Strike { target_id, zone } => s
                .cmd_strike
                .replace("{id}", &target_id.to_string())
                .replace("{zone}", self.fmt_zone(*zone)),
            PlayerCommand::Feint { target_id } => {
                s.cmd_feint.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::Grapple { target_id } => {
                s.cmd_grapple.replace("{id}", &target_id.to_string())
            }
            PlayerCommand::GuardCounter => s.cmd_guard_counter.clone(),
            PlayerCommand::ParrySlip { dir } => {
                s.cmd_parry_slip.replace("{dir}", self.fmt_direction(*dir))
            }
            PlayerCommand::SwitchToDefend { intruder_id } => s
                .cmd_switch_defend
                .replace("{id}", &intruder_id.to_string()),
            PlayerCommand::CommitOriginal => s.cmd_commit_original.clone(),
            PlayerCommand::Disengage => s.cmd_disengage.clone(),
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
            EnemyState::Stagger { remaining_ticks } => s
                .enemy_stagger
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
            PlayerState::Engaging(EngagingState::Approach {
                target_id,
                remaining_ticks,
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
