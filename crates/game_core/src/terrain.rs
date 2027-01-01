//! Terrain presets, static obstacles (walls, furniture, pillars), exit zones,
//! and pure-`std` 2D spatial geometry helpers (line-of-sight, circle-vs-AABB collision).

use crate::state::{EnemyRole, Vec2};

/// Default playable half-extent (meters) for the open-field arena (`±6.5m`).
pub const OPEN_FIELD_HALF_EXTENT_M: f32 = 6.5;

/// Humanoid collision radius (meters) against solid terrain obstacles
/// (half of `MIN_COMBAT_DISTANCE_M = 0.60m`).
pub const ENTITY_COLLISION_RADIUS_M: f32 = 0.30;

/// Built-in tactical terrain environments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TerrainPreset {
    /// Wide open ground without walls or designated exits (100% legacy-compatible).
    #[default]
    OpenField,
    /// Enclosed room with outer walls, interior furniture, and a single doorway exit.
    RoomWithDoor,
    /// Narrow dead-end alley with side walls, a dead-end back wall, cover, and an open street exit.
    AlleyDeadEnd,
}

impl TerrainPreset {
    pub const ALL: [Self; 3] = [Self::OpenField, Self::RoomWithDoor, Self::AlleyDeadEnd];

    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenField => "OPEN_FIELD",
            Self::RoomWithDoor => "ROOM_WITH_DOOR",
            Self::AlleyDeadEnd => "ALLEY_DEAD_END",
        }
    }
}

/// Structural category of a static terrain obstacle (used for physics and 3D rendering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObstacleKind {
    Wall,
    Furniture,
    Pillar,
}

impl ObstacleKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wall => "WALL",
            Self::Furniture => "FURNITURE",
            Self::Pillar => "PILLAR",
        }
    }
}

/// Axis-aligned rectangular obstacle in 2D simulation space (`[min, max]` in meters)
/// with 3D height metadata and movement / line-of-sight blocking flags.
#[derive(Debug, Clone, PartialEq)]
pub struct ObstacleRect {
    pub id: u32,
    pub label: String,
    pub kind: ObstacleKind,
    pub min: Vec2,
    pub max: Vec2,
    pub height_m: f32,
    pub blocks_movement: bool,
    pub blocks_los: bool,
}

impl ObstacleRect {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        label: impl Into<String>,
        kind: ObstacleKind,
        min: Vec2,
        max: Vec2,
        height_m: f32,
        blocks_movement: bool,
        blocks_los: bool,
    ) -> Self {
        let min_x = min.x.min(max.x);
        let max_x = min.x.max(max.x);
        let min_y = min.y.min(max.y);
        let max_y = min.y.max(max.y);
        Self {
            id,
            label: label.into(),
            kind,
            min: Vec2::new(min_x, min_y),
            max: Vec2::new(max_x, max_y),
            height_m,
            blocks_movement,
            blocks_los,
        }
    }

    pub fn center(&self) -> Vec2 {
        Vec2::new(
            (self.min.x + self.max.x) * 0.5,
            (self.min.y + self.max.y) * 0.5,
        )
    }

    pub fn half_extents(&self) -> Vec2 {
        Vec2::new(
            (self.max.x - self.min.x) * 0.5,
            (self.max.y - self.min.y) * 0.5,
        )
    }

    /// Returns `true` if `pos` lies inside or on the boundary of this rectangle.
    pub fn contains(&self, pos: Vec2) -> bool {
        pos.x >= self.min.x && pos.x <= self.max.x && pos.y >= self.min.y && pos.y <= self.max.y
    }

    /// Returns the point inside or on the boundary of this rectangle closest to `pos`.
    pub fn closest_point(&self, pos: Vec2) -> Vec2 {
        Vec2::new(
            pos.x.clamp(self.min.x, self.max.x),
            pos.y.clamp(self.min.y, self.max.y),
        )
    }

    /// Euclidean distance from `pos` to the rectangle (`0.0` if inside).
    pub fn distance_to(&self, pos: Vec2) -> f32 {
        pos.distance(self.closest_point(pos))
    }

    /// Returns `true` if a body of radius `radius` centered at `pos` penetrates this rectangle
    /// by more than `eps` meters.
    pub fn penetrates_body(&self, pos: Vec2, radius: f32, eps: f32) -> bool {
        if self.contains(pos) {
            return true;
        }
        let dist = self.distance_to(pos);
        dist + eps < radius
    }

    /// Resolves circle-vs-AABB overlap by pushing `pos` outward to at least `radius` meters
    /// from the rectangle surface.
    pub fn push_out_circle(&self, pos: Vec2, radius: f32) -> Vec2 {
        let closest = self.closest_point(pos);
        let dx = pos.x - closest.x;
        let dy = pos.y - closest.y;
        let dist_sq = dx * dx + dy * dy;

        if dist_sq > 1e-10 {
            if dist_sq < radius * radius {
                let dist = dist_sq.sqrt();
                return Vec2::new(
                    closest.x + (dx / dist) * radius,
                    closest.y + (dy / dist) * radius,
                );
            }
            return pos;
        }

        // Center lies inside (or on an edge of) the AABB: eject along the shallowest axis.
        let to_left = (pos.x - self.min.x).abs();
        let to_right = (self.max.x - pos.x).abs();
        let to_bottom = (pos.y - self.min.y).abs();
        let to_top = (self.max.y - pos.y).abs();

        let min_pen = to_left.min(to_right).min(to_bottom).min(to_top);
        if (min_pen - to_left).abs() <= f32::EPSILON {
            Vec2::new(self.min.x - radius, pos.y)
        } else if (min_pen - to_right).abs() <= f32::EPSILON {
            Vec2::new(self.max.x + radius, pos.y)
        } else if (min_pen - to_bottom).abs() <= f32::EPSILON {
            Vec2::new(pos.x, self.min.y - radius)
        } else {
            Vec2::new(pos.x, self.max.y + radius)
        }
    }

    /// Resolves circle-vs-AABB overlap like [`Self::push_out_circle`], but forbids ejecting
    /// `pos` outside `[bounds_min, bounds_max]` so perimeter walls never trap entities
    /// between push-out and bounds clamping.
    pub fn push_out_circle_in_bounds(
        &self,
        pos: Vec2,
        radius: f32,
        bounds_min: Vec2,
        bounds_max: Vec2,
    ) -> Vec2 {
        let in_bounds = |p: Vec2| {
            p.x >= bounds_min.x - 1e-4
                && p.x <= bounds_max.x + 1e-4
                && p.y >= bounds_min.y - 1e-4
                && p.y <= bounds_max.y + 1e-4
        };

        let closest = self.closest_point(pos);
        let dx = pos.x - closest.x;
        let dy = pos.y - closest.y;
        let dist_sq = dx * dx + dy * dy;

        if dist_sq > 1e-10 {
            if dist_sq < radius * radius {
                let dist = dist_sq.sqrt();
                let radial = Vec2::new(
                    closest.x + (dx / dist) * radius,
                    closest.y + (dy / dist) * radius,
                );
                if in_bounds(radial) {
                    return radial;
                }
                // Radial push would leave terrain bounds (e.g., outer edge of a perimeter wall);
                // fall through to select the nearest in-bounds face ejection.
            } else {
                return pos;
            }
        }

        let candidates = [
            Vec2::new(self.min.x - radius, pos.y),
            Vec2::new(self.max.x + radius, pos.y),
            Vec2::new(pos.x, self.min.y - radius),
            Vec2::new(pos.x, self.max.y + radius),
        ];

        if let Some(best) = candidates
            .into_iter()
            .filter(|&p| in_bounds(p))
            .min_by(|a, b| a.distance(pos).total_cmp(&b.distance(pos)))
        {
            return best;
        }

        self.push_out_circle(pos, radius)
    }

    /// Exact 2D slab-method intersection test between line segment `a -> b` and this AABB.
    pub fn intersects_segment(&self, a: Vec2, b: Vec2) -> bool {
        self.intersects_segment_expanded(a, b, 0.0)
    }

    /// Slab-method segment intersection against this AABB expanded on all sides by `expand_m`.
    pub fn intersects_segment_expanded(&self, a: Vec2, b: Vec2, expand_m: f32) -> bool {
        let min_x = self.min.x - expand_m;
        let max_x = self.max.x + expand_m;
        let min_y = self.min.y - expand_m;
        let max_y = self.max.y + expand_m;

        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let mut t_min: f32 = 0.0;
        let mut t_max: f32 = 1.0;

        for (origin, delta, min_b, max_b) in [(a.x, dx, min_x, max_x), (a.y, dy, min_y, max_y)] {
            if delta.abs() <= 1e-6 {
                if origin < min_b || origin > max_b {
                    return false;
                }
            } else {
                let inv = 1.0 / delta;
                let mut t1 = (min_b - origin) * inv;
                let mut t2 = (max_b - origin) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return false;
                }
            }
        }
        true
    }
}

/// Kind of spatial escape exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitKind {
    Door,
    StreetEnd,
}

impl ExitKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Door => "DOOR",
            Self::StreetEnd => "STREET_END",
        }
    }
}

/// Rectangular escape zone that must be visually discovered (`IN_FOV` + clear LOS)
/// and reached without active enemy body obstruction to achieve escape victory.
#[derive(Debug, Clone, PartialEq)]
pub struct ExitZone {
    pub id: u32,
    pub label: String,
    pub kind: ExitKind,
    pub center: Vec2,
    pub half_extents: Vec2,
    pub discovered: bool,
}

impl ExitZone {
    pub fn new(
        id: u32,
        label: impl Into<String>,
        kind: ExitKind,
        center: Vec2,
        half_extents: Vec2,
    ) -> Self {
        Self {
            id,
            label: label.into(),
            kind,
            center,
            half_extents: Vec2::new(half_extents.x.abs(), half_extents.y.abs()),
            discovered: false,
        }
    }

    pub fn min(&self) -> Vec2 {
        Vec2::new(
            self.center.x - self.half_extents.x,
            self.center.y - self.half_extents.y,
        )
    }

    pub fn max(&self) -> Vec2 {
        Vec2::new(
            self.center.x + self.half_extents.x,
            self.center.y + self.half_extents.y,
        )
    }

    /// Returns `true` if `pos` is inside (or on the boundary of) this exit zone.
    pub fn contains(&self, pos: Vec2) -> bool {
        let min = self.min();
        let max = self.max();
        pos.x >= min.x && pos.x <= max.x && pos.y >= min.y && pos.y <= max.y
    }

    /// Returns the point inside or on the boundary of this exit zone closest to `pos`.
    pub fn closest_point(&self, pos: Vec2) -> Vec2 {
        let min = self.min();
        let max = self.max();
        Vec2::new(pos.x.clamp(min.x, max.x), pos.y.clamp(min.y, max.y))
    }

    /// Returns a steering target slightly inside this exit zone nearest to `pos`, avoiding
    /// floating-point boundary stalls on the outer perimeter while still steering directly
    /// into the nearest lane of a wide exit.
    pub fn interior_target(&self, pos: Vec2) -> Vec2 {
        let inset_x = self.half_extents.x.min(0.25);
        let inset_y = self.half_extents.y.min(0.25);
        let min = self.min();
        let max = self.max();
        Vec2::new(
            pos.x.clamp(min.x + inset_x, max.x - inset_x),
            pos.y.clamp(min.y + inset_y, max.y - inset_y),
        )
    }

    /// Euclidean distance from `pos` to the nearest point of this exit zone (`0.0` if inside).
    pub fn distance_to(&self, pos: Vec2) -> f32 {
        pos.distance(self.closest_point(pos))
    }

    /// Euclidean distance from `pos` to the exit zone's center.
    pub fn distance_to_center(&self, pos: Vec2) -> f32 {
        pos.distance(self.center)
    }
}

/// Complete spatial terrain definition consumed by simulation physics, LOS, AI, and 3D/TUI clients.
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainMap {
    pub preset: TerrainPreset,
    pub bounds_min: Vec2,
    pub bounds_max: Vec2,
    pub obstacles: Vec<ObstacleRect>,
    pub exits: Vec<ExitZone>,
    pub default_player_pos: Vec2,
    pub default_player_look_deg: f32,
}

impl Default for TerrainMap {
    fn default() -> Self {
        Self::from_preset(TerrainPreset::OpenField)
    }
}

impl TerrainMap {
    /// Constructs one of the 3 canonical tactical terrain layouts.
    pub fn from_preset(preset: TerrainPreset) -> Self {
        match preset {
            TerrainPreset::OpenField => Self {
                preset,
                bounds_min: Vec2::new(-OPEN_FIELD_HALF_EXTENT_M, -OPEN_FIELD_HALF_EXTENT_M),
                bounds_max: Vec2::new(OPEN_FIELD_HALF_EXTENT_M, OPEN_FIELD_HALF_EXTENT_M),
                obstacles: Vec::new(),
                exits: Vec::new(),
                default_player_pos: Vec2::ZERO,
                default_player_look_deg: 0.0,
            },
            TerrainPreset::RoomWithDoor => {
                // 9.0m x 7.0m enclosed room (`x: -4.5..=4.5`, `y: -3.5..=3.5`) with a 1.6m wide
                // exit doorway on the West wall (`y: -0.80..=0.80`).
                // Player starts facing East (+X, 0 deg) toward threats while the exit door lies
                // behind (-X, 180 deg), requiring a head scan to discover.
                let obstacles = vec![
                    ObstacleRect::new(
                        1,
                        "North Wall",
                        ObstacleKind::Wall,
                        Vec2::new(-4.50, 3.25),
                        Vec2::new(4.50, 3.50),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        2,
                        "South Wall",
                        ObstacleKind::Wall,
                        Vec2::new(-4.50, -3.50),
                        Vec2::new(4.50, -3.25),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        3,
                        "East Wall",
                        ObstacleKind::Wall,
                        Vec2::new(4.25, -3.25),
                        Vec2::new(4.50, 3.25),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        4,
                        "West Wall North",
                        ObstacleKind::Wall,
                        Vec2::new(-4.50, 0.80),
                        Vec2::new(-4.25, 3.25),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        5,
                        "West Wall South",
                        ObstacleKind::Wall,
                        Vec2::new(-4.50, -3.25),
                        Vec2::new(-4.25, -0.80),
                        2.80,
                        true,
                        true,
                    ),
                    // Waist-high dining table: blocks movement, low enough to see over.
                    ObstacleRect::new(
                        10,
                        "Dining Table",
                        ObstacleKind::Furniture,
                        Vec2::new(0.40, 1.35),
                        Vec2::new(2.20, 2.35),
                        0.85,
                        true,
                        false,
                    ),
                    // Tall storage shelf: blocks both movement and line of sight / line of fire.
                    ObstacleRect::new(
                        11,
                        "Storage Shelf",
                        ObstacleKind::Furniture,
                        Vec2::new(0.80, -2.55),
                        Vec2::new(2.10, -1.65),
                        1.20,
                        true,
                        true,
                    ),
                    // Side counter flush against North Wall: provides cover without narrow sub-humanoid gap.
                    ObstacleRect::new(
                        12,
                        "Side Counter",
                        ObstacleKind::Furniture,
                        Vec2::new(-2.50, 2.30),
                        Vec2::new(-1.10, 3.25),
                        1.05,
                        true,
                        true,
                    ),
                ];

                let exits = vec![ExitZone::new(
                    1,
                    "Exit Door",
                    ExitKind::Door,
                    Vec2::new(-4.05, 0.0),
                    Vec2::new(0.45, 0.75),
                )];

                Self {
                    preset,
                    bounds_min: Vec2::new(-4.50, -3.50),
                    bounds_max: Vec2::new(4.50, 3.50),
                    obstacles,
                    exits,
                    default_player_pos: Vec2::new(-0.80, 0.0),
                    default_player_look_deg: 0.0,
                }
            }
            TerrainPreset::AlleyDeadEnd => {
                // Narrow 13.0m x 4.4m dead-end alley (`x: -6.5..=6.5`, `y: -2.2..=2.2`).
                // Solid walls on North, South, and West (dead end); open street exit on East (+X).
                // Player spawns near the dead-end half looking diagonally north-east (65 deg) so the
                // street exit at (+5.9, 0.0) starts outside ±55° FOV and requires scanning right,
                // while enemies press the narrow escape lane.
                let obstacles = vec![
                    ObstacleRect::new(
                        1,
                        "North Alley Wall",
                        ObstacleKind::Wall,
                        Vec2::new(-6.50, 1.95),
                        Vec2::new(6.50, 2.20),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        2,
                        "South Alley Wall",
                        ObstacleKind::Wall,
                        Vec2::new(-6.50, -2.20),
                        Vec2::new(6.50, -1.95),
                        2.80,
                        true,
                        true,
                    ),
                    ObstacleRect::new(
                        3,
                        "Dead-End Back Wall",
                        ObstacleKind::Wall,
                        Vec2::new(-6.50, -1.95),
                        Vec2::new(-6.25, 1.95),
                        2.80,
                        true,
                        true,
                    ),
                    // Concrete pillar flush against North Alley Wall: blocks movement and LOS/LOF without narrow gap.
                    ObstacleRect::new(
                        10,
                        "Concrete Pillar",
                        ObstacleKind::Pillar,
                        Vec2::new(0.40, 1.15),
                        Vec2::new(1.20, 1.95),
                        2.40,
                        true,
                        true,
                    ),
                    // Alley dumpster flush against South Alley Wall: hard cover without narrow gap.
                    ObstacleRect::new(
                        11,
                        "Alley Dumpster",
                        ObstacleKind::Furniture,
                        Vec2::new(2.40, -1.95),
                        Vec2::new(3.80, -0.95),
                        1.15,
                        true,
                        true,
                    ),
                ];

                let exits = vec![ExitZone::new(
                    1,
                    "Alley Exit",
                    ExitKind::StreetEnd,
                    Vec2::new(5.90, 0.0),
                    Vec2::new(0.60, 1.85),
                )];

                Self {
                    preset,
                    bounds_min: Vec2::new(-6.50, -2.20),
                    bounds_max: Vec2::new(6.50, 2.20),
                    obstacles,
                    exits,
                    default_player_pos: Vec2::new(-3.20, -0.30),
                    default_player_look_deg: 65.0,
                }
            }
        }
    }

    /// Returns `true` when this terrain defines explicit spatial exit zones.
    pub fn has_exits(&self) -> bool {
        !self.exits.is_empty()
    }

    /// Looks up an exit zone by its numeric ID.
    pub fn exit_by_id(&self, id: u32) -> Option<&ExitZone> {
        self.exits.iter().find(|e| e.id == id)
    }

    /// Returns the IDs of all currently discovered exits in terrain order.
    pub fn discovered_exit_ids(&self) -> Vec<u32> {
        self.exits
            .iter()
            .filter(|e| e.discovered)
            .map(|e| e.id)
            .collect()
    }

    /// Returns `true` if `pos` lies inside `[bounds_min, bounds_max]`.
    pub fn contains_bounds(&self, pos: Vec2) -> bool {
        self.contains_bounds_with_eps(pos, 0.0)
    }

    /// Returns `true` if `pos` lies within `[bounds_min - eps, bounds_max + eps]`.
    pub fn contains_bounds_with_eps(&self, pos: Vec2, eps: f32) -> bool {
        pos.x >= self.bounds_min.x - eps
            && pos.x <= self.bounds_max.x + eps
            && pos.y >= self.bounds_min.y - eps
            && pos.y <= self.bounds_max.y + eps
    }

    /// Clamps `pos` inside `[bounds_min, bounds_max]`.
    pub fn clamp_to_bounds(&self, pos: Vec2) -> Vec2 {
        Vec2::new(
            pos.x.clamp(self.bounds_min.x, self.bounds_max.x),
            pos.y.clamp(self.bounds_min.y, self.bounds_max.y),
        )
    }

    /// Returns `true` if the straight line segment `from -> to` is unobstructed by any
    /// obstacle with `blocks_los == true`.
    pub fn has_line_of_sight(&self, from: Vec2, to: Vec2) -> bool {
        !self
            .obstacles
            .iter()
            .any(|obs| obs.blocks_los && obs.intersects_segment(from, to))
    }

    /// Returns `true` if the segment `from -> to` intersects any `blocks_movement` obstacle
    /// expanded by `radius` meters.
    pub fn intersects_movement_obstacle(&self, from: Vec2, to: Vec2, radius: f32) -> bool {
        self.obstacles
            .iter()
            .any(|obs| obs.blocks_movement && obs.intersects_segment_expanded(from, to, radius))
    }

    /// Returns `true` if a body of radius `radius` centered at `pos` penetrates any
    /// `blocks_movement` obstacle by more than `eps` meters.
    pub fn penetrates_any_movement_obstacle(&self, pos: Vec2, radius: f32, eps: f32) -> bool {
        self.obstacles
            .iter()
            .any(|obs| obs.blocks_movement && obs.penetrates_body(pos, radius, eps))
    }

    /// Pushes `pos` outside all `blocks_movement` obstacles by `radius` meters and clamps to bounds,
    /// forbidding outward ejection across outer map boundaries.
    pub fn push_out_of_obstacles(&self, mut pos: Vec2, radius: f32) -> Vec2 {
        pos = self.clamp_to_bounds(pos);
        for _ in 0..6 {
            let before = pos;
            for obs in &self.obstacles {
                if obs.blocks_movement {
                    pos = obs.push_out_circle_in_bounds(
                        pos,
                        radius,
                        self.bounds_min,
                        self.bounds_max,
                    );
                }
            }
            pos = self.clamp_to_bounds(pos);
            if pos.distance(before) <= 1e-6 {
                break;
            }
        }
        pos
    }

    /// Returns `(id, name, pos, max_hp, role)` default spawn definitions for `preset_scenario_with_terrain`.
    pub fn preset_enemy_spawns(&self, count: usize) -> Vec<(u32, &'static str, Vec2, i32, EnemyRole)> {
        let clamped = count.clamp(1, 3);
        let all = match self.preset {
            TerrainPreset::OpenField => [
                (1, "Engager", Vec2::new(2.2, 0.2), 80, EnemyRole::Engager),
                (2, "Flanker", Vec2::new(1.5, 2.4), 70, EnemyRole::Flanker),
                (3, "Circler", Vec2::new(3.2, -1.8), 75, EnemyRole::Circler),
            ],
            TerrainPreset::RoomWithDoor => [
                (1, "Engager", Vec2::new(1.5, 0.0), 80, EnemyRole::Engager),
                (2, "Flanker", Vec2::new(-2.5, -0.2), 70, EnemyRole::Flanker),
                (3, "Circler", Vec2::new(2.8, -0.6), 75, EnemyRole::Circler),
            ],
            TerrainPreset::AlleyDeadEnd => [
                (1, "Engager", Vec2::new(-1.1, 0.3), 80, EnemyRole::Engager),
                (2, "Flanker", Vec2::new(-0.4, -1.1), 70, EnemyRole::Flanker),
                (3, "Circler", Vec2::new(2.0, 0.4), 75, EnemyRole::Circler),
            ],
        };
        all.into_iter().take(clamped).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_presets_provide_expected_metadata_obstacles_and_exits() {
        assert_eq!(TerrainPreset::ALL.len(), 3);
        assert_eq!(TerrainPreset::default(), TerrainPreset::OpenField);
        assert_eq!(TerrainPreset::OpenField.label(), "OPEN_FIELD");
        assert_eq!(TerrainPreset::RoomWithDoor.label(), "ROOM_WITH_DOOR");
        assert_eq!(TerrainPreset::AlleyDeadEnd.label(), "ALLEY_DEAD_END");

        let open = TerrainMap::from_preset(TerrainPreset::OpenField);
        assert!(open.obstacles.is_empty());
        assert!(open.exits.is_empty());
        assert_eq!(open.bounds_min, Vec2::new(-6.5, -6.5));
        assert_eq!(open.bounds_max, Vec2::new(6.5, 6.5));
        assert_eq!(open.default_player_pos, Vec2::ZERO);

        let room = TerrainMap::from_preset(TerrainPreset::RoomWithDoor);
        assert!(room.has_exits());
        assert_eq!(room.exits.len(), 1);
        assert_eq!(room.exits[0].kind, ExitKind::Door);
        assert!(!room.exits[0].discovered);
        assert!(room.obstacles.iter().any(|o| o.kind == ObstacleKind::Wall && (o.height_m - 2.8).abs() < 0.2));
        assert!(room.obstacles.iter().any(|o| o.kind == ObstacleKind::Furniture && o.height_m >= 0.8 && o.height_m <= 1.25));
        assert!(room.has_line_of_sight(room.default_player_pos, room.exits[0].center));

        let alley = TerrainMap::from_preset(TerrainPreset::AlleyDeadEnd);
        assert!(alley.has_exits());
        assert_eq!(alley.exits.len(), 1);
        assert_eq!(alley.exits[0].kind, ExitKind::StreetEnd);
        assert!(!alley.exits[0].discovered);
        assert!(alley.obstacles.iter().any(|o| o.kind == ObstacleKind::Pillar && (o.height_m - 2.4).abs() < 0.2));
        assert!(alley.obstacles.iter().any(|o| o.kind == ObstacleKind::Wall));
        assert!(alley.has_line_of_sight(alley.default_player_pos, alley.exits[0].center));
    }

    #[test]
    fn obstacle_segment_los_and_circle_pushout_geometry_work() {
        let pillar = ObstacleRect::new(
            1,
            "Pillar",
            ObstacleKind::Pillar,
            Vec2::new(1.0, -0.5),
            Vec2::new(2.0, 0.5),
            2.4,
            true,
            true,
        );

        assert!(pillar.intersects_segment(Vec2::new(0.0, 0.0), Vec2::new(3.0, 0.0)));
        assert!(!pillar.intersects_segment(Vec2::new(0.0, 1.0), Vec2::new(3.0, 1.0)));

        let low_table = ObstacleRect::new(
            2,
            "Table",
            ObstacleKind::Furniture,
            Vec2::new(1.0, -0.5),
            Vec2::new(2.0, 0.5),
            0.85,
            true,
            false,
        );
        let map_with_table = TerrainMap {
            preset: TerrainPreset::RoomWithDoor,
            bounds_min: Vec2::new(-5.0, -5.0),
            bounds_max: Vec2::new(5.0, 5.0),
            obstacles: vec![low_table],
            exits: Vec::new(),
            default_player_pos: Vec2::ZERO,
            default_player_look_deg: 0.0,
        };
        // blocks_los == false allows LOS over waist-high furniture.
        assert!(map_with_table.has_line_of_sight(Vec2::new(0.0, 0.0), Vec2::new(3.0, 0.0)));

        // Pushing a circle out from inside or near the pillar clears ENTITY_COLLISION_RADIUS_M.
        let pushed_inside = pillar.push_out_circle(Vec2::new(1.1, 0.0), ENTITY_COLLISION_RADIUS_M);
        assert!(!pillar.penetrates_body(pushed_inside, ENTITY_COLLISION_RADIUS_M, 1e-4));

        let pushed_edge = pillar.push_out_circle(Vec2::new(0.9, 0.0), ENTITY_COLLISION_RADIUS_M);
        assert!(!pillar.penetrates_body(pushed_edge, ENTITY_COLLISION_RADIUS_M, 1e-4));
        assert!(pushed_edge.x <= 1.0 - ENTITY_COLLISION_RADIUS_M + 1e-4);
    }

    #[test]
    fn exit_zone_contains_and_distance_helpers_are_accurate() {
        let exit = ExitZone::new(
            1,
            "Door",
            ExitKind::Door,
            Vec2::new(-4.0, 0.0),
            Vec2::new(0.5, 0.75),
        );
        assert!(exit.contains(Vec2::new(-4.0, 0.0)));
        assert!(exit.contains(Vec2::new(-3.5, 0.75)));
        assert!(!exit.contains(Vec2::new(-3.0, 0.0)));
        assert!((exit.distance_to(Vec2::new(-4.0, 0.0))).abs() < 1e-5);
        assert!((exit.distance_to(Vec2::new(-2.5, 0.0)) - 1.0).abs() < 1e-5);
        assert_eq!(exit.closest_point(Vec2::new(-2.5, 0.25)), Vec2::new(-3.5, 0.25));
    }

    #[test]
    fn outer_wall_push_out_never_traps_entity_inside_wall_or_out_of_bounds() {
        let cases = [
            (
                TerrainPreset::AlleyDeadEnd,
                vec![
                    Vec2::new(0.0, 2.15),   // past North Alley Wall midline (2.075)
                    Vec2::new(0.0, 2.20),   // on outer North bound
                    Vec2::new(0.0, 2.50),   // beyond outer North bound
                    Vec2::new(0.0, -2.15),  // past South Alley Wall midline
                    Vec2::new(-6.45, 0.0),  // past Dead-End Back Wall midline
                    Vec2::new(-6.50, 2.20), // NW outer corner
                    Vec2::new(0.80, 1.85),  // inside flush Concrete Pillar near North Wall
                    Vec2::new(3.00, -1.85), // inside flush Alley Dumpster near South Wall
                ],
            ),
            (
                TerrainPreset::RoomWithDoor,
                vec![
                    Vec2::new(0.0, 3.45),   // past North Wall midline
                    Vec2::new(0.0, 3.50),   // on outer North bound
                    Vec2::new(4.45, 0.0),   // past East Wall midline
                    Vec2::new(4.50, 3.50),  // NE outer corner
                    Vec2::new(-4.45, 2.0),  // past West Wall North midline
                    Vec2::new(-4.45, -2.0), // past West Wall South midline
                    Vec2::new(-1.80, 3.10), // inside flush Side Counter near North Wall
                ],
            ),
        ];

        for (preset, probes) in cases {
            let terrain = TerrainMap::from_preset(preset);
            for probe in probes {
                let resolved = terrain.push_out_of_obstacles(probe, ENTITY_COLLISION_RADIUS_M);
                assert!(
                    terrain.contains_bounds_with_eps(resolved, 1e-4),
                    "{preset:?}: push_out({probe:?}) = {resolved:?} left bounds"
                );
                assert!(
                    !terrain.penetrates_any_movement_obstacle(
                        resolved,
                        ENTITY_COLLISION_RADIUS_M,
                        1e-3
                    ),
                    "{preset:?}: push_out({probe:?}) = {resolved:?} still penetrates a solid obstacle"
                );
                let second = terrain.push_out_of_obstacles(resolved, ENTITY_COLLISION_RADIUS_M);
                assert!(
                    second.distance(resolved) < 1e-4,
                    "{preset:?}: push_out must stabilize cleanly (first={resolved:?}, second={second:?})"
                );
            }
        }
    }

    #[test]
    fn preset_obstacles_have_no_sub_humanoid_narrow_gaps() {
        const MIN_NAVIGABLE_GAP_M: f32 = 0.70;
        const FLUSH_EPS_M: f32 = 1e-4;

        for preset in TerrainPreset::ALL {
            let terrain = TerrainMap::from_preset(preset);
            let solid: Vec<&ObstacleRect> = terrain
                .obstacles
                .iter()
                .filter(|o| o.blocks_movement)
                .collect();
            for i in 0..solid.len() {
                for j in (i + 1)..solid.len() {
                    let a = solid[i];
                    let b = solid[j];
                    let x_overlap = a.min.x < b.max.x - FLUSH_EPS_M
                        && b.min.x < a.max.x - FLUSH_EPS_M;
                    let y_overlap = a.min.y < b.max.y - FLUSH_EPS_M
                        && b.min.y < a.max.y - FLUSH_EPS_M;

                    if x_overlap && !y_overlap {
                        let gap_y = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
                        assert!(
                            gap_y <= FLUSH_EPS_M || gap_y >= MIN_NAVIGABLE_GAP_M - 1e-4,
                            "{preset:?}: narrow vertical gap {gap_y:.2}m between '{}' and '{}'",
                            a.label,
                            b.label
                        );
                    }
                    if y_overlap && !x_overlap {
                        let gap_x = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
                        assert!(
                            gap_x <= FLUSH_EPS_M || gap_x >= MIN_NAVIGABLE_GAP_M - 1e-4,
                            "{preset:?}: narrow horizontal gap {gap_x:.2}m between '{}' and '{}'",
                            a.label,
                            b.label
                        );
                    }
                }
            }
        }
    }
}
