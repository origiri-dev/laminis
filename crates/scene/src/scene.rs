use std::sync::Arc;

use bevy_ecs::component::Component;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::query::Without;
use bevy_ecs::resource::Resource;
use bevy_ecs::world::World;
use glam::{Mat4, Quat, Vec3};

pub use bevy_ecs::entity::Entity;

use laminis_core::{Material, Mesh, Texture, Transform};

use crate::Camera;
use crate::gizmo::{self, DragPlane, Gizmo, GizmoMode};

/// A node's world-space transform, recomputed every `Scene::update()` from
/// its local `Transform` and its parent's `WorldMatrix` (or `Mat4::
/// IDENTITY` for a root). Separate from `Transform` the same way bevy's
/// own `GlobalTransform` is separate from `Transform` -- one is authored,
/// the other is derived.
#[derive(Component, Clone, Copy, Debug)]
pub struct WorldMatrix(pub Mat4);

/// A node's geometry. `Arc`, not `Rc` -- components must be `Send + Sync`.
#[derive(Component, Clone)]
pub struct MeshRef(pub Arc<Mesh>);

/// The currently-selected entity, if any. One per `Scene` -- multi-select
/// is a follow-up, not implemented here.
#[derive(Resource, Default)]
struct Selection(Option<Entity>);

/// How much brighter the selected entity's tint renders, relative to its
/// authored `Material::tint`. Values above 1.0 just clamp when written to
/// the framebuffer, so no extra clamping code is needed here.
const SELECTION_HIGHLIGHT: f32 = 1.6;

/// One renderable node's resolved draw data, returned by `Scene::
/// renderables`. `texture: None` means "use the renderer's default
/// placeholder" (see `rafgra-viewport`), not "no texture". `always_on_top`
/// is for overlay geometry (the gizmo) that must stay visible regardless
/// of what else occupies that pixel -- `rafgra-viewport` renders it with
/// depth testing disabled, after everything else.
pub struct Renderable {
    pub mesh: Arc<Mesh>,
    pub tint: Vec3,
    pub world: Mat4,
    pub texture: Option<Arc<Texture>>,
    pub always_on_top: bool,
}

/// A hierarchical scene graph, backed by `bevy_ecs`. Parent/child comes
/// from `bevy_ecs`'s own built-in `ChildOf`/`Children` relationship
/// (`bevy_ecs::hierarchy`) -- inserting `ChildOf(parent)` on a child
/// automatically maintains `Children` on the parent. `update()` still does
/// its own top-down world-matrix walk (same logic as before the ECS
/// switch); `bevy_ecs` itself has no spatial semantics, only the entity/
/// component storage and the hierarchy relationship.
pub struct Scene {
    world: World,
    gizmo: Gizmo,
    gizmo_mode: GizmoMode,
    gizmo_drag: Option<GizmoDrag>,
}

/// A snapshot taken once when a gizmo drag starts -- the drag plane and
/// starting value stay fixed for the whole drag, rather than being
/// re-sampled from the entity's own (changing) transform every frame,
/// which would otherwise make them subtly drift as the entity moves.
#[derive(Clone, Copy)]
struct GizmoDrag {
    entity: Entity,
    axis_dir: Vec3,
    plane: DragPlane,
    start_value: f32,
    state: GizmoDragState,
}

/// What a `GizmoDrag` restores from and amends, per `GizmoMode`.
#[derive(Clone, Copy)]
enum GizmoDragState {
    Translate { start_translation: Vec3 },
    Rotate { start_rotation: Quat },
    Scale { start_scale: Vec3 },
}

/// A dragged scale handle can't push its axis through/past zero into a
/// degenerate or negative scale.
const MIN_SCALE_COMPONENT: f32 = 0.01;

impl Default for Scene {
    fn default() -> Self {
        let mut world = World::new();
        world.insert_resource(Selection::default());
        Self { world, gizmo: Gizmo::new(), gizmo_mode: GizmoMode::Translate, gizmo_drag: None }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawns a new root-level node (no parent).
    pub fn spawn(&mut self, name: impl Into<String>) -> Entity {
        self.world
            .spawn((Name(name.into()), Transform::default(), WorldMatrix(Mat4::IDENTITY)))
            .id()
    }

    /// Spawns a new node parented under `parent`.
    pub fn spawn_child(&mut self, parent: Entity, name: impl Into<String>) -> Entity {
        self.world
            .spawn((
                Name(name.into()),
                Transform::default(),
                WorldMatrix(Mat4::IDENTITY),
                ChildOf(parent),
            ))
            .id()
    }

    pub fn set_transform(&mut self, entity: Entity, transform: Transform) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(transform);
        }
    }

    /// Sets or changes the parent of an entity.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        if let Ok(mut e) = self.world.get_entity_mut(child) {
            e.insert(ChildOf(parent));
        }
    }

    /// A renderable node needs a `Material` to be picked up by `renderables`
    /// -- if one hasn't been set yet, this gives it the default (white
    /// tint, i.e. render the mesh's own baked colors unchanged).
    pub fn set_mesh(&mut self, entity: Entity, mesh: Arc<Mesh>) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(MeshRef(mesh));
            if !e.contains::<Material>() {
                e.insert(Material::default());
            }
        }
    }

    pub fn set_material(&mut self, entity: Entity, material: Material) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(material);
        }
    }

    pub fn select(&mut self, entity: Option<Entity>) {
        self.world.resource_mut::<Selection>().0 = entity;
    }

    pub fn selected(&self) -> Option<Entity> {
        self.world.resource::<Selection>().0
    }

    /// Which gizmo handles (move/rotate/scale) are shown/clickable.
    pub fn set_gizmo_mode(&mut self, mode: GizmoMode) {
        self.gizmo_mode = mode;
    }

    fn world_translation(&self, entity: Entity) -> Option<Vec3> {
        self.world.get::<WorldMatrix>(entity).map(|wm| wm.0.w_axis.truncate())
    }

    /// The entity's current local `Transform`, if it has one. Lets a
    /// caller amend one field (e.g. an animation driving only rotation)
    /// without clobbering the rest -- see `set_transform`'s callers in
    /// `apps/editor`.
    pub fn transform(&self, entity: Entity) -> Option<Transform> {
        self.world.get::<Transform>(entity).copied()
    }

    /// If the selected entity's gizmo has a handle under this viewport
    /// point, starts dragging it (claiming the input -- the caller
    /// should not also start an orbit) and returns `true`; otherwise
    /// does nothing and returns `false`.
    pub fn try_begin_gizmo_drag(&mut self, camera: &Camera, ndc_x: f32, ndc_y: f32, aspect: f32) -> bool {
        let Some(entity) = self.selected() else { return false };
        let Some(origin) = self.world_translation(entity) else { return false };
        let (ray_origin, ray_dir) = camera.ray_from_viewport(ndc_x, ndc_y, aspect);
        let Some(axis) = self.gizmo.pick(origin, self.gizmo_mode, ray_origin, ray_dir) else { return false };
        let Some(plane) = gizmo::drag_plane(self.gizmo_mode, axis, origin, camera.eye()) else { return false };
        let Some(start_value) = gizmo::sample_drag(&plane, ray_origin, ray_dir) else { return false };
        let Some(transform) = self.transform(entity) else { return false };
        let state = match self.gizmo_mode {
            GizmoMode::Translate => GizmoDragState::Translate { start_translation: transform.translation },
            GizmoMode::Rotate => GizmoDragState::Rotate { start_rotation: transform.rotation },
            GizmoMode::Scale => GizmoDragState::Scale { start_scale: transform.scale },
        };
        self.gizmo_drag = Some(GizmoDrag { entity, axis_dir: axis.direction(), plane, start_value, state });
        true
    }

    /// No-op if no drag is active.
    pub fn update_gizmo_drag(&mut self, camera: &Camera, ndc_x: f32, ndc_y: f32, aspect: f32) {
        let Some(drag) = self.gizmo_drag else { return };
        let (ray_origin, ray_dir) = camera.ray_from_viewport(ndc_x, ndc_y, aspect);
        let Some(value) = gizmo::sample_drag(&drag.plane, ray_origin, ray_dir) else { return };
        let Some(mut transform) = self.transform(drag.entity) else { return };
        match drag.state {
            GizmoDragState::Translate { start_translation } => {
                transform.translation = start_translation + drag.axis_dir * (value - drag.start_value);
            }
            GizmoDragState::Rotate { start_rotation } => {
                // The angle comes from `atan2`, so a value crossing the
                // +-PI branch cut during the drag would otherwise jump
                // by a full turn; wrapping into (-PI, PI] undoes that
                // once. A single drag spanning more than one full turn
                // still wraps incorrectly -- release and re-grab to
                // continue past that (not fixed here).
                let mut delta = value - drag.start_value;
                if delta > std::f32::consts::PI {
                    delta -= std::f32::consts::TAU;
                } else if delta < -std::f32::consts::PI {
                    delta += std::f32::consts::TAU;
                }
                transform.rotation = Quat::from_axis_angle(drag.axis_dir, delta) * start_rotation;
            }
            GizmoDragState::Scale { start_scale } => {
                let delta = value - drag.start_value;
                transform.scale =
                    (start_scale + drag.axis_dir * delta).max(Vec3::splat(MIN_SCALE_COMPONENT));
            }
        }
        self.set_transform(drag.entity, transform);
    }

    /// Ends any active drag. Returns whether one was active (so callers
    /// can tell a drag-release apart from a plain click).
    pub fn end_gizmo_drag(&mut self) -> bool {
        self.gizmo_drag.take().is_some()
    }

    /// Recomputes every node's `WorldMatrix` from its local `Transform`
    /// and its parent's `WorldMatrix`, walking down from the roots (nodes
    /// with no `ChildOf`). Unconditional full recompute every call, same
    /// as before the ECS switch -- still a correctness-over-optimization
    /// choice at this object count, not a regression.
    pub fn update(&mut self) {
        let roots: Vec<Entity> = self
            .world
            .query_filtered::<Entity, Without<ChildOf>>()
            .iter(&self.world)
            .collect();
        for root in roots {
            self.propagate(root, Mat4::IDENTITY);
        }
    }

    fn propagate(&mut self, entity: Entity, parent_world: Mat4) {
        let local = self
            .world
            .get::<Transform>(entity)
            .map(Transform::matrix)
            .unwrap_or(Mat4::IDENTITY);
        let world_matrix = parent_world * local;
        if let Some(mut wm) = self.world.get_mut::<WorldMatrix>(entity) {
            wm.0 = world_matrix;
        }

        let children: Vec<Entity> = self
            .world
            .get::<Children>(entity)
            .map(|children| children.iter().copied().collect())
            .unwrap_or_default();
        for child in children {
            self.propagate(child, world_matrix);
        }
    }

    /// Every renderable node's mesh, effective tint (authored `Material::
    /// tint`, boosted if selected), texture, and world matrix. Owned
    /// `Vec`, not a borrowing iterator -- `World::query` needs `&mut
    /// World` even to read, so this can't lazily borrow `&self.world`
    /// across calls the way the pre-ECS `iter_renderable` did.
    pub fn renderables(&mut self) -> Vec<Renderable> {
        let selected = self.selected();
        let gizmo_origin = selected.and_then(|entity| self.world_translation(entity));
        let mut query = self.world.query::<(Entity, &MeshRef, &Material, &WorldMatrix)>();
        let mut renderables: Vec<Renderable> = query
            .iter(&self.world)
            .map(|(entity, mesh_ref, material, world_matrix)| {
                let mut tint = material.tint;
                if Some(entity) == selected {
                    tint *= SELECTION_HIGHLIGHT;
                }
                Renderable {
                    mesh: mesh_ref.0.clone(),
                    tint,
                    world: world_matrix.0,
                    texture: material.texture.clone(),
                    always_on_top: false,
                }
            })
            .collect();
        if let Some(origin) = gizmo_origin {
            renderables.extend(self.gizmo.renderables(origin, self.gizmo_mode));
        }
        renderables
    }

    /// Every named entity's outliner row: `(entity, name, is_selected)`.
    /// Flat, no hierarchy indentation yet -- includes non-renderable nodes
    /// too (e.g. a pivot with no mesh), same as a real scene outliner.
    pub fn outliner_rows(&mut self) -> Vec<(Entity, String, bool)> {
        let selected = self.selected();
        let mut query = self.world.query::<(Entity, &Name)>();
        query
            .iter(&self.world)
            .map(|(entity, name)| (entity, name.0.clone(), Some(entity) == selected))
            .collect()
    }

    /// Casts a ray from the camera through the given viewport-relative NDC
    /// point (`-1..1` on both axes, same Y-down convention `Camera::
    /// projection_matrix` already uses) and returns the nearest renderable
    /// entity it hits, if any -- tested per-triangle (Möller-Trumbore), not
    /// against a loose bounding box, so a click only lands on the actual
    /// mesh surface.
    ///
    /// The ray is transformed into each entity's local space to test (so
    /// per-entity scale/rotation just works), but the hit distance used to
    /// decide *which* entity is nearest is converted back to a world-space
    /// distance before comparing across entities -- comparing the raw
    /// local-space `t` directly would be wrong whenever two entities have
    /// different scale (e.g. this scene's `orbiter_a`/`orbiter_b` at scale
    /// 0.5 next to others at scale 1.0: the same world-space distance is a
    /// *different* local `t` for each, so picking "smallest local t" would
    /// pick the wrong one).
    pub fn pick(&mut self, camera: &Camera, ndc_x: f32, ndc_y: f32, aspect: f32) -> Option<Entity> {
        let (origin, direction) = camera.ray_from_viewport(ndc_x, ndc_y, aspect);
        let mut query = self.world.query::<(Entity, &MeshRef, &WorldMatrix)>();
        let mut best: Option<(Entity, f32)> = None;
        for (entity, mesh_ref, world_matrix) in query.iter(&self.world) {
            let inv_world = world_matrix.0.inverse();
            let local_origin = inv_world.transform_point3(origin);
            let local_dir = inv_world.transform_vector3(direction).normalize();
            for tri in mesh_ref.0.vertices.chunks_exact(3) {
                let v0 = Vec3::from(tri[0].position);
                let v1 = Vec3::from(tri[1].position);
                let v2 = Vec3::from(tri[2].position);
                let Some(local_t) = ray_triangle(local_origin, local_dir, v0, v1, v2) else {
                    continue;
                };
                let local_hit = local_origin + local_dir * local_t;
                let world_hit = world_matrix.0.transform_point3(local_hit);
                let world_t = (world_hit - origin).dot(direction);
                if world_t >= 0.0 && best.map(|(_, best_t)| world_t < best_t).unwrap_or(true) {
                    best = Some((entity, world_t));
                }
            }
        }
        best.map(|(entity, _)| entity)
    }

    /// Clears all entities from the scene world, resetting selection.
    pub fn clear(&mut self) {
        self.world = World::new();
        self.world.insert_resource(Selection::default());
        self.gizmo_drag = None;
    }

    /// Takes a snapshot of all named entities in the scene for serialization.
    pub fn snapshot_entities(&mut self) -> Vec<SceneEntitySnapshot> {
        let mut query = self.world.query::<(
            Entity,
            &Name,
            Option<&Transform>,
            Option<&Material>,
            Option<&MeshRef>,
            Option<&ChildOf>,
        )>();
        query
            .iter(&self.world)
            .map(|(entity, name, transform, material, mesh_ref, child_of)| {
                SceneEntitySnapshot {
                    entity,
                    name: name.0.clone(),
                    parent: child_of.map(|c| c.0),
                    transform: transform.copied().unwrap_or_default(),
                    tint: material.map(|m| m.tint),
                    has_mesh: mesh_ref.is_some(),
                }
            })
            .collect()
    }
}

/// Möller-Trumbore ray-triangle intersection, all in the same space.
/// Returns the hit distance along `dir` (which must be unit length), if
/// any and if it's in front of `origin`.
pub(crate) fn ray_triangle(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    const EPSILON: f32 = 1e-6;
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let h = dir.cross(edge2);
    let a = edge1.dot(h);
    if a.abs() < EPSILON {
        return None; // ray parallel to the triangle's plane
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * edge2.dot(q);
    if t > EPSILON { Some(t) } else { None }
}

#[derive(Component)]
pub struct Name(pub String);

/// Serializable snapshot of a scene entity.
#[derive(Clone, Debug)]
pub struct SceneEntitySnapshot {
    pub entity: Entity,
    pub name: String,
    pub parent: Option<Entity>,
    pub transform: Transform,
    pub tint: Option<Vec3>,
    pub has_mesh: bool,
}
