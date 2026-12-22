//! A viewport gizmo: three colored axis handles drawn at a selected
//! entity's world position, draggable to translate/rotate/scale it
//! along world X/Y/Z. Only one `GizmoMode`'s handles are shown/clickable
//! at a time (switched by the caller -- see `Scene::set_gizmo_mode`) so
//! the three kinds don't overlap and fight for clicks. Pure geometry/
//! math -- no `Entity`/ECS knowledge here, that orchestration lives in
//! `Scene` (the only module that uses this one).

use std::f32::consts::TAU;
use std::sync::Arc;

use glam::{Mat4, Vec3};

use laminis_core::{Mesh, Vertex};

use crate::Renderable;
use crate::scene::ray_triangle;

/// Which gizmo handles are shown/clickable. Only this type crosses
/// `rafgra-scene`'s boundary -- everything else in this module is
/// `pub(crate)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GizmoMode {
    Translate,
    Rotate,
    Scale,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GizmoAxis {
    X,
    Y,
    Z,
}

impl GizmoAxis {
    pub(crate) const ALL: [GizmoAxis; 3] = [GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z];

    pub(crate) fn direction(self) -> Vec3 {
        match self {
            GizmoAxis::X => Vec3::X,
            GizmoAxis::Y => Vec3::Y,
            GizmoAxis::Z => Vec3::Z,
        }
    }

    fn color(self) -> [f32; 3] {
        match self {
            GizmoAxis::X => [1.0, 0.0, 0.0],
            GizmoAxis::Y => [0.0, 1.0, 0.0],
            GizmoAxis::Z => [0.0, 0.0, 1.0],
        }
    }

    /// `(perp_a, perp_b, axis)` as a cyclic permutation of `(X, Y, Z)` --
    /// always the same handedness as `(X, Y, Z)` itself, so `box_vertices`
    /// below never needs to special-case winding per axis.
    fn basis(self) -> (Vec3, Vec3, Vec3) {
        match self {
            GizmoAxis::X => (Vec3::Y, Vec3::Z, Vec3::X),
            GizmoAxis::Y => (Vec3::Z, Vec3::X, Vec3::Y),
            GizmoAxis::Z => (Vec3::X, Vec3::Y, Vec3::Z),
        }
    }
}

const SHAFT_HALF_WIDTH: f32 = 0.025;
const SHAFT_END: f32 = 0.75;
const CAP_HALF_WIDTH: f32 = 0.06;
const CAP_END: f32 = 0.95;

const RING_RADIUS: f32 = 0.9;
const RING_THICKNESS: f32 = 0.025;
const RING_SEGMENTS: usize = 32;

const SCALE_TIP_HALF_WIDTH: f32 = 0.08;
const SCALE_TIP_CENTER: f32 = SHAFT_END + SCALE_TIP_HALF_WIDTH;

/// One box spanning `axis_range` along `axis`, `+-half_a`/`+-half_b` along
/// `perp_a`/`perp_b` -- the same 8-corner/12-triangle structure as
/// `Mesh::cube`'s `LOCAL_CUBE`, just with a generalized (non-unit,
/// possibly offset) basis instead of raw X/Y/Z. Requires `(perp_a,
/// perp_b, axis)` to be right-handed and orthonormal for the winding to
/// come out correct.
fn box_vertices(
    axis: Vec3,
    perp_a: Vec3,
    perp_b: Vec3,
    axis_range: (f32, f32),
    half_a: f32,
    half_b: f32,
    color: [f32; 3],
) -> Vec<Vertex> {
    let near = axis * axis_range.0;
    let far = axis * axis_range.1;
    let corner = |along: Vec3, sa: f32, sb: f32| along + perp_a * (sa * half_a) + perp_b * (sb * half_b);
    let p0 = corner(far, -1.0, -1.0);
    let p1 = corner(far, 1.0, -1.0);
    let p2 = corner(far, 1.0, 1.0);
    let p3 = corner(far, -1.0, 1.0);
    let p4 = corner(near, -1.0, -1.0);
    let p5 = corner(near, 1.0, -1.0);
    let p6 = corner(near, 1.0, 1.0);
    let p7 = corner(near, -1.0, 1.0);
    let faces: [[Vec3; 3]; 12] = [
        [p0, p1, p2], [p0, p2, p3], // far cap (+axis)
        [p4, p6, p5], [p4, p7, p6], // near cap (-axis)
        [p1, p6, p2], [p1, p5, p6], // +perp_a side
        [p0, p7, p4], [p0, p3, p7], // -perp_a side
        [p3, p2, p6], [p3, p6, p7], // +perp_b side
        [p0, p5, p1], [p0, p4, p5], // -perp_b side
    ];
    faces
        .into_iter()
        .flatten()
        .map(|position| Vertex { position: position.into(), color, uv: [0.0, 0.0] })
        .collect()
}

/// A thin shaft plus a wider end cap, both along `axis` -- an arrow
/// handle, not a true cube. `uv` is `[0.0, 0.0]` on every vertex so it
/// samples one flat texel of whatever default texture is bound, the same
/// trick the UV-less pyramid fixture already relies on (see
/// `Mesh::load_gltf`) -- no dedicated gizmo texture/material needed.
fn arrow_mesh(axis: GizmoAxis) -> Mesh {
    let (perp_a, perp_b, axis_dir) = axis.basis();
    let color = axis.color();
    let mut vertices = box_vertices(axis_dir, perp_a, perp_b, (0.0, SHAFT_END), SHAFT_HALF_WIDTH, SHAFT_HALF_WIDTH, color);
    vertices.extend(box_vertices(axis_dir, perp_a, perp_b, (SHAFT_END, CAP_END), CAP_HALF_WIDTH, CAP_HALF_WIDTH, color));
    Mesh { vertices }
}

/// The same shaft as `arrow_mesh`, but tipped with a true cube (equal
/// half-extent along the axis and both perpendiculars) instead of an
/// elongated cap -- visually distinct from the move handle.
fn scale_handle_mesh(axis: GizmoAxis) -> Mesh {
    let (perp_a, perp_b, axis_dir) = axis.basis();
    let color = axis.color();
    let mut vertices = box_vertices(axis_dir, perp_a, perp_b, (0.0, SHAFT_END), SHAFT_HALF_WIDTH, SHAFT_HALF_WIDTH, color);
    vertices.extend(box_vertices(
        axis_dir,
        perp_a,
        perp_b,
        (SCALE_TIP_CENTER - SCALE_TIP_HALF_WIDTH, SCALE_TIP_CENTER + SCALE_TIP_HALF_WIDTH),
        SCALE_TIP_HALF_WIDTH,
        SCALE_TIP_HALF_WIDTH,
        color,
    ));
    Mesh { vertices }
}

/// A ring of radius `RING_RADIUS` in the plane perpendicular to `axis`,
/// approximated by `RING_SEGMENTS` straight segments -- each one more
/// call to `box_vertices`, using the segment's own tangent/radial
/// directions as its basis (`axis_dir.cross(radial) == tangent`, the
/// same cyclic relationship `box_vertices` already relies on for
/// correct winding), then translated out to the segment's position on
/// the circle.
fn ring_mesh(axis: GizmoAxis) -> Mesh {
    let (perp_a, perp_b, axis_dir) = axis.basis();
    let color = axis.color();
    let radial = |theta: f32| perp_a * theta.cos() + perp_b * theta.sin();
    let mut vertices = Vec::new();
    for i in 0..RING_SEGMENTS {
        let theta0 = i as f32 / RING_SEGMENTS as f32 * TAU;
        let theta1 = (i + 1) as f32 / RING_SEGMENTS as f32 * TAU;
        let theta_mid = (theta0 + theta1) * 0.5;
        let p0 = radial(theta0) * RING_RADIUS;
        let p1 = radial(theta1) * RING_RADIUS;
        let center = (p0 + p1) * 0.5;
        let half_len = (p1 - p0).length() * 0.5;
        let tangent = -perp_a * theta_mid.sin() + perp_b * theta_mid.cos();
        let segment = box_vertices(
            tangent,
            axis_dir,
            radial(theta_mid),
            (-half_len, half_len),
            RING_THICKNESS,
            RING_THICKNESS,
            color,
        );
        vertices.extend(segment.into_iter().map(|mut vertex| {
            vertex.position = (Vec3::from(vertex.position) + center).into();
            vertex
        }));
    }
    Mesh { vertices }
}

pub(crate) struct Gizmo {
    translate: [Arc<Mesh>; 3],
    rotate: [Arc<Mesh>; 3],
    scale: [Arc<Mesh>; 3],
}

impl Gizmo {
    pub(crate) fn new() -> Self {
        Self {
            translate: GizmoAxis::ALL.map(|axis| Arc::new(arrow_mesh(axis))),
            rotate: GizmoAxis::ALL.map(|axis| Arc::new(ring_mesh(axis))),
            scale: GizmoAxis::ALL.map(|axis| Arc::new(scale_handle_mesh(axis))),
        }
    }

    fn meshes(&self, mode: GizmoMode) -> &[Arc<Mesh>; 3] {
        match mode {
            GizmoMode::Translate => &self.translate,
            GizmoMode::Rotate => &self.rotate,
            GizmoMode::Scale => &self.scale,
        }
    }

    pub(crate) fn renderables(&self, origin: Vec3, mode: GizmoMode) -> Vec<Renderable> {
        self.meshes(mode)
            .iter()
            .map(|mesh| Renderable {
                mesh: mesh.clone(),
                tint: Vec3::ONE,
                world: Mat4::from_translation(origin),
                texture: None,
                // The gizmo must stay visible even when it's behind the
                // object it's attached to -- see `rafgra-viewport`'s
                // overlay pipeline.
                always_on_top: true,
            })
            .collect()
    }

    /// Per-triangle Moller-Trumbore against each axis's mesh for the
    /// active `mode`, offsetting local positions by `origin` directly
    /// (no inverse-matrix needed -- the gizmo's world transform is a
    /// pure translation). Returns the nearest axis hit, if any.
    pub(crate) fn pick(&self, origin: Vec3, mode: GizmoMode, ray_origin: Vec3, ray_dir: Vec3) -> Option<GizmoAxis> {
        let mut best: Option<(GizmoAxis, f32)> = None;
        for (axis, mesh) in GizmoAxis::ALL.into_iter().zip(self.meshes(mode)) {
            for tri in mesh.vertices.chunks_exact(3) {
                let v0 = Vec3::from(tri[0].position) + origin;
                let v1 = Vec3::from(tri[1].position) + origin;
                let v2 = Vec3::from(tri[2].position) + origin;
                if let Some(t) = ray_triangle(ray_origin, ray_dir, v0, v1, v2) {
                    if best.map(|(_, best_t)| t < best_t).unwrap_or(true) {
                        best = Some((axis, t));
                    }
                }
            }
        }
        best.map(|(axis, _)| axis)
    }
}

/// A plane to intersect the viewport ray against while dragging, plus
/// enough to turn that intersection into a single scalar: a signed
/// linear offset along `axis_dir` (translate/scale), or an angle around
/// it (rotate). Captured once at drag-start (see `Scene::
/// try_begin_gizmo_drag`) so it stays fixed for the whole drag rather
/// than drifting as the entity's own position/rotation changes.
#[derive(Clone, Copy)]
pub(crate) enum DragPlane {
    Linear { axis_dir: Vec3, plane_point: Vec3, plane_normal: Vec3 },
    Angular { axis_dir: Vec3, perp_a: Vec3, perp_b: Vec3, plane_point: Vec3 },
}

/// The plane to drag `axis`'s handle against in `mode`, through
/// `origin`. `None` when the camera looks straight down the axis (a
/// known, accepted limitation: dragging just stops responding until
/// the view angle changes).
pub(crate) fn drag_plane(mode: GizmoMode, axis: GizmoAxis, origin: Vec3, eye: Vec3) -> Option<DragPlane> {
    let axis_dir = axis.direction();
    match mode {
        GizmoMode::Translate | GizmoMode::Scale => {
            let plane_normal = drag_plane_normal(axis_dir, eye, origin)?;
            Some(DragPlane::Linear { axis_dir, plane_point: origin, plane_normal })
        }
        GizmoMode::Rotate => {
            let (perp_a, perp_b, _) = axis.basis();
            Some(DragPlane::Angular { axis_dir, perp_a, perp_b, plane_point: origin })
        }
    }
}

/// The camera-facing plane containing the axis line through `origin` --
/// see `drag_plane`'s doc comment for why this keeps the intersection
/// numerically stable.
fn drag_plane_normal(axis_dir: Vec3, eye: Vec3, origin: Vec3) -> Option<Vec3> {
    let eye_dir = (eye - origin).normalize_or_zero();
    let tangent = axis_dir.cross(eye_dir);
    if tangent.length_squared() < 1e-6 {
        return None;
    }
    Some(tangent.cross(axis_dir).normalize())
}

fn ray_plane_hit(ray_origin: Vec3, ray_dir: Vec3, plane_point: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_point - ray_origin).dot(plane_normal) / denom;
    Some(ray_origin + ray_dir * t)
}

/// Intersects the ray with `plane` and reduces the hit point to a single
/// scalar: the signed distance along `axis_dir` from `plane_point`
/// (`Linear`), or the hit's angle in the `(perp_a, perp_b)` basis
/// (`Angular`, via `atan2` -- range `(-PI, PI]`). `None` if the ray is
/// parallel to the plane.
pub(crate) fn sample_drag(plane: &DragPlane, ray_origin: Vec3, ray_dir: Vec3) -> Option<f32> {
    match *plane {
        DragPlane::Linear { axis_dir, plane_point, plane_normal } => {
            let hit = ray_plane_hit(ray_origin, ray_dir, plane_point, plane_normal)?;
            Some((hit - plane_point).dot(axis_dir))
        }
        DragPlane::Angular { axis_dir, perp_a, perp_b, plane_point } => {
            let hit = ray_plane_hit(ray_origin, ray_dir, plane_point, axis_dir)?;
            let v = hit - plane_point;
            Some(v.dot(perp_b).atan2(v.dot(perp_a)))
        }
    }
}
