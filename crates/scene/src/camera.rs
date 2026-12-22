use glam::{Mat4, Vec3, Vec4};

const MIN_PITCH: f32 = -89.0_f32.to_radians();
const MAX_PITCH: f32 = 89.0_f32.to_radians();
const MIN_DISTANCE: f32 = 1.0;
const MAX_DISTANCE: f32 = 50.0;

/// An orbit camera: `eye` is derived from spherical coordinates (`yaw`,
/// `pitch`, `distance`) around `target`, rather than stored directly, so
/// orbit/pan/zoom are simple, order-independent updates to those fields.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: Vec3,
    /// Radians, rotation around world Y.
    pub yaw: f32,
    /// Radians, elevation above the target's horizontal plane; clamped
    /// away from the poles so `view_matrix` never degenerates.
    pub pitch: f32,
    /// Distance from `target`; clamped to stay positive and bounded.
    pub distance: f32,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 20.0_f32.to_radians(),
            distance: 10.5,
            fov_y_radians: 50.0_f32.to_radians(),
            near: 0.1,
            far: 100.0,
        }
    }
}

impl Camera {
    pub fn eye(&self) -> Vec3 {
        let x = self.distance * self.pitch.cos() * self.yaw.sin();
        let y = self.distance * self.pitch.sin();
        let z = self.distance * self.pitch.cos() * self.yaw.cos();
        self.target + Vec3::new(x, y, z)
    }

    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Y)
    }

    /// `proj::vulkan::perspective` outputs Y-down NDC, matching Vulkan's
    /// clip space -- but the Y sign is flipped *again* here, to
    /// compensate for a vertical flip confirmed empirically somewhere
    /// between the Vulkan-rendered texture and its on-screen display
    /// (root cause not pinned down, likely in the wgpu/Vulkan/Slint
    /// texture-display interop; without this, rendered content -- e.g.
    /// the demo pyramid -- appeared upside down). This flip happens at
    /// the vertex stage, before rasterization, so it also flips the
    /// effective winding seen by the rasterizer -- `rafgra-viewport`'s
    /// pipeline compensates with `front_face: COUNTER_CLOCKWISE` (it was
    /// `CLOCKWISE` before this fix).
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let mut proj =
            glam::camera::rh::proj::vulkan::perspective(self.fov_y_radians, aspect, self.near, self.far);
        proj.y_axis.y = -proj.y_axis.y;
        proj
    }

    /// Rotates the camera around `target`. Units: radians.
    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(MIN_PITCH, MAX_PITCH);
    }

    /// Moves `target` along the camera's current right/up directions (in
    /// the view plane), not world axes, so panning feels consistent at any
    /// orbit angle. Units: world-space distance.
    pub fn pan(&mut self, right_amount: f32, up_amount: f32) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        self.target += right * right_amount + up * up_amount;
    }

    /// Moves the camera toward/away from `target`. Units: world-space distance.
    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance + delta).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// A world-space ray from the eye through the given viewport-relative
    /// NDC point (`-1..1` on both axes, same Y-down convention
    /// `projection_matrix` already uses -- so this is the direct inverse of
    /// how a vertex gets projected to screen). Returns `(origin,
    /// direction)`; `direction` is normalized. For picking: cast this
    /// against scene geometry.
    pub fn ray_from_viewport(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv_view_proj = (self.projection_matrix(aspect) * self.view_matrix()).inverse();
        let far = inv_view_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let far = far.truncate() / far.w;
        let origin = self.eye();
        let direction = (far - origin).normalize();
        (origin, direction)
    }
}
