use std::sync::Arc;

use bevy_ecs::component::Component;
use glam::Vec3;

use crate::Texture;

/// An instance's appearance, separate from its geometry. `tint` multiplies
/// the mesh's own baked vertex colors in the renderer (see `rafgra-
/// viewport`'s push constant); `Default` is white (`Vec3::ONE`), i.e. no
/// change to how the mesh already looks.
///
/// This is also what the editor selection highlight uses -- `Scene::
/// renderables` boosts the *effective* tint for whichever entity is
/// currently selected, without touching this stored, authored value.
///
/// `texture`, if set, is sampled and multiplied into the mesh's color too
/// (see `shader.wgsl`); `None` means "use the renderer's default
/// placeholder", not "no texture" -- materials that don't care about
/// texturing yet don't need to set this. `Arc`, not owned data, so the
/// same texture can be shared across materials without re-uploading it to
/// the GPU more than once (`rafgra-viewport` caches by `Arc` identity).
#[derive(Component, Clone, Debug)]
pub struct Material {
    pub tint: Vec3,
    pub texture: Option<Arc<Texture>>,
}

impl Default for Material {
    fn default() -> Self {
        Self { tint: Vec3::ONE, texture: None }
    }
}
