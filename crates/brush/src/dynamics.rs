//! How brush files said what pressure does before [`DynamicSetting`] did all of it. Only read.

use serde::Deserialize;

use crate::dynamic::DynamicSetting;

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[doc(hidden)]
pub struct OldDynamics {
    #[serde(default)]
    pressure_size: bool,
    #[serde(default)]
    min_size_ratio: f32,
    #[serde(default)]
    pressure_opacity: bool,
    #[serde(default)]
    min_opacity_ratio: f32,
}

impl OldDynamics {
    /// Its curves were never anything but the smooth one.
    pub(crate) fn size(&self) -> Option<DynamicSetting> {
        self.pressure_size
            .then(|| DynamicSetting::pressure(self.min_size_ratio))
    }

    pub(crate) fn flow(&self) -> Option<DynamicSetting> {
        self.pressure_opacity
            .then(|| DynamicSetting::pressure(self.min_opacity_ratio))
    }
}
