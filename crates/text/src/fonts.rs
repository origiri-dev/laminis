//! The fonts of the system: one collection for the whole process, read when first asked for.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use fontique::{
    Attributes, Blob, Collection, CollectionOptions, FallbackKey, FontStyle, FontWeight, FontWidth,
    GenericFamily, Language, QueryFamily, QueryFont, QueryStatus, Script, SourceCache,
};
use harfrust::{FontRef, ShaperData, ShaperInstance};
use skrifa::instance::Size;
use skrifa::raw::TableProvider;
use skrifa::{GlyphId, MetadataProvider};

/// A font file at some weight.
pub(crate) struct Face {
    blob: Blob<u8>,
    index: u32,
    pub shaper: ShaperData,
    pub instance: ShaperInstance,
    pub units_per_em: f32,
    /// Whether it says how its glyphs follow each other down the page.
    pub is_vertical: bool,
    /// How far it is leaned, for it has no slanted form of its own: across per upright pixel.
    pub lean: f32,
}

impl Face {
    fn new(font: &QueryFont) -> Option<Self> {
        let file = FontRef::from_index(font.blob.as_ref(), font.index).ok()?;
        let units_per_em = f32::from(file.head().ok()?.units_per_em());
        let settings = font.synthesis.variation_settings().iter();
        let settings = settings.map(|&(tag, value)| (skrifa::Tag::new(&tag.to_be_bytes()), value));
        Some(Self {
            shaper: ShaperData::new(&file),
            instance: ShaperInstance::from_variations(&file, settings),
            units_per_em,
            is_vertical: file.vmtx().is_ok(),
            lean: font.synthesis.skew().map_or(0.0, |angle| angle.to_radians().tan()),
            index: font.index,
            blob: font.blob.clone(),
        })
    }

    pub fn font(&self) -> FontRef<'_> {
        FontRef::from_index(self.blob.as_ref(), self.index).expect("it was read before")
    }

    pub fn glyph(&self, c: char) -> Option<GlyphId> {
        self.font().charmap().map(c)
    }

    /// Whether it has an outline for a character: pictures of emoji are not drawn.
    fn draws(&self, c: char) -> bool {
        let Some(glyph) = self.glyph(c) else {
            return false;
        };
        c.is_whitespace() || self.font().outline_glyphs().get(glyph).is_some_and(|outline| {
            let mut pen = Any(false);
            let coords = self.instance.coords();
            let settings = skrifa::outline::DrawSettings::unhinted(Size::unscaled(), coords);
            outline.draw(settings, &mut pen).is_ok() && pen.0
        })
    }
}

/// Whether anything is drawn.
struct Any(bool);

impl skrifa::outline::OutlinePen for Any {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {
        self.0 = true;
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {
        self.0 = true;
    }
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {
        self.0 = true;
    }
    fn close(&mut self) {}
}

type Style = (String, u16, bool);

struct Fonts {
    collection: Collection,
    sources: SourceCache,
    /// The faces to look for a character in, best first.
    chains: HashMap<Style, Arc<[Arc<Face>]>>,
    /// Which face has a character none of a chain has.
    elsewhere: HashMap<char, Option<Arc<Face>>>,
}

static FONTS: LazyLock<Mutex<Fonts>> = LazyLock::new(|| {
    Mutex::new(Fonts {
        collection: Collection::new(CollectionOptions::default()),
        sources: SourceCache::default(),
        chains: HashMap::new(),
        elsewhere: HashMap::new(),
    })
});

fn fonts() -> MutexGuard<'static, Fonts> {
    FONTS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn japanese(script: [u8; 4]) -> FallbackKey {
    let language = Language::parse("ja").ok();
    FallbackKey::new(Script::from_bytes(script), language.as_ref())
}

/// The names of all font families, sorted.
pub fn families() -> Vec<String> {
    let mut fonts = fonts();
    let names = fonts.collection.family_names().filter(|name| !name.starts_with('.'));
    let mut names: Vec<String> = names.map(String::from).collect();
    names.sort_by_key(|name| name.to_lowercase());
    names.dedup();
    names
}

pub fn has_family(name: &str) -> bool {
    fonts().collection.family_id(name).is_some()
}

/// The family for new text: the system's for Japanese.
pub fn default_family() -> String {
    let fonts = &mut *fonts();
    let mut ids: Vec<_> = fonts.collection.fallback_families(japanese(*b"Hani")).collect();
    ids.extend(fonts.collection.generic_families(GenericFamily::SansSerif));
    let mut names = ids.into_iter().filter_map(|id| fonts.collection.family_name(id).map(String::from));
    names.next().unwrap_or_default()
}

/// The weights a family has, lightest first.
pub fn weights(family: &str) -> Vec<u16> {
    let Some(family) = fonts().collection.family_by_name(family) else {
        return vec![400];
    };
    let mut weights = Vec::new();
    for font in family.fonts() {
        let axis = font.axes().iter().find(|axis| axis.tag.to_be_bytes() == *b"wght");
        match axis {
            Some(axis) => weights.extend(
                (1..=9u16).map(|n| n * 100).filter(|&w| f32::from(w) >= axis.min && f32::from(w) <= axis.max),
            ),
            None => weights.push(font.weight().value().round() as u16),
        }
    }
    weights.sort_unstable();
    weights.dedup();
    weights
}

/// The faces to look for characters in, best first.
pub(crate) fn chain(family: &str, weight: u16, italic: bool) -> Arc<[Arc<Face>]> {
    let style = (family.to_string(), weight, italic);
    let fonts = &mut *fonts();
    if let Some(chain) = fonts.chains.get(&style) {
        return chain.clone();
    }
    let mut ids = Vec::new();
    ids.extend(fonts.collection.family_id(family));
    for script in [*b"Hani", *b"Hira", *b"Latn"] {
        ids.extend(fonts.collection.fallback_families(japanese(script)));
    }
    ids.extend(fonts.collection.generic_families(GenericFamily::SansSerif));
    let mut seen = Vec::new();
    ids.retain(|id| {
        let new = !seen.contains(id);
        seen.push(*id);
        new
    });
    let mut query = fonts.collection.query(&mut fonts.sources);
    query.set_attributes(attributes(weight, italic));
    query.set_families(ids.into_iter().map(QueryFamily::Id));
    let mut chain = Vec::new();
    query.matches_with(|font| {
        chain.extend(Face::new(font).map(Arc::new));
        QueryStatus::Continue
    });
    drop(query);
    let chain: Arc<[Arc<Face>]> = chain.into();
    fonts.chains.insert(style, chain.clone());
    chain
}

fn attributes(weight: u16, italic: bool) -> Attributes {
    let slant = if italic { FontStyle::Italic } else { FontStyle::Normal };
    Attributes::new(FontWidth::NORMAL, slant, FontWeight::new(f32::from(weight)))
}

/// The best face that draws a character; the first one if none does.
pub(crate) fn face_for(chain: &[Arc<Face>], c: char) -> Option<Arc<Face>> {
    if let Some(face) = chain.iter().find(|face| face.draws(c)) {
        return Some(face.clone());
    }
    if c.is_control() || c.is_whitespace() {
        return chain.first().cloned();
    }
    let fonts = &mut *fonts();
    if !fonts.elsewhere.contains_key(&c) {
        let mut names: Vec<_> = fonts.collection.family_names().map(String::from).collect();
        names.sort();
        let mut query = fonts.collection.query(&mut fonts.sources);
        query.set_families(names.iter().map(|name| QueryFamily::Named(name)));
        let mut found = None;
        query.matches_with(|font| {
            let has = font.charmap().is_some_and(|map| map.map(c).is_some());
            let face = has.then(|| Face::new(font)).flatten().filter(|face| face.draws(c));
            found = face.map(Arc::new);
            if found.is_some() { QueryStatus::Stop } else { QueryStatus::Continue }
        });
        drop(query);
        fonts.elsewhere.insert(c, found);
    }
    fonts.elsewhere[&c].clone().or_else(|| chain.first().cloned())
}
