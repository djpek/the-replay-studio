//! Stand-in materials for car parts whose shared textures sit in LMU's
//! encrypted Core archives (interior plastics, carbon, alcantara, driver suit,
//! gloves, boots, helmet, harness). tools/standins.py works out a material
//! class, colour, roughness and tiling for each from the game's material JSON
//! and writes models/lmu/standins.json plus tiling detail textures.
//!
//! Textured kinds (carbon / fabric / leather) tile through `uv_transform`,
//! which in Bevy also scales UV1, so those drop their baked AO; the plain
//! kinds (grain / brushed) keep their AO and only take colour/roughness.

use bevy::gltf::GltfMaterialName;
use bevy::image::{ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor};
use bevy::math::Affine2;
use bevy::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(serde::Deserialize, Clone)]
pub struct Standin {
    pub kind: String,
    pub color: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    #[serde(default)]
    pub coat: f32,
    #[serde(default = "one")]
    pub tile: f32,
}

fn one() -> f32 {
    1.0
}

#[derive(Resource, Default)]
pub struct Standins {
    table: HashMap<String, Standin>,
    textures: HashMap<String, Handle<Image>>,
    done: HashSet<AssetId<StandardMaterial>>,
    pub enabled: bool,
}

impl Standins {
    pub fn load() -> Self {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/lmu/standins.json");
        let table = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Standins { table, enabled: true, ..default() }
    }
}

/// Strip glTF/Blender duplicate suffixes (".001").
fn base(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if name[i + 1..].chars().all(|c| c.is_ascii_digit()) => &name[..i],
        _ => name,
    }
}

pub fn apply_standins(
    mut st: ResMut<Standins>,
    q: Query<
        (&MeshMaterial3d<StandardMaterial>, Option<&GltfMaterialName>),
        Changed<MeshMaterial3d<StandardMaterial>>,
    >,
    mut mats: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
) {
    if !st.enabled || st.table.is_empty() {
        return;
    }
    let mut n = 0;
    for (h, name) in &q {
        let id = h.0.id();
        if st.done.contains(&id) {
            continue;
        }
        let Some(name) = name else { continue };
        let Some(s) = st.table.get(base(&name.0)).cloned() else {
            continue;
        };
        let Some(m) = mats.get_mut(&h.0) else { continue };
        st.done.insert(id);
        if m.base_color_texture.is_some() {
            continue; // the game's own albedo made it through after all
        }
        m.base_color = Color::linear_rgb(s.color[0], s.color[1], s.color[2]);
        m.perceptual_roughness = s.rough;
        m.metallic = s.metal;
        m.clearcoat = s.coat;
        m.clearcoat_perceptual_roughness = 0.05;
        if matches!(s.kind.as_str(), "carbon" | "fabric" | "leather") {
            let path = format!("lmu/standin/{}_alb.png", s.kind);
            let tex = st
                .textures
                .entry(path.clone())
                .or_insert_with(|| {
                    assets.load_with_settings(path, |l: &mut ImageLoaderSettings| {
                        l.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                            address_mode_u: ImageAddressMode::Repeat,
                            address_mode_v: ImageAddressMode::Repeat,
                            ..ImageSamplerDescriptor::linear()
                        });
                    })
                })
                .clone();
            m.base_color_texture = Some(tex);
            m.uv_transform = Affine2::from_scale(Vec2::splat(s.tile));
            m.occlusion_texture = None;
        }
        n += 1;
    }
    if n > 0 {
        info!("standins: {n} materials");
    }
}
