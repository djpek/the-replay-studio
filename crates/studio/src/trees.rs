//! Scanned 3D trees in place of the track's flat billboard trees (viewport).
//!
//! `tools/tree_placements.py` writes models/pbr/trees/placements/<track>.json
//! (the same file the Blender render reads, so both show the same trees). Here
//! each tree gets two levels of detail with GPU distance culling
//! (`VisibilityRange`): the light LOD1 (~20k faces, 512 px textures) up close,
//! the baked cutout card (4 faces) further out, nothing past the far range.
//! The track's own tree materials are hidden. `LMU_TREES=0` turns it off.

use bevy::prelude::*;
use bevy::render::view::VisibilityRange;
use std::collections::{HashMap, HashSet};

use crate::models_dir;

/// Put on the native track root: the track's location name (e.g. "Spa_2023").
#[derive(Component)]
pub struct TrackLocation(pub String);

#[derive(Component)]
pub struct ScannedTree;

/// Materials of the current track whose billboard cards were replaced.
#[derive(Resource, Default)]
pub struct HiddenTreeMats(pub HashSet<String>);

/// Every material of the tree LODs, switched from blended to cutout once
/// loaded (cheaper, and no sorting flicker through a forest).
#[derive(Resource, Default)]
pub struct TreeMats(pub Vec<Handle<StandardMaterial>>, pub usize);

#[derive(serde::Deserialize)]
struct Placements {
    variants: Vec<String>,
    hide_materials: Vec<String>,
    trees: Vec<[f32; 6]>,
}

/// Mesh/material handles of each primitive in a LOD glb.
fn lod_parts(assets: &AssetServer, file: &str) -> Vec<(Handle<Mesh>, Handle<StandardMaterial>)> {
    let rel = crate::ready_made(&format!("pbr/trees/{file}"));
    let path = models_dir().join(&rel);
    let Ok(bytes) = std::fs::read(&path) else {
        return Vec::new();
    };
    if bytes.len() < 20 {
        return Vec::new();
    }
    let jl = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let Ok(g) = serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + jl]) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(meshes) = g["meshes"].as_array() {
        for (mi, m) in meshes.iter().enumerate() {
            for (pi, p) in m["primitives"].as_array().into_iter().flatten().enumerate() {
                let mesh = assets.load(GltfAssetLabel::Primitive { mesh: mi, primitive: pi }.from_asset(rel.clone()));
                let mat = match p["material"].as_u64() {
                    Some(i) => assets.load(
                        GltfAssetLabel::Material { index: i as usize, is_scale_inverted: false }.from_asset(rel.clone()),
                    ),
                    None => Handle::default(),
                };
                out.push((mesh, mat));
            }
        }
    }
    out
}

/// The in-between version of a tree (tools/fast_live.py makes it next to the quick near one), wearing the near one's materials.
fn mid_parts(assets: &AssetServer, variant: &str) -> Vec<(Handle<Mesh>, Handle<StandardMaterial>)> {
    let near = crate::ready_made(&format!("pbr/trees/{variant}_lod1.glb"));
    let rel = format!("pbr/trees/{variant}_mid.glb");
    let Ok(bytes) = std::fs::read(models_dir().join(&rel)) else { return Vec::new() };
    if !near.contains(".fast.") || bytes.len() < 20 {
        return Vec::new();
    }
    let jl = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let Ok(g) = serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + jl]) else { return Vec::new() };
    let mut out = Vec::new();
    for (mi, m) in g["meshes"].as_array().into_iter().flatten().enumerate() {
        for (pi, p) in m["primitives"].as_array().into_iter().flatten().enumerate() {
            let i = p["extras"]["mat"].as_u64().unwrap_or(0) as usize;
            out.push((
                assets.load(GltfAssetLabel::Primitive { mesh: mi, primitive: pi }.from_asset(rel.clone())),
                assets.load(GltfAssetLabel::Material { index: i, is_scale_inverted: false }.from_asset(near.clone())),
            ));
        }
    }
    out
}

fn env_f(name: &str, d: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Spawn the scanned trees when a native track appears.
pub fn spawn_trees(
    mut commands: Commands,
    tracks_new: Query<&TrackLocation, Added<TrackLocation>>,
    tracks_all: Query<&TrackLocation>,
    old: Query<Entity, With<ScannedTree>>,
    settings: Res<crate::settings::AppSettings>,
    mut last: Local<Option<(bool, u32, f32, f32)>>,
    assets: Res<AssetServer>,
    mut hidden: ResMut<HiddenTreeMats>,
    mut tmats: ResMut<TreeMats>,
    mut lib: Local<HashMap<String, [Vec<(Handle<Mesh>, Handle<StandardMaterial>)>; 3]>>,
) {
    // the viewport tree settings changed: rebuild the trees on the loaded track
    let cfg = (settings.trees_viewport, settings.tree_viewport_max, settings.tree_viewport_near_m, settings.tree_viewport_far_m);
    let changed = last.is_some_and(|l| l != cfg);
    *last = Some(cfg);
    let locs: Vec<String> = if changed {
        for e in &old {
            commands.entity(e).despawn();
        }
        tracks_all.iter().map(|l| l.0.clone()).collect()
    } else {
        tracks_new.iter().map(|l| l.0.clone()).collect()
    };
    for loc_name in &locs {
        let loc = TrackLocation(loc_name.clone());
        let loc = &loc;
        hidden.0.clear();
        if std::env::var("LMU_TREES").as_deref() == Ok("0") || !settings.trees_viewport {
            continue;
        }
        let f = models_dir().join("pbr/trees/placements").join(format!("{}.json", loc.0));
        let Some(pl) = std::fs::read(&f).ok().and_then(|b| serde_json::from_slice::<Placements>(&b).ok()) else {
            info!("no tree placements for {} (python3 tools/tree_placements.py {})", loc.0, loc.0);
            continue;
        };
        // LOD switch and far limit (metres), with a cross-fade band
        let near = env_f("LMU_TREE_NEAR_M", settings.tree_viewport_near_m);
        let far = env_f("LMU_TREE_FAR_M", settings.tree_viewport_far_m);
        let lod1 = |end: f32| VisibilityRange { start_margin: 0.0..0.0, end_margin: end..end + 20.0, use_aabb: false };
        // full trees (30000 triangles each) only where you can tell: thousands of them out to 400 m took most of a frame
        let full = env_f("LMU_TREE_FULL_M", 90.0).min(near);
        let mid = VisibilityRange { start_margin: full..full + 20.0, end_margin: near..near + 20.0, use_aabb: false };
        let card = VisibilityRange { start_margin: near..near + 20.0, end_margin: far..far + 200.0, use_aabb: false };
        let mut parts = Vec::new();
        for v in &pl.variants {
            let e = lib.entry(v.clone()).or_insert_with(|| {
                let p = [
                    lod_parts(&assets, &format!("{v}_lod1.glb")),
                    lod_parts(&assets, &format!("{v}_lod2.glb")),
                    if near > full + 25.0 { mid_parts(&assets, v) } else { Vec::new() },
                ];
                tmats.0.extend(p[0].iter().chain(p[1].iter()).map(|(_, m)| m.clone()));
                tmats.1 = 0;
                p
            });
            parts.push(e.clone());
        }
        // the viewport thins big forests (Barcelona has 100k trees); renders keep all
        let cap = env_f("LMU_TREE_MAX", settings.tree_viewport_max as f32).max(1.0) as usize;
        let step = pl.trees.len().div_ceil(cap).max(1);
        let mut n = 0;
        let mut batch = Vec::new();
        for t in pl.trees.iter().step_by(step) {
            let Some([l1, l2, l_mid]) = parts.get(t[3] as usize) else { continue };
            if l1.is_empty() && l2.is_empty() {
                continue;
            }
            let tf = Transform::from_xyz(t[0], t[1], t[2])
                .with_rotation(Quat::from_rotation_y(t[5]))
                .with_scale(Vec3::splat(t[4]));
            for (m, mat) in l1 {
                batch.push((Mesh3d(m.clone()), MeshMaterial3d(mat.clone()), tf, lod1(if l_mid.is_empty() { near } else { full }),
                    crate::SceneEntity, ScannedTree, bevy::pbr::NotShadowCaster));
            }
            for (m, mat) in l_mid {
                batch.push((Mesh3d(m.clone()), MeshMaterial3d(mat.clone()), tf, mid.clone(), crate::SceneEntity, ScannedTree,
                    bevy::pbr::NotShadowCaster));
            }
            for (m, mat) in l2 {
                batch.push((Mesh3d(m.clone()), MeshMaterial3d(mat.clone()), tf, card.clone(), crate::SceneEntity, ScannedTree,
                    bevy::pbr::NotShadowCaster));
            }
            n += 1;
        }
        commands.spawn_batch(batch);
        hidden.0 = pl.hide_materials.iter().cloned().collect();
        info!("scanned trees: {} of {} on {} (LOD1 to {near:.0} m, cards to {far:.0} m)", n, pl.trees.len(), loc.0);
    }
}

/// Marks a billboard-tree entity this module hid.
#[derive(Component)]
pub struct HiddenBillboard;

/// Hide the track's own billboard trees once their scene entities exist
/// (and bring them back if the scanned trees are turned off).
pub fn hide_billboard_trees(
    mut commands: Commands,
    hidden: Res<HiddenTreeMats>,
    mut q: Query<(Entity, Ref<bevy::gltf::GltfMaterialName>, &mut Visibility), (Without<ScannedTree>, Without<HiddenBillboard>)>,
    mut ours: Query<(Entity, &mut Visibility), With<HiddenBillboard>>,
    mut last: Local<usize>,
) {
    if hidden.0.is_empty() {
        if *last != 0 {
            for (e, mut v) in &mut ours {
                *v = Visibility::Inherited;
                commands.entity(e).remove::<HiddenBillboard>();
            }
        }
        *last = 0;
        return;
    }
    // the list can arrive after the track entities: sweep everything once then
    let sweep = *last != hidden.0.len();
    *last = hidden.0.len();
    for (e, n, mut v) in &mut q {
        if (sweep || n.is_added()) && hidden.0.contains(&n.0) {
            *v = Visibility::Hidden;
            commands.entity(e).insert(HiddenBillboard);
        }
    }
}

/// Leaf and card materials: cutout instead of blend.
pub fn tree_alpha(mut tm: ResMut<TreeMats>, mut mats: ResMut<Assets<StandardMaterial>>) {
    if tm.1 >= tm.0.len() {
        return;
    }
    let mut done = 0;
    for h in &tm.0 {
        let Some(m) = mats.get(h.id()) else { continue };
        done += 1;
        if matches!(m.alpha_mode, AlphaMode::Blend) {
            if let Some(m) = mats.get_mut(h.id()) {
                m.alpha_mode = AlphaMode::Mask(0.4);
            }
        }
    }
    tm.1 = done;
}
