//! Mipmaps for glTF textures. Bevy uploads glTF PNG/JPG textures without
//! mipmaps, so distant road, gravel and carbon textures shimmer and look like
//! noise. Build the mip chain on the CPU right after an image loads (before
//! it moves to the GPU) and turn on trilinear + anisotropic filtering.
//! Pictures from tools/fast_live.py bring theirs along and only get the filtering.

use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;

/// Every smaller size of an RGBA picture behind the picture itself, and how many sizes that makes.
fn chain(base: Vec<u8>, w0: usize, h0: usize) -> (Vec<u8>, u32) {
    let mut out = base;
    out.reserve(out.len() / 3 + 64);
    let (mut w, mut h, mut at, mut levels) = (w0, h0, 0, 1);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let start = out.len();
        out.resize(start + nw * nh * 4, 0);
        let (done, next) = out.split_at_mut(start);
        let prev = &done[at..];
        for (y, row) in next.chunks_exact_mut(nw * 4).enumerate() {
            let a = &prev[(y * 2).min(h - 1) * w * 4..][..w * 4];
            let b = &prev[(y * 2 + 1).min(h - 1) * w * 4..][..w * 4];
            if w > 1 {
                for ((o, a), b) in row.chunks_exact_mut(4).zip(a.chunks_exact(8)).zip(b.chunks_exact(8)) {
                    for c in 0..4 {
                        o[c] = ((a[c] as u16 + a[c + 4] as u16 + b[c] as u16 + b[c + 4] as u16) / 4) as u8;
                    }
                }
            } else {
                for c in 0..4 {
                    row[c] = ((a[c] as u16 + b[c] as u16) / 2) as u8;
                }
            }
        }
        at = start;
        w = nw;
        h = nh;
        levels += 1;
    }
    (out, levels)
}

pub fn generate_mips(mut events: EventReader<AssetEvent<Image>>, mut images: ResMut<Assets<Image>>) {
    if std::env::var("LMU_NO_MIPS").is_ok() {
        return;
    }
    let mut work = Vec::new();
    for e in events.read() {
        let AssetEvent::Added { id } = e else { continue };
        let Some(img) = images.get(*id) else { continue };
        let d = &img.texture_descriptor;
        if d.format.is_compressed() && d.mip_level_count > 1 && d.size.depth_or_array_layers == 1 {
            if let Some(img) = images.get_mut(*id) {
                filter(img);
            }
            continue;
        }
        if d.mip_level_count > 1
            || d.usage.contains(bevy::render::render_resource::TextureUsages::RENDER_ATTACHMENT)
            || d.size.depth_or_array_layers != 1
            || !matches!(d.format, TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm)
            || d.size.width < 64
            || d.size.height < 64
        {
            continue;
        }
        let (w, h) = (d.size.width as usize, d.size.height as usize);
        if img.data.as_ref().is_none_or(|b| b.len() != w * h * 4) {
            continue;
        }
        let Some(img) = images.get_mut(*id) else { continue };
        work.push((*id, std::sync::Mutex::new(img.data.take()), w, h));
    }
    if work.is_empty() {
        return;
    }
    let made = crate::track::each(&work, |(_, data, w, h)| chain(data.lock().unwrap().take().unwrap_or_default(), *w, *h));
    for ((id, ..), (data, levels)) in work.iter().zip(made) {
        let Some(img) = images.get_mut(*id) else { continue };
        img.data = Some(data);
        img.texture_descriptor.mip_level_count = levels;
        filter(img);
    }
}

/// Smooth between sizes and sharp at a slant; the picture's own repeat / clamp stays.
fn filter(img: &mut Image) {
    let mut desc = match &img.sampler {
        ImageSampler::Descriptor(s) => s.clone(),
        ImageSampler::Default => ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            ..default()
        },
    };
    desc.mag_filter = ImageFilterMode::Linear;
    desc.min_filter = ImageFilterMode::Linear;
    desc.mipmap_filter = ImageFilterMode::Linear;
    desc.anisotropy_clamp = 8;
    img.sampler = ImageSampler::Descriptor(desc);
}
