//! Mipmaps for glTF textures. Bevy uploads glTF PNG/JPG textures without
//! mipmaps, so distant road, gravel and carbon textures shimmer and look like
//! noise. Build the mip chain on the CPU right after an image loads (before
//! it moves to the GPU) and turn on trilinear + anisotropic filtering.

use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;

pub fn generate_mips(mut events: EventReader<AssetEvent<Image>>, mut images: ResMut<Assets<Image>>) {
    if std::env::var("LMU_NO_MIPS").is_ok() {
        return;
    }
    let ids: Vec<AssetId<Image>> = events
        .read()
        .filter_map(|e| match e {
            AssetEvent::Added { id } => Some(*id),
            _ => None,
        })
        .collect();
    for id in ids {
        let Some(img) = images.get_mut(id) else { continue };
        let d = img.texture_descriptor.clone();
        let fmt = d.format;
        if d.mip_level_count > 1
            || d.usage.contains(bevy::render::render_resource::TextureUsages::RENDER_ATTACHMENT)
            || d.size.depth_or_array_layers != 1
            || !matches!(fmt, TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm)
            || d.size.width < 64
            || d.size.height < 64
        {
            continue;
        }
        let (w0, h0) = (d.size.width as usize, d.size.height as usize);
        let Some(base) = img.data.as_ref() else { continue };
        if base.len() != w0 * h0 * 4 {
            continue;
        }
        // box-filter each level from the previous one
        let mut out = base.clone();
        let mut prev = base.clone();
        let (mut w, mut h) = (w0, h0);
        let mut levels = 1;
        while w > 1 || h > 1 {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let mut next = vec![0u8; nw * nh * 4];
            for y in 0..nh {
                for x in 0..nw {
                    for c in 0..4 {
                        let mut s = 0u32;
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let sx = (x * 2 + dx).min(w - 1);
                            let sy = (y * 2 + dy).min(h - 1);
                            s += prev[(sy * w + sx) * 4 + c] as u32;
                        }
                        next[(y * nw + x) * 4 + c] = (s / 4) as u8;
                    }
                }
            }
            out.extend_from_slice(&next);
            prev = next;
            w = nw;
            h = nh;
            levels += 1;
        }
        img.data = Some(out);
        img.texture_descriptor.mip_level_count = levels;
        // keep the texture's address mode (glTF repeat/clamp), add mip + aniso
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
}
