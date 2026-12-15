//! Race numbers for player / custom liveries. LMU paints the entry's number
//! onto the number-plate parts at run time; the extracted plate texture only
//! has the placeholder "397". This renders the driver's number in Oxanium,
//! the studio's display font, into both halves of the plate texture.

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont, VariableFont};
use std::path::PathBuf;

static FONT_BYTES: &[u8] = include_bytes!("../fonts/Oxanium.ttf");

/// Asset path (relative to models/) of the plate texture for `number`.
pub fn plate_asset(number: &str) -> Option<String> {
    let n: String = number.chars().filter(|c| c.is_ascii_digit()).collect();
    if n.is_empty() || n.len() > 3 {
        return None;
    }
    let rel = format!("lmu/numbers/plate_{n}.png");
    let path = crate::models_dir().join(&rel);
    // These files are generated assets. Re-render so a font change also
    // refreshes textures left behind by an earlier version of the app.
    render(&n, &path)?;
    Some(rel)
}

pub fn plate_file(number: &str) -> Option<PathBuf> {
    plate_asset(number).map(|r| crate::models_dir().join(r))
}

fn blend(img: &mut image::RgbaImage, x: u32, y: u32, color: [u8; 3], coverage: f32) {
    let p = img.get_pixel_mut(x, y);
    let src_a = coverage.clamp(0.0, 1.0);
    let dst_a = p[3] as f32 / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a <= 0.0 {
        return;
    }
    for c in 0..3 {
        let dst = p[c] as f32 / 255.0;
        p[c] = (((color[c] as f32 / 255.0 * src_a + dst * dst_a * (1.0 - src_a))
            / out_a)
            * 255.0) as u8;
    }
    p[3] = (out_a * 255.0) as u8;
}

fn render(n: &str, path: &std::path::Path) -> Option<()> {
    let (w, h) = (512u32, 256u32);
    let mut img = image::RgbaImage::new(w, h);
    let mut font = FontRef::try_from_slice(FONT_BYTES).ok()?;
    font.set_variation(b"wght", 700.0);

    let probe_scale = PxScale::from(100.0);
    let probe = font.glyph_id('0').with_scale(probe_scale);
    let digit_height = font.outline_glyph(probe)?.px_bounds().height().max(1.0);
    let mut scale = PxScale::from(100.0 * 150.0 / digit_height);
    let mut scaled = font.as_scaled(scale);
    let mut width = 0.0;
    let mut prev = None;
    for ch in n.chars() {
        let id = scaled.glyph_id(ch);
        if let Some(p) = prev {
            width += scaled.kern(p, id);
        }
        width += scaled.h_advance(id);
        prev = Some(id);
    }
    if width > 232.0 {
        scale = PxScale::from(scale.x * (232.0 / width));
        scaled = font.as_scaled(scale);
    }

    // Measure the full string at baseline zero, then center its visible glyph
    // bounds vertically in each half of the texture.
    let mut width = 0.0;
    let mut prev = None;
    let mut glyphs = Vec::new();
    for ch in n.chars() {
        let id = scaled.glyph_id(ch);
        if let Some(p) = prev {
            width += scaled.kern(p, id);
        }
        glyphs.push((id, width));
        width += scaled.h_advance(id);
        prev = Some(id);
    }
    let x_start = (256.0 - width) / 2.0;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (id, advance) in &glyphs {
        if let Some(outline) = font.outline_glyph(id.with_scale_and_position(
            scale,
            point(x_start + *advance, 0.0),
        )) {
            let bounds = outline.px_bounds();
            min_y = min_y.min(bounds.min.y);
            max_y = max_y.max(bounds.max.y);
        }
    }
    let baseline = h as f32 / 2.0 - (min_y + max_y) / 2.0;
    let fill = [226u8, 226, 230];
    let edge = [150u8, 150, 158];

    for half in 0..2 {
        let offset_x = half as f32 * 256.0 + x_start;
        // A one-pixel outline keeps the digits legible against the plate while
        // preserving the font's own contours.
        for (id, advance) in &glyphs {
            let glyph = id.with_scale_and_position(scale, point(offset_x + *advance, baseline));
            let Some(outline) = font.outline_glyph(glyph) else { continue };
            let bounds = outline.px_bounds();
            outline.draw(|gx, gy, coverage| {
                let x = bounds.min.x as i32 + gx as i32;
                let y = bounds.min.y as i32 + gy as i32;
                if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                    return;
                }
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        if ox == 0 && oy == 0 { continue; }
                        let xx = x + ox;
                        let yy = y + oy;
                        if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 { continue; }
                        blend(&mut img, xx as u32, yy as u32, edge, coverage);
                    }
                }
                blend(&mut img, x as u32, y as u32, fill, coverage);
            });
        }
    }
    std::fs::create_dir_all(path.parent()?).ok()?;
    img.save(path).ok()
}
