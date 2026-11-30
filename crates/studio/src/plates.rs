//! Race numbers for player / custom liveries. LMU paints the entry's number
//! onto the number-plate parts at run time; the extracted plate texture only
//! has the placeholder "397". This draws the driver's own number in the same
//! blocky segment style (models/lmu/numbers/plate_<n>.png, 512x256: the
//! number twice, one per half, like the placeholder).

use std::path::PathBuf;

/// Asset path (relative to models/) of the plate texture for `number`.
pub fn plate_asset(number: &str) -> Option<String> {
    let n: String = number.chars().filter(|c| c.is_ascii_digit()).collect();
    if n.is_empty() || n.len() > 3 {
        return None;
    }
    let rel = format!("lmu/numbers/plate_{n}.png");
    let path = crate::models_dir().join(&rel);
    if !path.exists() {
        render(&n, &path)?;
    }
    Some(rel)
}

pub fn plate_file(number: &str) -> Option<PathBuf> {
    plate_asset(number).map(|r| crate::models_dir().join(r))
}

// segments: a top, b upper right, c lower right, d bottom, e lower left, f upper left, g middle
const SEGS: [[bool; 7]; 10] = [
    [true, true, true, true, true, true, false],
    [false, true, true, false, false, false, false],
    [true, true, false, true, true, false, true],
    [true, true, true, true, false, false, true],
    [false, true, true, false, false, true, true],
    [true, false, true, true, false, true, true],
    [true, false, true, true, true, true, true],
    [true, true, true, false, false, false, false],
    [true, true, true, true, true, true, true],
    [true, true, true, true, false, true, true],
];

fn render(n: &str, path: &std::path::Path) -> Option<()> {
    let (w, h) = (512u32, 256u32);
    let mut img = image::RgbaImage::new(w, h);
    let digits: Vec<usize> = n.chars().filter_map(|c| c.to_digit(10)).map(|d| d as usize).collect();
    // digit box like the placeholder: ~124 px tall, centred in each half
    let dh = 124i32;
    let dw = if digits.len() == 3 { 66 } else { 74 };
    let t = 22i32; // stroke
    let gap = 8i32;
    let total = digits.len() as i32 * dw + (digits.len() as i32 - 1) * gap;
    let top = (h as i32 - dh) / 2;
    let fill = image::Rgba([226u8, 226, 230, 255]);
    let edge = image::Rgba([150u8, 150, 158, 255]);
    let mut rect = |x0: i32, y0: i32, x1: i32, y1: i32| {
        for y in y0.max(0)..y1.min(h as i32) {
            for x in x0.max(0)..x1.min(w as i32) {
                let border = x - x0 < 2 || x1 - x < 3 || y - y0 < 2 || y1 - y < 3;
                img.put_pixel(x as u32, y as u32, if border { edge } else { fill });
            }
        }
    };
    for half in 0..2 {
        let left = half * 256 + (256 - total) / 2;
        for (i, d) in digits.iter().enumerate() {
            let x = left + i as i32 * (dw + gap);
            let s = SEGS[*d];
            let mid = top + dh / 2;
            if s[0] { rect(x, top, x + dw, top + t); }
            if s[1] { rect(x + dw - t, top, x + dw, mid + t / 2); }
            if s[2] { rect(x + dw - t, mid - t / 2, x + dw, top + dh); }
            if s[3] { rect(x, top + dh - t, x + dw, top + dh); }
            if s[4] { rect(x, mid - t / 2, x + t, top + dh); }
            if s[5] { rect(x, top, x + t, mid + t / 2); }
            if s[6] { rect(x, mid - t / 2, x + dw, mid + t / 2); }
        }
    }
    std::fs::create_dir_all(path.parent()?).ok()?;
    img.save(path).ok()
}
