//! Runtime Unicode bitmap text rasterizer and HUD RGBA8 overlay pass.
//!
//! Supports all printable ASCII (`0x20..=0x7E`) plus Unicode punctuation used by
//! game HUDs and captions (`—`, `–`, `·`, `•`, `‘`, `’`, `“`, `”`, `…`, `°`, `±`,
//! `×`, `→`, `←`, `↑`, `↓`, `✓`). [`HudCanvas`] reuses its RGBA8 backing buffer
//! so per-frame HUD updates perform zero heap allocations once sized.

/// Native glyph cell width in pixels (at `scale = 1`).
pub const GLYPH_WIDTH: u32 = 8;
/// Native glyph cell height in pixels (at `scale = 1`).
pub const GLYPH_HEIGHT: u32 = 8;

/// Returns `true` if `ch` has a dedicated bitmap glyph in the runtime font table.
pub fn has_glyph(ch: char) -> bool {
    matches!(
        ch,
        ' '..='~'
            | '\u{2014}' // em dash —
            | '\u{2013}' // en dash –
            | '\u{00B7}' // middle dot ·
            | '\u{2022}' // bullet •
            | '\u{2018}' // left single quote ‘
            | '\u{2019}' // right single quote ’
            | '\u{201C}' // left double quote “
            | '\u{201D}' // right double quote ”
            | '\u{2026}' // ellipsis …
            | '\u{00B0}' // degree °
            | '\u{00B1}' // plus-minus ±
            | '\u{00D7}' // multiply ×
            | '\u{2192}' // right arrow →
            | '\u{2190}' // left arrow ←
            | '\u{2191}' // up arrow ↑
            | '\u{2193}' // down arrow ↓
            | '\u{2713}' // check ✓
    )
}

/// Look up the 8×8 monochrome bitmap (MSB = leftmost pixel, 8 rows top-to-bottom)
/// for `ch`. Unknown codepoints return a visible fallback box.
pub fn glyph_bitmap(ch: char) -> [u8; 8] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
        '"' => [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00],
        '$' => [0x18, 0x3E, 0x58, 0x3C, 0x1A, 0x7C, 0x18, 0x00],
        '%' => [0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00],
        '&' => [0x38, 0x44, 0x38, 0x4A, 0x44, 0x3A, 0x00, 0x00],
        '\'' => [0x18, 0x18, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
        ')' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
        '*' => [0x00, 0x24, 0x18, 0x7E, 0x18, 0x24, 0x00, 0x00],
        '+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        '-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        '/' => [0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x00, 0x00],
        '0' => [0x3C, 0x46, 0x4A, 0x52, 0x62, 0x42, 0x3C, 0x00],
        '1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        '2' => [0x3C, 0x42, 0x04, 0x18, 0x20, 0x40, 0x7E, 0x00],
        '3' => [0x3C, 0x42, 0x02, 0x1C, 0x02, 0x42, 0x3C, 0x00],
        '4' => [0x08, 0x18, 0x28, 0x48, 0x7E, 0x08, 0x08, 0x00],
        '5' => [0x7E, 0x40, 0x7C, 0x02, 0x02, 0x42, 0x3C, 0x00],
        '6' => [0x3C, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x3C, 0x00],
        '7' => [0x7E, 0x02, 0x04, 0x08, 0x10, 0x10, 0x10, 0x00],
        '8' => [0x3C, 0x42, 0x42, 0x3C, 0x42, 0x42, 0x3C, 0x00],
        '9' => [0x3C, 0x42, 0x42, 0x3E, 0x02, 0x04, 0x38, 0x00],
        ':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        ';' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00],
        '<' => [0x06, 0x18, 0x60, 0x60, 0x18, 0x06, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
        '>' => [0x60, 0x18, 0x06, 0x06, 0x18, 0x60, 0x00, 0x00],
        '?' => [0x3C, 0x42, 0x04, 0x18, 0x18, 0x00, 0x18, 0x00],
        '@' => [0x3C, 0x42, 0x5E, 0x56, 0x5E, 0x40, 0x3C, 0x00],
        'A' => [0x18, 0x24, 0x42, 0x7E, 0x42, 0x42, 0x42, 0x00],
        'B' => [0x7C, 0x42, 0x42, 0x7C, 0x42, 0x42, 0x7C, 0x00],
        'C' => [0x3C, 0x42, 0x40, 0x40, 0x40, 0x42, 0x3C, 0x00],
        'D' => [0x78, 0x44, 0x42, 0x42, 0x42, 0x44, 0x78, 0x00],
        'E' => [0x7E, 0x40, 0x40, 0x7C, 0x40, 0x40, 0x7E, 0x00],
        'F' => [0x7E, 0x40, 0x40, 0x7C, 0x40, 0x40, 0x40, 0x00],
        'G' => [0x3C, 0x42, 0x40, 0x4E, 0x42, 0x42, 0x3E, 0x00],
        'H' => [0x42, 0x42, 0x42, 0x7E, 0x42, 0x42, 0x42, 0x00],
        'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'J' => [0x1E, 0x08, 0x08, 0x08, 0x48, 0x48, 0x30, 0x00],
        'K' => [0x42, 0x44, 0x48, 0x70, 0x48, 0x44, 0x42, 0x00],
        'L' => [0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x7E, 0x00],
        'M' => [0x42, 0x66, 0x5A, 0x42, 0x42, 0x42, 0x42, 0x00],
        'N' => [0x42, 0x62, 0x52, 0x4A, 0x46, 0x42, 0x42, 0x00],
        'O' => [0x3C, 0x42, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00],
        'P' => [0x7C, 0x42, 0x42, 0x7C, 0x40, 0x40, 0x40, 0x00],
        'Q' => [0x3C, 0x42, 0x42, 0x42, 0x4A, 0x44, 0x3A, 0x00],
        'R' => [0x7C, 0x42, 0x42, 0x7C, 0x48, 0x44, 0x42, 0x00],
        'S' => [0x3C, 0x42, 0x40, 0x3C, 0x02, 0x42, 0x3C, 0x00],
        'T' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        'U' => [0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00],
        'V' => [0x42, 0x42, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00],
        'W' => [0x42, 0x42, 0x42, 0x42, 0x5A, 0x66, 0x42, 0x00],
        'X' => [0x42, 0x24, 0x18, 0x18, 0x24, 0x42, 0x42, 0x00],
        'Y' => [0x42, 0x24, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        'Z' => [0x7E, 0x04, 0x08, 0x10, 0x20, 0x40, 0x7E, 0x00],
        '[' => [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
        '\\' => [0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00],
        ']' => [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
        '^' => [0x18, 0x24, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00],
        '`' => [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x3C, 0x02, 0x3E, 0x42, 0x3E, 0x00],
        'b' => [0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x7C, 0x00],
        'c' => [0x00, 0x00, 0x3C, 0x42, 0x40, 0x42, 0x3C, 0x00],
        'd' => [0x02, 0x02, 0x3E, 0x42, 0x42, 0x42, 0x3E, 0x00],
        'e' => [0x00, 0x00, 0x3C, 0x42, 0x7E, 0x40, 0x3C, 0x00],
        'f' => [0x0E, 0x10, 0x3C, 0x10, 0x10, 0x10, 0x10, 0x00],
        'g' => [0x00, 0x00, 0x3E, 0x42, 0x3E, 0x02, 0x3C, 0x00],
        'h' => [0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00],
        'i' => [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'j' => [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x4C, 0x38, 0x00],
        'k' => [0x40, 0x40, 0x44, 0x48, 0x70, 0x48, 0x44, 0x00],
        'l' => [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        'm' => [0x00, 0x00, 0x6C, 0x52, 0x52, 0x42, 0x42, 0x00],
        'n' => [0x00, 0x00, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00],
        'o' => [0x00, 0x00, 0x3C, 0x42, 0x42, 0x42, 0x3C, 0x00],
        'p' => [0x00, 0x00, 0x7C, 0x42, 0x7C, 0x40, 0x40, 0x00],
        'q' => [0x00, 0x00, 0x3E, 0x42, 0x3E, 0x02, 0x02, 0x00],
        'r' => [0x00, 0x00, 0x5C, 0x62, 0x40, 0x40, 0x40, 0x00],
        's' => [0x00, 0x00, 0x3E, 0x40, 0x3C, 0x02, 0x7C, 0x00],
        't' => [0x10, 0x10, 0x7C, 0x10, 0x10, 0x12, 0x0C, 0x00],
        'u' => [0x00, 0x00, 0x42, 0x42, 0x42, 0x46, 0x3A, 0x00],
        'v' => [0x00, 0x00, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00],
        'w' => [0x00, 0x00, 0x42, 0x42, 0x5A, 0x5A, 0x24, 0x00],
        'x' => [0x00, 0x00, 0x42, 0x24, 0x18, 0x24, 0x42, 0x00],
        'y' => [0x00, 0x00, 0x42, 0x42, 0x3E, 0x02, 0x3C, 0x00],
        'z' => [0x00, 0x00, 0x7E, 0x08, 0x10, 0x20, 0x7E, 0x00],
        '{' => [0x0E, 0x18, 0x18, 0x30, 0x18, 0x18, 0x0E, 0x00],
        '|' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        '}' => [0x70, 0x18, 0x18, 0x0C, 0x18, 0x18, 0x70, 0x00],
        '~' => [0x00, 0x32, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00],
        // Extended Unicode glyphs (Astria canon & HUD punctuation).
        '\u{2014}' => [0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00], // em dash —
        '\u{2013}' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00], // en dash –
        '\u{00B7}' => [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00], // middle dot ·
        '\u{2022}' => [0x00, 0x00, 0x3C, 0x3C, 0x3C, 0x3C, 0x00, 0x00], // bullet •
        '\u{2018}' => [0x0C, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00], // ‘
        '\u{2019}' => [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00], // ’
        '\u{201C}' => [0x24, 0x48, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00], // “
        '\u{201D}' => [0x48, 0x48, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00], // ”
        '\u{2026}' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x54, 0x54, 0x00], // …
        '\u{00B0}' => [0x38, 0x44, 0x44, 0x38, 0x00, 0x00, 0x00, 0x00], // °
        '\u{00B1}' => [0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x7E, 0x00], // ±
        '\u{00D7}' => [0x00, 0x42, 0x24, 0x18, 0x24, 0x42, 0x00, 0x00], // ×
        '\u{2192}' => [0x00, 0x08, 0x04, 0xFE, 0x04, 0x08, 0x00, 0x00], // →
        '\u{2190}' => [0x00, 0x10, 0x20, 0x7F, 0x20, 0x10, 0x00, 0x00], // ←
        '\u{2191}' => [0x18, 0x3C, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x00], // ↑
        '\u{2193}' => [0x18, 0x18, 0x18, 0x18, 0x5A, 0x3C, 0x18, 0x00], // ↓
        '\u{2713}' => [0x00, 0x02, 0x04, 0x08, 0x50, 0x20, 0x00, 0x00], // ✓
        _ => [0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00],          // fallback box
    }
}

/// Reusable RGBA8 HUD overlay surface. Once sized, [`HudCanvas::clear`],
/// [`HudCanvas::fill_rect`], and [`HudCanvas::draw_text`] allocate zero bytes.
#[derive(Clone, Debug)]
pub struct HudCanvas {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl HudCanvas {
    /// Allocate a transparent HUD canvas of `width × height` pixels.
    pub fn new(width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        Self {
            width,
            height,
            rgba: vec![0u8; (width as usize) * (height as usize) * 4],
        }
    }

    /// Resize the canvas only if the dimensions changed.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width && height == self.height {
            return;
        }
        self.width = width;
        self.height = height;
        self.rgba.resize((width as usize) * (height as usize) * 4, 0);
        self.rgba.fill(0);
    }

    /// Clear all pixels to fully transparent `[0, 0, 0, 0]`.
    pub fn clear(&mut self) {
        self.rgba.fill(0);
    }

    /// Canvas width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Canvas height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Packed RGBA8 pixel slice (`width * height * 4` bytes).
    pub fn as_rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Measure single-line text width in pixels at `scale`.
    pub fn measure_text(text: &str, scale: u32) -> u32 {
        let s = scale.max(1);
        (text.chars().count() as u32) * GLYPH_WIDTH * s
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, rgba: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = rgba[3] as u32;
        if a == 0 {
            return;
        }
        let idx = ((y as u32 * self.width + x as u32) as usize) * 4;
        if a == 255 {
            self.rgba[idx..idx + 4].copy_from_slice(&rgba);
            return;
        }
        let inv = 255 - a;
        let dr = self.rgba[idx] as u32;
        let dg = self.rgba[idx + 1] as u32;
        let db = self.rgba[idx + 2] as u32;
        let da = self.rgba[idx + 3] as u32;
        self.rgba[idx] = ((rgba[0] as u32 * a + dr * inv) / 255) as u8;
        self.rgba[idx + 1] = ((rgba[1] as u32 * a + dg * inv) / 255) as u8;
        self.rgba[idx + 2] = ((rgba[2] as u32 * a + db * inv) / 255) as u8;
        self.rgba[idx + 3] = (a + (da * inv) / 255).min(255) as u8;
    }

    /// Draw an alpha-blended solid rectangle.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: u32, h: u32, rgba: [u8; 4]) {
        if w == 0 || h == 0 || rgba[3] == 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = x.saturating_add(w as i32).min(self.width as i32);
        let y1 = y.saturating_add(h as i32).min(self.height as i32);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_pixel(px, py, rgba);
            }
        }
    }

    /// Draw a 1-pixel alpha-blended rectangle outline.
    pub fn stroke_rect(&mut self, x: i32, y: i32, w: u32, h: u32, rgba: [u8; 4]) {
        if w == 0 || h == 0 {
            return;
        }
        self.fill_rect(x, y, w, 1, rgba);
        if h > 1 {
            self.fill_rect(x, y.saturating_add(h as i32 - 1), w, 1, rgba);
        }
        if h > 2 {
            self.fill_rect(x, y.saturating_add(1), 1, h - 2, rgba);
            if w > 1 {
                self.fill_rect(
                    x.saturating_add(w as i32 - 1),
                    y.saturating_add(1),
                    1,
                    h - 2,
                    rgba,
                );
            }
        }
    }

    /// Rasterize a single line of Unicode text at `(x, y)` with integer `scale >= 1`.
    /// Returns the horizontal advance in pixels.
    pub fn draw_text(&mut self, x: i32, y: i32, scale: u32, text: &str, rgba: [u8; 4]) -> u32 {
        let scale = scale.max(1);
        let step_x = (GLYPH_WIDTH * scale) as i32;
        let mut cx = x;
        for ch in text.chars() {
            let bits = glyph_bitmap(ch);
            for (row, &mask) in bits.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let base_y = y.saturating_add((row as u32 * scale) as i32);
                for col in 0..8u32 {
                    if (mask & (0x80 >> col)) != 0 {
                        let base_x = cx.saturating_add((col * scale) as i32);
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.blend_pixel(
                                    base_x.saturating_add(sx as i32),
                                    base_y.saturating_add(sy as i32),
                                    rgba,
                                );
                            }
                        }
                    }
                }
            }
            cx = cx.saturating_add(step_x);
        }
        (cx - x).max(0) as u32
    }

    /// Rasterize word-wrapped text constrained to `max_w` pixels. Returns the
    /// total height consumed in pixels.
    pub fn draw_text_wrapped(
        &mut self,
        x: i32,
        y: i32,
        max_w: u32,
        scale: u32,
        text: &str,
        rgba: [u8; 4],
    ) -> u32 {
        let scale = scale.max(1);
        let char_w = GLYPH_WIDTH * scale;
        let line_h = (GLYPH_HEIGHT + 2) * scale;
        let max_cols = (max_w / char_w).max(1) as usize;
        let mut cy = y;

        for raw_line in text.split('\n') {
            let mut col = 0usize;
            let mut line_has_word = false;
            for word in raw_line.split_whitespace() {
                let wlen = word.chars().count();
                let need = if line_has_word { wlen + 1 } else { wlen };
                if line_has_word && col + need > max_cols {
                    cy = cy.saturating_add(line_h as i32);
                    col = 0;
                    line_has_word = false;
                }
                let draw_x = x.saturating_add(
                    ((if line_has_word { col + 1 } else { col }) as u32 * char_w) as i32,
                );
                self.draw_text(draw_x, cy, scale, word, rgba);
                col = if line_has_word { col + 1 + wlen } else { wlen };
                line_has_word = true;
            }
            cy = cy.saturating_add(line_h as i32);
        }
        (cy - y).max(0) as u32
    }
}

/// Alpha-composite an RGBA8 HUD buffer over a destination RGBA8 framebuffer
/// (used by [`crate::RenderBackend::Stub`]).
pub(crate) fn composite_rgba_over(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
) {
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return;
    }
    let expected_src = (src_w as usize).saturating_mul(src_h as usize).saturating_mul(4);
    let expected_dst = (dst_w as usize).saturating_mul(dst_h as usize).saturating_mul(4);
    if src.len() < expected_src || dst.len() < expected_dst {
        return;
    }
    let copy_w = dst_w.min(src_w) as usize;
    let copy_h = dst_h.min(src_h) as usize;
    for y in 0..copy_h {
        for x in 0..copy_w {
            let si = (y * src_w as usize + x) * 4;
            let sa = src[si + 3] as u32;
            if sa == 0 {
                continue;
            }
            let di = (y * dst_w as usize + x) * 4;
            if sa == 255 {
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            } else {
                let inv = 255 - sa;
                dst[di] = ((src[si] as u32 * sa + dst[di] as u32 * inv) / 255) as u8;
                dst[di + 1] = ((src[si + 1] as u32 * sa + dst[di + 1] as u32 * inv) / 255) as u8;
                dst[di + 2] = ((src[si + 2] as u32 * sa + dst[di + 2] as u32 * inv) / 255) as u8;
                dst[di + 3] = 255;
            }
        }
    }
}

const HUD_OVERLAY_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@group(0) @binding(0) var hud_tex: texture_2d<f32>;
@group(0) @binding(1) var hud_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(hud_tex, hud_sampler, in.uv);
}
"#;

pub(crate) struct HudOverlayGpu {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

impl HudOverlayGpu {
    pub fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aether-hud-overlay"),
            source: wgpu::ShaderSource::Wgsl(HUD_OVERLAY_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether-hud-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether-hud-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether-hud-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether-hud-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (texture, bind_group) = Self::create_target(device, &bgl, &sampler, 1, 1);
        Self {
            pipeline,
            bgl,
            sampler,
            texture,
            bind_group,
            width: 1,
            height: 1,
        }
    }

    fn create_target(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("aether-hud-tex"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether-hud-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (texture, bind_group)
    }

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32, rgba: &[u8]) {
        let w = width.max(1);
        let h = height.max(1);
        let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
        if rgba.len() < expected {
            return;
        }
        if w != self.width || h != self.height {
            let (texture, bind_group) = Self::create_target(device, &self.bgl, &self.sampler, w, h);
            self.texture = texture;
            self.bind_group = bind_group;
            self.width = w;
            self.height = h;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba[..expected],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, output_view: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("aether-hud-overlay-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_glyphs_rasterize_distinct_non_empty_bitmaps() {
        for ch in ['A', 'z', '0', '—', '–', '·', '°', '’', '→', '✓'] {
            assert!(has_glyph(ch), "expected dedicated glyph for {ch:?}");
            let bits = glyph_bitmap(ch);
            assert!(bits.iter().any(|&b| b != 0), "glyph {ch:?} must be non-empty");
        }
        assert_ne!(glyph_bitmap('—'), glyph_bitmap('·'));
        assert_ne!(glyph_bitmap('—'), glyph_bitmap('°'));
        assert_ne!(glyph_bitmap('’'), glyph_bitmap('—'));
    }

    #[test]
    fn hud_canvas_draws_unicode_and_clips_safely() {
        let mut canvas = HudCanvas::new(160, 48);
        canvas.fill_rect(0, 0, 160, 48, [10, 14, 20, 200]);
        let adv = canvas.draw_text(
            8,
            8,
            1,
            "Kiln — 65% · 410m · 12°",
            [255, 240, 200, 255],
        );
        assert!(adv > 0);
        // Out-of-bounds text should clip cleanly without panicking.
        canvas.draw_text(-16, 44, 2, "Clipped — text", [255, 255, 255, 255]);
        let lit_pixels = canvas
            .as_rgba()
            .chunks_exact(4)
            .filter(|px| px[0] > 200 && px[3] == 255)
            .count();
        assert!(lit_pixels > 50, "expected rasterized text pixels");
    }
}
