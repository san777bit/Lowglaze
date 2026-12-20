//! Palette files: Lospec .hex and GIMP .gpl.

#[derive(Clone, Debug, PartialEq)]
pub struct Palette {
    pub name: String,
    pub colors: Vec<[u8; 3]>,
}

/// One RRGGBB per line, `#` is optional.
pub fn parse_hex(name: &str, text: &str) -> Result<Palette, String> {
    let mut colors = Vec::new();
    for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let digits = line.strip_prefix('#').unwrap_or(line);
        let valid = digits.len() == 6 && digits.bytes().all(|b| b.is_ascii_hexdigit());
        let value = u32::from_str_radix(digits, 16).ok().filter(|_| valid);
        let [_, r, g, b] = value.ok_or(format!("line {} is not a color", i + 1))?.to_be_bytes();
        colors.push([r, g, b]);
    }
    finish(name, colors)
}

pub fn parse_gpl(fallback_name: &str, text: &str) -> Result<Palette, String> {
    let mut lines = text.trim_start_matches('\u{feff}').lines().map(str::trim).enumerate();
    if lines.next().map(|l| l.1) != Some("GIMP Palette") {
        return Err("not a GIMP palette".into());
    }
    let mut name = fallback_name.to_owned();
    let mut colors = Vec::new();
    for (i, line) in lines {
        if line.is_empty() || line.starts_with('#') || line.starts_with("Columns:") {
            continue;
        }
        if let Some(n) = line.strip_prefix("Name:") {
            name = n.trim().to_owned();
            continue;
        }
        let parts: Vec<u8> = line.split_whitespace().take(3).map_while(|p| p.parse().ok()).collect();
        colors.push(parts.try_into().map_err(|_| format!("line {} is not a color", i + 1))?);
    }
    finish(&name, colors)
}

fn finish(name: &str, colors: Vec<[u8; 3]>) -> Result<Palette, String> {
    if colors.is_empty() {
        return Err("no colors".into());
    }
    Ok(Palette { name: name.into(), colors })
}

pub fn to_hex(p: &Palette) -> String {
    p.colors.iter().map(|[r, g, b]| format!("{r:02x}{g:02x}{b:02x}\n")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex() {
        let p = parse_hex("a", "\u{feff}#FF8000\r\n\r\n0a0b0c\n").unwrap();
        assert_eq!(p.colors, [[255, 128, 0], [10, 11, 12]]);
        assert_eq!(parse_hex("a", &to_hex(&p)).unwrap(), p);
        assert!(parse_hex("a", "ffffff\nцвет!!").unwrap_err().contains("line 2"));
        assert!(parse_hex("a", "+fffff").is_err());
        assert!(parse_hex("a", "\n").is_err());
    }

    #[test]
    fn gpl() {
        let p = parse_gpl("x", "GIMP Palette\nName: Sea\nColumns: 4\n# note\n 0 10 255\tDeep blue\n1 2 3\n").unwrap();
        assert_eq!(p, Palette { name: "Sea".into(), colors: vec![[0, 10, 255], [1, 2, 3]] });
        assert!(parse_gpl("x", "GIMP Palette\n1 2 256").unwrap_err().contains("line 2"));
        assert!(parse_gpl("x", "1 2 3").is_err());
    }
}
