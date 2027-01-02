//! Color arguments for GTP commands. The rules library handles vertex syntax.

use super::Color;

/// Accept either a single letter or a full GTP color name.
pub fn parse_color(text: &str) -> Option<Color> {
    match text.to_ascii_lowercase().as_str() {
        "b" | "black" => Some(Color::Black),
        "w" | "white" => Some(Color::White),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_protocol_color_names_are_accepted() {
        for (text, expected) in [
            ("B", Some(Color::Black)),
            ("Black", Some(Color::Black)),
            ("w", Some(Color::White)),
            ("WHITE", Some(Color::White)),
            ("B1", None),
        ] {
            assert_eq!(parse_color(text), expected);
        }
    }
}
