//! Syntax highlighting for the Code and Diff panels, via syntect.
//!
//! A whole file is highlighted once, when a program is selected, so that
//! multi-line constructs (block comments, docstrings) colour correctly. Each
//! line keeps its own byte-range spans for GPUI's `StyledText`.

use gpui::{FontStyle, FontWeight, HighlightStyle, Hsla, Rgba, SharedString};
use std::ops::Range;
use std::sync::OnceLock;
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle as SynFontStyle, Theme, ThemeSet};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;

#[derive(Clone, Default)]
pub struct Line {
    pub text: SharedString,
    pub spans: Vec<(Range<usize>, HighlightStyle)>,
}

impl Line {
    pub fn plain(text: impl Into<SharedString>) -> Self {
        Line {
            text: text.into(),
            spans: Vec::new(),
        }
    }
}

fn assets() -> &'static (SyntaxSet, Theme) {
    static ASSETS: OnceLock<(SyntaxSet, Theme)> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let syntaxes = SyntaxSet::load_defaults_newlines();
        let mut themes = ThemeSet::load_defaults();
        let theme = themes
            .themes
            .remove("base16-ocean.dark")
            .expect("bundled theme");
        (syntaxes, theme)
    })
}

/// Pick a grammar from the program's `language` field, falling back to the first line.
fn syntax_for<'a>(ss: &'a SyntaxSet, language: &str, code: &str) -> &'a SyntaxReference {
    let lang = language.trim().to_ascii_lowercase();
    let token = match lang.as_str() {
        "python3" | "py" => "python",
        "c++" | "cuda" => "cpp",
        "js" | "javascript" | "typescript" | "ts" => "js",
        "shell" | "bash" | "sh" => "sh",
        other => other,
    };
    ss.find_syntax_by_token(token)
        .or_else(|| ss.find_syntax_by_first_line(code.lines().next().unwrap_or("")))
        .unwrap_or_else(|| ss.find_syntax_plain_text())
}

/// Highlight `code` line by line. Tabs are expanded first, so the spans match the text shown.
pub fn highlight(code: &str, language: &str) -> Vec<Line> {
    let code = code.replace('\t', "    ");
    let (ss, theme) = assets();
    let syntax = syntax_for(ss, language, &code);
    let mut h = HighlightLines::new(syntax, theme);
    let mut out = Vec::new();
    for raw in LinesWithEndings::from(&code) {
        let text = raw.trim_end_matches(['\n', '\r']);
        let Ok(regions) = h.highlight_line(raw, ss) else {
            out.push(Line::plain(text.to_string()));
            continue;
        };
        let mut spans = Vec::new();
        let mut at = 0usize;
        for (style, piece) in regions {
            let start = at;
            at += piece.len();
            let end = at.min(text.len());
            if start >= end {
                continue;
            }
            let fg = style.foreground;
            let color: Hsla = Rgba {
                r: fg.r as f32 / 255.0,
                g: fg.g as f32 / 255.0,
                b: fg.b as f32 / 255.0,
                a: fg.a as f32 / 255.0,
            }
            .into();
            spans.push((
                start..end,
                HighlightStyle {
                    color: Some(color),
                    font_weight: style
                        .font_style
                        .contains(SynFontStyle::BOLD)
                        .then_some(FontWeight::BOLD),
                    font_style: style
                        .font_style
                        .contains(SynFontStyle::ITALIC)
                        .then_some(FontStyle::Italic),
                    ..Default::default()
                },
            ));
        }
        out.push(Line {
            text: text.to_string().into(),
            spans,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_and_python_get_coloured_spans() {
        for (lang, code) in [
            ("rust", "fn main() {\n    let x = 1; // hi\n}\n"),
            ("python", "def f(x):\n    return x  # hi\n"),
        ] {
            let lines = highlight(code, lang);
            assert_eq!(lines.len(), code.lines().count());
            let colours: std::collections::HashSet<_> = lines
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| format!("{:?}", s.1.color)))
                .collect();
            assert!(colours.len() > 2, "{lang}: only {} colours", colours.len());
            for l in &lines {
                for (r, _) in &l.spans {
                    assert!(r.end <= l.text.len());
                }
            }
        }
    }

    #[test]
    fn tabs_and_unknown_language_are_safe() {
        let lines = highlight("\tfoo\n", "brainfuck");
        assert_eq!(lines[0].text.as_ref(), "    foo");
    }
}
