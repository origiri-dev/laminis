//! `｜base《ruby》`, as Aozora Bunko writes it.

use std::ops::Range;

/// A line without its marks, and which parts of it have ruby.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Marked {
    pub text: String,
    pub ruby: Vec<(Range<usize>, String)>,
    /// Where each character is in the line with its marks; the last is its end.
    places: Vec<(usize, usize)>,
}

impl Marked {
    /// A line whose marks are shown as they are.
    pub fn plain(line: &str) -> Self {
        let places = line.char_indices().map(|(at, _)| (at, at));
        Self {
            text: line.into(),
            ruby: Vec::new(),
            places: places.chain([(line.len(), line.len())]).collect(),
        }
    }

    /// Where the character at a byte is in the line with its marks.
    pub fn place(&self, at: usize) -> usize {
        let n = self.places.partition_point(|(text, _)| *text < at);
        self.places.get(n).or(self.places.last()).map_or(0, |(_, place)| *place)
    }
}

fn is_kanji(c: char) -> bool {
    matches!(c,
        '々' | '〆' | '〇' | 'ヶ'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{3FFFF}')
}

pub(crate) fn parse(line: &str) -> Marked {
    let mut made = Marked::default();
    // Where a base marked with `｜` begins
    let mut marked = None;
    let mut rest = line;
    while let Some(c) = rest.chars().next() {
        let after = &rest[c.len_utf8()..];
        match c {
            '｜' if after.starts_with('《') => {
                made.places.push((made.text.len(), line.len() - rest.len()));
                made.text.push('《');
                rest = &after['《'.len_utf8()..];
                continue;
            }
            // Only where ruby follows it is a mark
            '｜' if after.find('《').is_some_and(|open| after[open..].contains('》')) => {
                marked = Some(made.text.len());
                rest = after;
                continue;
            }
            '《' => {
                // Not over the ruby before
                let from = made.ruby.last().map_or(0, |(range, _)| range.end);
                let kanji = made.text[from..].char_indices().rev();
                let kanji = kanji.take_while(|(_, c)| is_kanji(*c)).last();
                let base = marked.or(kanji.map(|(at, _)| from + at));
                if let (Some(base), Some(close)) = (base, after.find('》'))
                    && base < made.text.len()
                    && close > 0
                {
                    made.ruby.push((base..made.text.len(), after[..close].to_string()));
                    marked = None;
                    rest = &after[close + '》'.len_utf8()..];
                    continue;
                }
            }
            _ => {}
        }
        made.places.push((made.text.len(), line.len() - rest.len()));
        made.text.push(c);
        rest = after;
    }
    made.places.push((made.text.len(), line.len()));
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ruby(line: &str) -> (String, Vec<(String, String)>) {
        let made = parse(line);
        let of = |(range, ruby): &(Range<usize>, String)| (made.text[range.clone()].into(), ruby.clone());
        (made.text.clone(), made.ruby.iter().map(of).collect())
    }

    #[test]
    fn ruby_is_on_what_is_marked_or_on_the_kanji_before() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(ruby("この漢字《かんじ》を"), ("この漢字を".into(), vec![pair("漢字", "かんじ")]));
        assert_eq!(ruby("｜お茶《ちゃ》"), ("お茶".into(), vec![pair("お茶", "ちゃ")]));
        assert_eq!(ruby("東《ひがし》西《にし》"), ("東西".into(), vec![pair("東", "ひがし"), pair("西", "にし")]));
    }

    #[test]
    fn a_character_is_found_among_the_marks() {
        let line = "この漢字《かんじ》を";
        let made = parse(line);
        let of = |c: char| (made.text.find(c).unwrap(), line.find(c).unwrap());
        for c in ['こ', '漢', '字', 'を'] {
            let (at, place) = of(c);
            assert_eq!(made.place(at), place);
        }
        assert_eq!(made.place(made.text.len()), line.len());
        assert_eq!(Marked::plain(line).place(6), 6);
    }

    #[test]
    fn what_marks_nothing_is_text() {
        for line in ["かな《かな》", "漢字《かんじ", "a｜b", "漢《》"] {
            assert_eq!(ruby(line), (line.into(), vec![]));
        }
        assert_eq!(ruby("漢字｜《二重》"), ("漢字《二重》".into(), vec![]));
    }
}
