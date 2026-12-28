//! Lines set with whatever fonts the system has; skipped without one for Japanese.

use std::sync::LazyLock;

use glam::Vec2;
use laminis_color::{BlendSpace, PixelFormat, Precision};
use laminis_text::{Align, Direction, Layout, Place, Text, default_family, has_family};

/// A family whose full characters are as wide as the text's size.
static FAMILY: LazyLock<Option<String>> = LazyLock::new(|| {
    let known = ["Noto Sans CJK JP", "Noto Serif CJK JP", "Yu Gothic", "Hiragino Sans", "IPAGothic"];
    let mut families = known.into_iter().map(String::from).chain([default_family()]);
    families.find(|family| {
        let text = Text { content: "国国国国".into(), size: 100.0, family: family.clone(), ..Text::default() };
        let layout = Layout::new(&text);
        has_family(family) && !layout.is_empty() && (layout.size().x - 400.0).abs() <= 4.0
    })
});

fn text(content: &str) -> Text {
    let family = FAMILY.clone().unwrap_or_default();
    Text { content: content.into(), size: 20.0, family, ..Text::default() }
}

fn has_japanese() -> bool {
    if FAMILY.is_none() {
        eprintln!("no font: skipped");
    }
    FAMILY.is_some()
}

/// How many lines there are, by how far they reach.
fn lines(text: &Text) -> usize {
    let size = Layout::new(text).size();
    let far = match text.direction {
        Direction::Across => size.y,
        Direction::Down => size.x,
    };
    ((far - text.size) / (text.line_height * text.size)).round() as usize + 1
}

#[test]
fn lines_go_across_or_down_from_their_origin() {
    if !has_japanese() {
        return;
    }
    let across = Layout::new(&text("国国国国\n国国"));
    assert!((across.size() - Vec2::new(80.0, 50.0)).abs().max_element() <= 4.0, "{across:?}");
    assert!(across.min.abs().max_element() <= 2.0);
    let down = Layout::new(&Text { direction: Direction::Down, ..text("国国国国\n国国") });
    assert!((down.size() - Vec2::new(50.0, 80.0)).abs().max_element() <= 4.0);
    assert!(down.max.x.abs() <= 2.0 && down.min.y.abs() <= 2.0, "to the left of it");
    let end = Layout::new(&Text { align: Align::End, ..text("国国国国\n国国") });
    assert!(end.max.x.abs() <= 2.0);
}

#[test]
fn no_line_begins_with_what_closes_or_ends_with_what_opens() {
    if !has_japanese() {
        return;
    }
    for direction in [Direction::Across, Direction::Down] {
        let set = |content: &str, characters: f32| Text {
            line_length: Some(characters * 20.0),
            direction,
            ..text(content)
        };
        assert_eq!(lines(&set("国国国国国国", 3.0)), 2);
        // Three and one would fit three times, but then `。` would be first: two and two
        assert_eq!(lines(&set("国国国。国国国。国国国。", 3.0)), 5);
        let kept = Layout::new(&set("国", 3.0));
        let longest = if direction == Direction::Across { kept.size().x } else { kept.size().y };
        assert!((longest - 60.0).abs() <= 4.0, "as long as lines may be: {kept:?}");
        // Nothing may break here, but it has to
        assert_eq!(lines(&set("。。。。", 3.0)), 2);
    }
}

#[test]
fn ruby_wider_than_its_base_makes_room() {
    if !has_japanese() {
        return;
    }
    let wide = |content: &str| Layout::new(&text(content)).size().x;
    assert!((wide("志《こころざし》国") - wide("志国") - 30.0).abs() <= 3.0);
    assert!((wide("国国《こ》国") - wide("国国国")).abs() <= 2.0);
}

#[test]
fn it_is_drawn_in_its_color_as_dense_as_asked() {
    if !has_japanese() {
        return;
    }
    let format = PixelFormat::new(BlendSpace::Srgb, Precision::U8);
    let layout = Layout::new(&Text { color: [1.0, 0.0, 0.0, 1.0], ..text("■") });
    let drawn = layout.draw(2.0, 8192, format);
    assert_eq!(Vec2::from(drawn.size.map(|side| side as f32)), layout.size() * 2.0);
    let middle = (drawn.size[1] / 2 * drawn.size[0] + drawn.size[0] / 2) as usize * 4;
    assert_eq!(drawn.bytes[middle..][..4], [255, 0, 0, 255]);
    assert_eq!(drawn.bytes[..4], [0; 4]);
    assert!(layout.draw(1e6, 512, format).size.iter().all(|&side| side <= 512));
    assert!(Layout::new(&text("")).is_empty());
}

fn at(byte: usize) -> Place {
    Place { byte, is_line_end: false }
}

#[test]
fn a_caret_is_between_characters_and_found_again() {
    if !has_japanese() {
        return;
    }
    let content = "国国国\n国";
    for direction in [Direction::Across, Direction::Down] {
        let layout = Layout::new(&Text { direction, ..text(content) });
        for byte in [0, 3, 6, 9, 10, 13] {
            let [from, to] = layout.caret(at(byte));
            assert!((from.distance(to) - 20.0).abs() < 0.1);
            assert_eq!(layout.place_at((from + to) / 2.0), at(byte));
        }
        let [start, _] = layout.caret(at(3));
        let along = if direction == Direction::Across { start.x } else { start.y };
        assert!((along - 20.0).abs() < 0.5);
        // The second line is shorter: to its end, and back as far as that is
        assert_eq!(layout.line_on(at(6), 1), at(13));
        assert_eq!(layout.line_on(at(13), -1), at(3));
        assert_eq!(layout.line_on(at(3), -1), at(0));
        assert_eq!(layout.line_on(at(10), 1), at(13));
        assert_eq!((layout.line_start(at(6)), layout.line_end(at(3))), (at(0), at(9)));
        assert_eq!(layout.boxes(3..13).len(), 2);
    }
}

#[test]
fn a_broken_line_has_two_places_for_one_byte() {
    if !has_japanese() {
        return;
    }
    let layout = Layout::new(&Text { line_length: Some(60.0), ..text("国国国国") });
    let end = layout.line_end(at(0));
    assert_eq!(end, Place { byte: 9, is_line_end: true });
    let (first, second) = (layout.caret(end)[0], layout.caret(at(9))[0]);
    assert!((first.x - 60.0).abs() < 0.5 && second.x.abs() < 0.5 && second.y > first.y);
    assert_eq!(layout.place_at(first + Vec2::new(1.0, 5.0)), end);
}

#[test]
fn marks_are_shown_where_they_are_changed() {
    if !has_japanese() {
        return;
    }
    let text = text("漢字《じ》国\n国《こ》国");
    let base = "漢字".len();
    let (set, marked) = (Layout::new(&text), Layout::with_marks(&text, Some(0)));
    // Behind the ruby is behind its marks
    let after = "漢字《じ》".len();
    assert!((set.caret(at(after))[0].x - 40.0).abs() < 0.5);
    assert!((marked.caret(at(after))[0].x - marked.caret(at(base))[0].x - 60.0).abs() < 0.5);
    let second = text.content.find('\n').unwrap() + 1;
    assert_eq!(set.line_end(at(second)), marked.line_end(at(second)));
    assert_eq!(set.boxes(second..text.content.len()), marked.boxes(second..text.content.len()));
}
