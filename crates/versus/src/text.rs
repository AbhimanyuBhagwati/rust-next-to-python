//! Visible text of a web page: skip tags, follow nested styles, drop hidden parts, join white space.
use memchr::{memchr, memmem};

const BLOCK: [&str; 8] = ["p", "div", "li", "tr", "table", "h1", "h2", "h3"];
const VOID: [&str; 7] = ["br", "hr", "img", "meta", "link", "input", "col"];

#[derive(Clone, Copy, Default)]
struct Style {
    bold: bool,
    hide: bool,
}
#[derive(Debug, Default, PartialEq)]
pub struct Page {
    pub text: String,
    /// visible characters, not counting spaces
    pub chars: usize,
    pub bold: usize,
    pub tags: usize,
}
impl Page {
    fn push(&mut self, t: &str, s: Style) {
        for c in t.chars() {
            if c.is_whitespace() || c == '\u{200b}' {
                if !self.text.is_empty() && !self.text.ends_with([' ', '\n']) {
                    self.text.push(' ');
                }
            } else {
                self.text.push(c);
                self.chars += 1;
                self.bold += s.bold as usize;
            }
        }
    }
    fn line(&mut self) {
        if !self.text.is_empty() && !self.text.ends_with('\n') {
            self.text.push('\n');
        }
    }
}
fn style(tag: &str, mut s: Style) -> Style {
    if let Some(i) = tag.find("font-weight:") {
        let v = tag[i + 12..].trim_start();
        s.bold = v.starts_with("bold") || v.starts_with(['6', '7', '8', '9']);
    }
    s.hide |= tag.contains("display:none");
    s
}
fn entity(n: &str) -> Option<char> {
    if let Some(d) = n.strip_prefix('#') {
        return char::from_u32(d.parse().ok()?);
    }
    Some(match n {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "nbsp" => ' ',
        _ => return None,
    })
}
fn unescape(t: &str) -> std::borrow::Cow<'_, str> {
    if memchr(b'&', t.as_bytes()).is_none() {
        return t.into(); // nothing to change: hand back the same bytes
    }
    let (mut o, mut r) = (String::with_capacity(t.len()), t);
    while let Some(i) = r.find('&') {
        o.push_str(&r[..i]);
        r = &r[i..];
        match r.find(';').and_then(|e| Some((e, entity(&r[1..e])?))) {
            Some((e, c)) => {
                o.push(c);
                r = &r[e + 1..];
            }
            None => {
                o.push('&');
                r = &r[1..];
            }
        }
    }
    o.push_str(r);
    o.into()
}

/// Every name, tag and text is a borrowed piece of `html`.
pub fn visible(html: &str) -> Page {
    let b = html.as_bytes();
    let mut p = Page::default();
    let mut stack: Vec<(&str, Style)> = Vec::with_capacity(64);
    let mut cur = Style::default();
    let mut pos = memmem::find(b, b"<body").unwrap_or(0);
    while pos < b.len() {
        let lt = memchr(b'<', &b[pos..]).map_or(b.len(), |i| pos + i);
        if lt > pos && !cur.hide {
            p.push(&unescape(&html[pos..lt]), cur);
        }
        if lt == b.len() {
            break;
        }
        let gt = memchr(b'>', &b[lt..]).map_or(b.len() - 1, |i| lt + i);
        let tag = &html[lt + 1..gt];
        pos = gt + 1;
        p.tags += 1;
        let close = tag.starts_with('/');
        let body = if close { &tag[1..] } else { tag };
        let name = &body[..body.find([' ', '\n', '/']).unwrap_or(body.len())];
        if !tag.ends_with('/') && !VOID.contains(&name) {
            if !close {
                stack.push((name, cur));
                cur = style(tag, cur);
            } else if let Some(i) = stack.iter().rposition(|x| x.0 == name) {
                cur = stack[i].1;
                stack.truncate(i);
            }
        }
        if !cur.hide && BLOCK.contains(&name) {
            p.line();
        }
    }
    p
}

/// The same steps, but written the way a newcomer often does: every piece becomes its own String.
#[allow(clippy::all)]
pub fn visible_copying(html: &str) -> Page {
    let mut p = Page::default();
    let mut stack: Vec<(String, Style)> = vec![];
    let mut cur = Style::default();
    let mut pos = html.find("<body").unwrap_or(0);
    while pos < html.len() {
        let lt = html[pos..].find('<').map_or(html.len(), |i| pos + i);
        if lt > pos && !cur.hide {
            let t: String = html[pos..lt].to_string();
            let t: String = unescape(&t).to_string();
            p.push(&t, cur);
        }
        if lt == html.len() {
            break;
        }
        let gt = html[lt..].find('>').map_or(html.len() - 1, |i| lt + i);
        let tag: String = html[lt + 1..gt].to_string();
        pos = gt + 1;
        p.tags += 1;
        let close = tag.starts_with('/');
        let body: String = tag.trim_start_matches('/').to_string();
        let name: String = body.split([' ', '\n', '/']).next().unwrap_or("").to_string();
        if !tag.ends_with('/') && !VOID.contains(&name.as_str()) {
            if !close {
                stack.push((name.clone(), cur));
                cur = style(&tag, cur);
            } else if let Some(i) = stack.iter().rposition(|x| x.0 == name) {
                cur = stack[i].1;
                stack.truncate(i);
            }
        }
        if !cur.hide && BLOCK.contains(&name.as_str()) {
            p.line();
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_ways_agree() {
        let h = "<body><p style=\"font-weight:700\">A &amp; B</p><div style=\"display:none\">x<b>y</b></div>z<br/> w &foo; <span>&#8217;</span>";
        let p = visible(h);
        assert_eq!(p.text, "A & B\nz w &foo; ’");
        assert_eq!((p.chars, p.bold), (11, 3));
        assert_eq!(p, visible_copying(h));
    }
}
