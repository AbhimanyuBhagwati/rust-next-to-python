fn first_tag(html: &str) -> &str {
    &html[1..html.find('>').unwrap()]
}
fn main() {
    let name;
    {
        let html = String::from("<body><p>Hi</p>");
        name = first_tag(&html);
    }
    println!("{name}");
}
