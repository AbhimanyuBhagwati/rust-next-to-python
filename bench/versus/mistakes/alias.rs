#[derive(Debug)]
struct Style { bold: bool }
fn main() {
    let mut style = Style { bold: false };
    let mut stack = vec![];
    stack.push(style);
    style.bold = true;
    println!("{:?} {:?}", style, stack.pop());
}
