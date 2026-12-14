fn main() {
    let a = vec![100i8; 384];
    let s: i8 = a.iter().zip(&a).map(|(x, y)| x * y).fold(0, |s, x| s + x);
    println!("{s}");
}
