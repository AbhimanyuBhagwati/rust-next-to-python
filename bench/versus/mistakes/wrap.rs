fn main() {
    let a = [100i8; 384];
    let s: i32 = a.iter().zip(&a).map(|(x, y)| x * y).sum();
    println!("{s}");
}
