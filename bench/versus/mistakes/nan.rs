fn main() {
    let s = [0.8f32, f32::NAN, 0.9];
    println!("{:?}", s.iter().position(|x| *x == f32::NAN));
    println!("{}", s.iter().fold(f32::MIN, |m, x| if x > &m { *x } else { m }));
}
