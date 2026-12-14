use std::thread;
fn main() {
    let mut count = 0;
    thread::scope(|s| {
        for _ in 0..14 {
            s.spawn(|| for _ in 0..100_000 { count += 1 });
        }
    });
    println!("{count}");
}
