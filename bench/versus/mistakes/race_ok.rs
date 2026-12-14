use std::{sync::atomic::{AtomicU64, Ordering::Relaxed}, thread};
fn main() {
    let count = AtomicU64::new(0);
    thread::scope(|s| {
        for _ in 0..14 {
            s.spawn(|| for _ in 0..100_000 { count.fetch_add(1, Relaxed); });
        }
    });
    println!("{}", count.into_inner());
}
