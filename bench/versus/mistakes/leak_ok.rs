fn main() {
    let mut docs = vec!["plan", "salaries", "lawsuit", "menu"];
    let secret = ["salaries", "lawsuit"];
    docs.retain(|d| !secret.contains(d));
    println!("{docs:?}");
}
