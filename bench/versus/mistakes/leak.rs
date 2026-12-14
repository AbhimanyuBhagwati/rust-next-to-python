fn main() {
    let mut docs = vec!["plan", "salaries", "lawsuit", "menu"];
    let secret = ["salaries", "lawsuit"];
    for (i, d) in docs.iter().enumerate() {
        if secret.contains(d) {
            docs.remove(i);
        }
    }
    println!("{docs:?}");
}
