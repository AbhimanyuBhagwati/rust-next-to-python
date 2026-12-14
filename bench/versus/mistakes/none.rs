use std::collections::HashMap;
#[derive(PartialEq)]
enum Rule { Open, Closed }
fn can_read(rules: &HashMap<&str, Rule>, doc: &str) -> bool {
    match rules.get(doc) {
        Some(Rule::Open) => true,
        Some(Rule::Closed) => false,
    }
}
fn main() {
    let rules = HashMap::from([("menu", Rule::Open), ("salaries", Rule::Closed)]);
    println!("{}", can_read(&rules, "lawsuit"));
}
