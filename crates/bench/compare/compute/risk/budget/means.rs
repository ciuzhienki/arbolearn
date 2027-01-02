// Append to the registered rejection sampler. Each line contains one paired pool contrast.
fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    for line in text.lines() {
        let d: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert!(d.len() >= 4 && d.len().is_multiple_of(2));
        let half = d.len() / 2;
        let mut stream = Stream(0x2af3_cc7d);
        let mut values = Vec::with_capacity(10000);
        for _ in 0..10000 {
            let mut total = 0.;
            for offset in [0, half] {
                for _ in 0..half {
                    total += d[offset + stream.index(half)];
                }
            }
            values.push(total / d.len() as f64);
        }
        values.sort_unstable_by(f64::total_cmp);
        println!("{}", values[250]);
    }
}
