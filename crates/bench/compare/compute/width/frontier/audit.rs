//! Score each full path independently from its action bits, without the planner or the library.

use std::io::{self, BufRead, BufWriter, Write};

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn main() -> io::Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let queue = fields.next() == Some("queue");
        let cap = fields.next().unwrap().parse::<i32>().unwrap();
        let hidden = fields.next().unwrap().parse::<u64>().unwrap();
        let numbers = fields
            .map(|v| v.parse::<i32>().unwrap())
            .collect::<Vec<_>>();
        let delay = |key: u64| {
            let seed = hidden ^ key;
            let step = 0x9e3779b97f4a7c15u64;
            let first = mix(seed.wrapping_add(step));
            let fourth = mix(seed.wrapping_add(step.wrapping_mul(4)));
            first
                .wrapping_add(fourth)
                .rotate_left(23)
                .wrapping_add(first) as i32
                & (cap - 1)
        };
        for i in 0..128 {
            let root = 128 + i as u64;
            let price = if queue {
                (0..128)
                    .map(|path| {
                        let mut loads = [numbers[128 + i * 2], numbers[129 + i * 2]];
                        let mut id = root;
                        for j in 0..7 {
                            let a = (path >> j) & 1;
                            id = 2 * id + a as u64;
                            loads[a] += numbers[384 + j * 2 + a] + delay(id);
                        }
                        loads[0].max(loads[1])
                    })
                    .min()
                    .unwrap()
            } else {
                (0..256)
                    .map(|path| {
                        let mut id = root;
                        let mut costs = 0;
                        for j in 0..4 {
                            let a = (path >> (2 * j)) & 3;
                            id = 4 * id + a as u64;
                            costs += a * cap / 8 + delay(id);
                        }
                        costs
                    })
                    .min()
                    .unwrap()
            };
            write!(out, "{} ", numbers[i] - delay(root) - price)?;
        }
        writeln!(out)?;
    }
    out.flush()
}
