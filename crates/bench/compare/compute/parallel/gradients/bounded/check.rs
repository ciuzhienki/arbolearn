//! Stream exact plans and signed mover scores to the independent Rust implementation.
mod packet;
use packet::{Plan, Reply};
use std::io::{self, Read};

fn main() {
    let mut body = String::new();
    io::stdin().read_to_string(&mut body).unwrap();
    let mut tokens = body.split_whitespace();
    let mut word = || tokens.next().unwrap().parse::<u64>().unwrap();
    let count = word();
    for _ in 0..count {
        let (low, high, k) = (word(), word(), word() as usize);
        let p: Vec<_> = (0..word()).map(|_| word()).collect();
        let expected: Vec<Vec<usize>> = (0..k)
            .map(|_| (0..word()).map(|_| word() as usize).collect())
            .collect();
        let replies: Vec<_> = (0..word())
            .map(|_| Reply {
                action: word() as usize,
                multiplier: word(),
                score: (word() as i64 - 1_000_000_000) as f64 / 1e9,
            })
            .collect();
        let mut random = (0..word()).map(|_| word()).collect::<Vec<_>>().into_iter();
        let mut next = || random.next().unwrap();
        let plan = Plan::draw(&p, low, high, k, &mut next).unwrap();
        assert_eq!(plan.lists(), expected);
        assert!(
            plan.needs()
                .iter()
                .copied()
                .eq(replies.iter().map(|x| x.action))
        );
        let out = plan.finish(&replies, &mut next).unwrap();
        assert!(random.next().is_none());
        print!("{}", out.value);
        for reply in out.draws {
            assert!(replies.contains(&reply));
            print!(" {}", reply.action);
        }
        println!();
    }
    assert!(tokens.next().is_none());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_before_any_draw() {
        let fail = || -> u64 { panic!("unexpected draw") };
        for p in [&[][..], &[0], &[u64::MAX, 1]] {
            assert!(Plan::draw(p, 1, 2, 4, &mut { fail }).is_err());
        }
        assert!(Plan::draw(&[1], 0, 3, 4, &mut { fail }).is_err());
        assert!(Plan::draw(&[1], 1, 1, 4, &mut { fail }).is_err());
        assert!(Plan::draw(&[1], 1, 2, 1, &mut { fail }).is_err());
    }

    #[test]
    fn reject_reply_before_heights() {
        let plan = || Plan::draw(&[1], 1, 2, 2, &mut || 0).unwrap();
        let mut fail = || -> u64 { panic!("unexpected height") };
        assert!(plan().finish(&[], &mut fail).is_err());
        for (action, multiplier, score) in [(1, 1, 1.), (0, 3, 1.), (0, 1, 1.01), (0, 1, f64::NAN)]
        {
            assert!(
                plan()
                    .finish(
                        &[Reply {
                            action,
                            multiplier,
                            score
                        }],
                        &mut fail
                    )
                    .is_err()
            );
        }
    }

    #[test]
    fn reject_the_short_prefix() {
        let mut words = [0, 0, 0, 3, 0, 6].into_iter();
        let plan = Plan::draw(&[1], 1, 3, 2, &mut || words.next().unwrap()).unwrap();
        assert!(words.next().is_none());
        let reply = Reply {
            action: 0,
            multiplier: 1,
            score: -1.,
        };
        let out = plan.finish(&[reply], &mut || panic!()).unwrap();
        assert_eq!(out.value, -1.);
        assert_eq!(out.draws, [reply; 2]);
    }
}
