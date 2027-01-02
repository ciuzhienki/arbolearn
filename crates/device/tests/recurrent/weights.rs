//! A chance prediction must be normalized before entering either tree precision.

use super::*;

struct Weights;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Weights {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        _parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        _value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        if parent[0] == 0.0 {
            child[0] = 1.0;
            priors[0] = parent[1] * parent[3];
            priors[2] = parent[2];
            (1usize, 1.0_f64)
        } else {
            reward[0] = if request.action == 2 { 1.0 } else { 0.0 };
            (0usize, 0.0_f64)
        }
    }
}

#[test]
fn masked_chance_weights_keep_their_ratio_and_reject_nonfinite_slots() {
    let tiny = f64::from_bits(1);
    let roots = [
        (1., 1., 1.),
        (f64::MAX, f64::MAX, 1.), // finite entries with an overflowing sum
        (tiny, tiny, 1.),
        (3., 1., 1.),
        (3. * tiny, tiny, 1.),
        (0., 0., 1.),
        (f64::MAX, 1., 2.), // overflow within an individual slot
        (1., -2., 1.),
    ]
    .map(|(x, y, factor)| Prediction {
        state: vec![0., x, y, factor],
        value: vec![0.],
        player: 0,
        chance: false,
        priors: vec![Some(1.), None, None],
    });
    let fresh = || {
        Recurrent::<Weights>::new(&roots, vec![])
            .unwrap()
            .with_chance()
    };
    let model = fresh();
    let cfg = Config {
        budget: 65,
        search_single_action: true,
        ..Default::default()
    };
    let good = [0, 1, 2, 3, 4].map(Root::new);
    let reference = model.search(&good, cfg).unwrap();
    assert_eq!(reference[0].qvalues, reference[1].qvalues);
    assert_eq!(reference[0].qvalues, reference[2].qvalues);
    assert_eq!(reference[3].qvalues, reference[4].qvalues);
    // The first expansion predicts zero. The next 64 visits split
    // between the two chance outcomes in the supplied proportions.
    for (row, payoffs) in reference.iter().zip([32., 32., 32., 16., 16.]) {
        assert_eq!(row.visits, [65, 0, 0]);
        assert!((row.qvalues[0][0] - payoffs / 65.).abs() < 1e-12, "{row:?}");
    }
    let compact = fresh().into_f32().unwrap();
    let check = |rows: &[arbolearn_device::Outcome]| {
        assert_eq!(rows.len(), reference.len());
        for (row, expected) in rows.iter().zip(&reference) {
            assert_eq!(row.visits, expected.visits);
            assert!((row.qvalues[0][0] - expected.qvalues[0][0]).abs() < 1e-6);
        }
    };
    check(&compact.search(&good, cfg).unwrap());
    #[cfg(feature = "cuda")]
    {
        check(&model.cuda(0).search(&good, cfg).unwrap());
        check(&compact.cuda(0).search(&good, cfg).unwrap());
    }
    for bad in [5, 6, 7] {
        let mixed = [0, bad, 3].map(Root::new);
        let failure = Err(Error::Transition { row: 1 });
        assert_eq!(model.search(&mixed, cfg), failure);
        assert_eq!(compact.search(&mixed, cfg), failure);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(model.cuda(0).search(&mixed, cfg), failure);
            assert_eq!(compact.cuda(0).search(&mixed, cfg), failure);
        }
    }
}
