//! A batch of `arbolearn::utility::Backup` edges in the network's f32 precision.
//! A closed edge has a reward and no child. Its placeholder index must
//! neither change that reward nor propagate a failure from another edge.
use burn::tensor::{Int, Tensor};

#[derive(Clone, Copy)]
pub(crate) struct Edges<'a> {
    pub reward: &'a Tensor<2>,
    pub discount: &'a Tensor<2>,
    // Absent for dense live batches. Mixed batches index compact roots.
    pub restore: Option<&'a Tensor<2, Int>>,
}

impl Edges<'_> {
    /// The portable tensor expression. Target evaluation is detached.
    pub(crate) fn apply(self, children: Tensor<2>) -> Tensor<2> {
        // Fixed-size replay may already contain a placeholder for a
        // terminal row. A zero discount must ignore even a NaN placeholder.
        let values = match self.restore {
            Some(indices) => children.gather(0, indices.clone()),
            None => children,
        };
        let estimate = self.reward.clone() + self.discount.clone() * values;
        estimate.mask_where(self.discount.clone().equal_scalar(0.), self.reward.clone())
    }

    #[cfg(any(feature = "cpu-fast", feature = "cube-root"))]
    pub(crate) fn rows(self, roots: usize) -> Option<usize> {
        let [n, width] = self.reward.dims();
        let dense = self.restore.is_none();
        (n != 0
            && width == 1
            && self.discount.dims() == [n, 1]
            && (!dense || n == roots)
            && self.restore.is_none_or(|ids| ids.dims() == [n, 1]))
        .then_some(n)
    }

    /// Combine compact children before wrapping another tensor or launching
    /// a separate gather, mask and broadcast for these scalar columns.
    #[cfg(feature = "cpu-fast")]
    pub(crate) fn flex(self, children: Vec<f32>) -> Option<Vec<f32>> {
        use burn::backend::Flex;
        self.rows(children.len())?;
        let rewards = self.reward.clone().try_into_primitive::<Flex>().ok()?;
        let weights = self.discount.clone().try_into_primitive::<Flex>().ok()?;
        let rows = rewards
            .as_slice::<f32>()?
            .iter()
            .zip(weights.as_slice::<f32>()?);
        if let Some(ids) = self.restore {
            let ids = ids.clone().try_into_primitive::<Flex>().ok()?;
            let indices = ids.as_slice::<i32>()?;
            return Some(
                rows.zip(indices)
                    .map(|((&r, &d), &id)| {
                        if d == 0. {
                            return r;
                        }
                        // An invalid open link must fail the loss, never
                        // alias another child or trigger a generic gather.
                        let child = usize::try_from(id).ok().and_then(|i| children.get(i));
                        child.map_or(f32::NAN, |v| r + d * v)
                    })
                    .collect(),
            );
        }
        let mut out = children;
        for (value, (&r, &d)) in out.iter_mut().zip(rows) {
            *value = if d == 0. { r } else { r + d * *value };
        }
        Some(out)
    }
}

#[cfg(any(feature = "cpu", feature = "cuda"))]
#[test]
fn dense_terminal_rows_ignore_placeholder_values_even_without_a_gather() -> Result<(), crate::Error>
{
    let device = crate::default_device();
    let rewards = Tensor::<2>::from_data([[-0.], [3.], [5.], [1.]], &device);
    let discount = Tensor::<2>::from_data([[0.], [-0.], [0.5], [1.]], &device);
    let children = [f32::NAN, f32::INFINITY, 4., f32::NAN];
    let edges = Edges {
        reward: &rewards,
        discount: &discount,
        restore: None,
    };
    let check = |values: &[f32]| {
        let [signed, closed, live, bad] = values else {
            return Err(crate::Error::Output);
        };
        assert_eq!(signed.to_bits(), (-0f32).to_bits());
        assert_eq!((*closed, *live), (3., 7.));
        assert!(bad.is_nan());
        Ok(())
    };
    let input = Tensor::<2>::from_data(children.map(|x| [x]), &device);
    let data = edges.apply(input).into_data();
    check(data.as_slice().map_err(|_| crate::Error::Output)?)?;
    #[cfg(feature = "cpu-fast")]
    check(&edges.flex(children.to_vec()).ok_or(crate::Error::Output)?)?;
    Ok(())
}
