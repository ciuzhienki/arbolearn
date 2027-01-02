//! Read Adam and target tensors from the public checkpoint format.
//! Generated parameter IDs link moments to named weights only within a snapshot.

use super::Result;
use arbolearn_burn::{Checkpoint, Dqn, Mlp};
use burn_pack::{Bytes, DType, Reader, Scalar, Tensor};
use std::{collections::BTreeMap, fmt::Write};

#[derive(PartialEq, Eq)]
pub struct State([Vec<u8>; 4]);

fn tensors(data: Bytes) -> Result<(BTreeMap<String, Scalar>, BTreeMap<String, Tensor>)> {
    let reader = Reader::from_bytes(data)?;
    let settings = reader.scalars().clone();
    let mut values = BTreeMap::new();
    for t in reader.into_tensors()? {
        assert!(values.insert(t.name.clone(), t).is_none());
    }
    Ok((settings, values))
}

fn append(data: &mut Vec<u8>, value: &Tensor, shape: &[usize], second: bool) -> Result<()> {
    assert_eq!(value.dtype, DType::F32);
    assert_eq!(value.shape.to_vec(), shape);
    let bytes = value.to_bytes()?;
    assert_eq!(bytes.len(), shape.iter().product::<usize>() * 4);
    for &word in bytes.as_chunks::<4>().0 {
        let f = f32::from_le_bytes(word);
        assert!(f.is_finite() && (!second || f >= 0.));
    }
    data.extend_from_slice(&bytes);
    Ok(())
}

impl State {
    pub fn capture(agent: &Dqn<Mlp>) -> Result<(Self, Bytes)> {
        let data = agent.checkpoint()?.to_bytes()?;
        let snapshot = Reader::from_bytes(data.clone())?;
        let step = agent.updates();
        assert_eq!(snapshot.scalars()["updates"], Scalar::UInt(step));
        let mut sections = BTreeMap::new();
        for t in snapshot.into_tensors()? {
            let (name, _, _, _, bytes) = t.into_parts()?;
            assert!(sections.insert(name, bytes).is_none());
        }
        let (mut clocks, mut adam) = tensors(sections.remove("adam").unwrap())?;
        let (_, weights) = tensors(sections.remove("weights").unwrap())?;
        let (_, target) = tensors(sections.remove("target").unwrap())?;
        assert!(sections.is_empty());
        assert_eq!(weights.len(), 4);
        assert_eq!(target.len(), 4);
        assert_eq!(adam.len(), 8);
        let mut fields: [Vec<u8>; 4] = Default::default();
        for (name, value) in weights {
            let id = value.param_id.unwrap();
            let shape = value.shape.to_vec();
            assert_eq!(
                clocks.remove(&format!("{id}.__rank")),
                Some(Scalar::UInt(shape.len() as u64))
            );
            assert_eq!(
                clocks.remove(&format!("{id}.momentum.time")),
                Some(Scalar::UInt(step))
            );
            for field in &mut fields {
                write_header(field, &name, &shape, step);
            }
            append(&mut fields[0], &value, &shape, false)?;
            append(&mut fields[1], &target[&name], &shape, false)?;
            for n in [1, 2] {
                let moment = adam.remove(&format!("{id}.momentum.moment_{n}")).unwrap();
                assert_eq!(moment.param_id, Some(id));
                append(&mut fields[1 + n], &moment, &shape, n == 2)?;
            }
        }
        assert!(clocks.is_empty() && adam.is_empty());
        Ok((Self(fields), data))
    }

    pub fn saved(data: Bytes) -> Result<Checkpoint> {
        Ok(Checkpoint::from_bytes(data)?)
    }

    // Send hex to the local parent process. It saves only the digest of each field.
    pub fn emit(&self, label: &str, out: &mut String) -> Result<()> {
        write!(out, "H {label}")?;
        const HEX: &[u8] = b"0123456789abcdef";
        for field in &self.0 {
            out.push(' ');
            for &byte in field {
                out.push(HEX[(byte >> 4) as usize] as char);
                out.push(HEX[(byte & 15) as usize] as char);
            }
        }
        out.push('\n');
        Ok(())
    }
}

fn write_header(field: &mut Vec<u8>, name: &str, shape: &[usize], step: u64) {
    field.extend_from_slice(&step.to_le_bytes());
    field.extend_from_slice(&(name.len() as u64).to_le_bytes());
    field.extend_from_slice(name.as_bytes());
    field.extend_from_slice(&(shape.len() as u64).to_le_bytes());
    for &width in shape {
        field.extend_from_slice(&(width as u64).to_le_bytes());
    }
}
