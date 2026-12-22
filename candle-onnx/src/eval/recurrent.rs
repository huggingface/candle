//! ONNX sequence-major RNN and LSTM evaluation.
use super::{get_attr, get_attr_opt, get_attr_opt_owned};
use crate::onnx::NodeProto;
use candle::{bail, DType, Result, Tensor};
use candle_nn::ops::sigmoid;
use std::collections::HashMap;

// The ONNX gate order is input, output, forget, cell. Peepholes use
// the previous cell for input and forget, and the new cell for output.
fn lstm_step(
    gates: &Tensor,
    cell: &Tensor,
    peepholes: Option<&Tensor>,
    hidden: usize,
) -> Result<(Tensor, Tensor)> {
    let gate = |offset: usize, state: &Tensor| {
        let value = gates.narrow(1, offset, hidden)?;
        let value = match peepholes {
            None => value,
            Some(p) => value.add(&state.broadcast_mul(&p.narrow(0, offset, hidden)?)?)?,
        };
        sigmoid(&value)
    };
    let input = gate(0, cell)?;
    let forget = gate(2 * hidden, cell)?;
    let candidate = gates.narrow(1, 3 * hidden, hidden)?.tanh()?;
    let cell = forget.mul(cell)?.add(&input.mul(&candidate)?)?;
    let output = gate(hidden, &cell)?;
    Ok((output.mul(&cell.tanh()?)?, cell))
}

pub(super) fn eval(
    node: &NodeProto,
    values: &HashMap<String, Tensor>,
) -> Result<Vec<(String, Tensor)>> {
    let op = node.op_type.as_str();
    let lstm = op == "LSTM";
    let directions: &[bool] = match get_attr_opt(node, "direction")?.unwrap_or("forward") {
        "forward" => &[false],
        "reverse" => &[true],
        "bidirectional" => &[false, true],
        d => bail!("unsupported {op} direction {d:?}"),
    };
    let count = directions.len();
    if get_attr_opt::<i64>(node, "layout")?.copied().unwrap_or(0) != 0 {
        bail!("{op} only supports layout 0")
    }
    if get_attr_opt::<f32>(node, "clip")?.is_some() {
        bail!("unsupported {op} clip attribute")
    }
    if lstm
        && get_attr_opt::<i64>(node, "input_forget")?
            .copied()
            .unwrap_or(0)
            != 0
    {
        bail!("LSTM only supports input_forget 0")
    }
    if let Some(activations) = get_attr_opt_owned::<Vec<String>>(node, "activations")? {
        let defaults: &[&str] = if lstm {
            &["Sigmoid", "Tanh", "Tanh"]
        } else {
            &["Tanh"]
        };
        if activations != defaults.repeat(count) {
            bail!("{op} only supports the default activations")
        }
    }
    let hidden = *get_attr::<i64>(node, "hidden_size")?;
    if hidden <= 0 || hidden as u64 > (usize::MAX / 8) as u64 {
        bail!("invalid {op} hidden_size {hidden}")
    }
    let hidden = hidden as usize;
    let width = if lstm { 4 * hidden } else { hidden };
    let input = |index: usize| -> Result<Option<&Tensor>> {
        match node.input.get(index).filter(|s| !s.is_empty()) {
            None => Ok(None),
            Some(name) => match values.get(name) {
                Some(t) => Ok(Some(t)),
                None => bail!("missing {op} input {name}"),
            },
        }
    };
    let (Some(x), Some(w), Some(r)) = (input(0)?, input(1)?, input(2)?) else {
        bail!("{op} requires X, W, and R")
    };
    let (time, batch, features) = x.dims3()?;
    let b = input(3)?;
    let initial_h = input(5)?;
    let initial_c = if lstm { input(6)? } else { None };
    let p = if lstm { input(7)? } else { None };

    let check = |name: &str, t: Option<&Tensor>, shape: &[usize]| -> Result<()> {
        if let Some(t) = t {
            if t.dims() != shape || t.dtype() != x.dtype() {
                bail!(
                    "invalid {op} {name}, expected {shape:?} with dtype {:?}",
                    x.dtype()
                )
            }
        }
        Ok(())
    };
    check("W", Some(w), &[count, width, features])?;
    check("R", Some(r), &[count, width, hidden])?;
    check("B", b, &[count, 2 * width])?;
    check("initial_h", initial_h, &[count, batch, hidden])?;
    check("initial_c", initial_c, &[count, batch, hidden])?;
    check("P", p, &[count, 3 * hidden])?;

    // ONNX sequence lengths are int32. Also accept int64 from older initializers.
    let lengths = if let Some(lengths) = input(4)? {
        if lengths.dims() != [batch] || !matches!(lengths.dtype(), DType::I32 | DType::I64) {
            bail!("invalid {op} sequence_lens")
        }
        let lengths = lengths.to_dtype(DType::I64)?;
        let sizes = lengths.to_vec1::<i64>()?;
        if sizes.iter().any(|&n| n < 0 || n as usize > time) {
            bail!("{op} sequence_lens must be between 0 and {time}")
        }
        sizes.iter().any(|&n| n as usize != time).then_some(lengths)
    } else {
        None
    };
    let active = |t: usize| {
        lengths
            .as_ref()
            .map(|lens| {
                lens.gt(t as i64)?
                    .unsqueeze(1)?
                    .broadcast_as((batch, hidden))
            })
            .transpose()
    };
    let output = |i: usize| node.output.get(i).filter(|s| !s.is_empty());
    let zeros = Tensor::zeros((batch, hidden), x.dtype(), x.device())?;
    let mut sequences = Vec::new();
    let mut final_h = Vec::new();
    let mut final_c = Vec::new();
    for (d, &reverse) in directions.iter().enumerate() {
        let weights = w.get(d)?.t()?;
        let recurrent = r.get(d)?.t()?;
        let bias = b
            .map(|b| {
                let b = b.get(d)?;
                b.narrow(0, 0, width)?.add(&b.narrow(0, width, width)?)
            })
            .transpose()?;
        let peepholes = p.map(|p| p.get(d)).transpose()?;
        let initial = |state: Option<&Tensor>| -> Result<Tensor> {
            let x = match state {
                Some(t) => t.get(d)?,
                None => return Ok(zeros.clone()),
            };
            match active(0)? {
                Some(mask) => mask.where_cond(&x, &zeros),
                None => Ok(x),
            }
        };
        let mut h = initial(initial_h)?;
        let mut c = initial(initial_c)?;
        let mut states = Vec::new();
        for step in 0..time {
            let t = if reverse { time - 1 - step } else { step };
            let gates = x.get(t)?.matmul(&weights)?.add(&h.matmul(&recurrent)?)?;
            let gates = match &bias {
                Some(b) => gates.broadcast_add(b)?,
                None => gates,
            };
            let mask = active(t)?;
            let next = if lstm {
                let (next, cell) = lstm_step(&gates, &c, peepholes.as_ref(), hidden)?;
                c = match &mask {
                    Some(m) => m.where_cond(&cell, &c)?,
                    None => cell,
                };
                next
            } else {
                gates.tanh()?
            };
            h = match &mask {
                Some(m) => m.where_cond(&next, &h)?,
                None => next,
            };
            if output(0).is_some() {
                states.push(match mask {
                    Some(m) => m.where_cond(&h, &zeros)?,
                    None => h.clone(),
                });
            }
        }

        // Y keeps the original time order even for a reverse pass. The final
        // hidden and cell tensors hold the last state in traversal order.
        if output(0).is_some() {
            if reverse {
                states.reverse();
            }
            sequences.push(if time == 0 {
                Tensor::zeros((0, batch, hidden), x.dtype(), x.device())?
            } else {
                Tensor::stack(&states, 0)?
            });
        }
        final_h.push(h);
        if lstm {
            final_c.push(c);
        }
    }
    let mut results = Vec::new();
    if let Some(name) = output(0) {
        results.push((name.clone(), Tensor::stack(&sequences, 1)?));
    }
    if let Some(name) = output(1) {
        results.push((name.clone(), Tensor::stack(&final_h, 0)?));
    }
    if let (true, Some(name)) = (lstm, output(2)) {
        results.push((name.clone(), Tensor::stack(&final_c, 0)?));
    }
    Ok(results)
}
