//! The GELU (erf) backward on cuda: the fused `dy * gelu_erf'(x)` (`GeluErfBwdMul`) must be
//! BIT-IDENTICAL to the two-op composition it replaces -- the speed changes, no number does.

#![cfg(feature = "cuda")]

use candle_core::{Device, Result, Tensor, Var, D};

/// Deterministic, sign-varied values spanning the GELU knee: no RNG in the test.
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.618 + seed).sin() * 4.0)
        .collect()
}

fn same_bits(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
    let (a, b) = (
        a.flatten_all()?.to_vec1::<f32>()?,
        b.flatten_all()?.to_vec1::<f32>()?,
    );
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(x.to_bits() == y.to_bits(), "{what} [{i}]: {x} vs {y}");
    }
    Ok(())
}

#[test]
fn gelu_erf_backward_fused_matches_composition() -> Result<()> {
    let Ok(dev) = Device::new_cuda(0) else {
        println!("no CUDA device: skipped");
        return Ok(());
    };
    // (rows, cols): the trainer's MLP hidden at a small batch, and a ragged length (scalar tail).
    for (rows, cols) in [(64, 1536), (7, 45)] {
        let x0 = Tensor::from_vec(values(rows * cols, 0.4), (rows, cols), &dev)?;
        let dy = Tensor::from_vec(values(rows * cols, 1.3), (rows, cols), &dev)?;
        let v = Var::from_tensor(&x0)?;
        // sum(gelu(x) * dy): its gradient with respect to x is dy * gelu'(x).
        let grads = (v.as_tensor().gelu_erf()? * &dy)?.sum_all()?.backward()?;
        let fused = grads.get(&v).expect("no gradient for x");
        let composed = (&dy * x0.gelu_erf_bwd()?)?;
        same_bits(
            fused,
            &composed,
            &format!("({rows}, {cols}) fused backward"),
        )?;
    }
    // A misaligned x (a view from element 1): the fused kernel's scalar path.
    let base = Tensor::from_vec(values(1 + 64 * 384, 0.7), 1 + 64 * 384, &dev)?;
    let x0 = base.narrow(0, 1, 64 * 384)?.reshape((64, 384))?;
    let dy = Tensor::from_vec(values(64 * 384, 2.1), (64, 384), &dev)?;
    let v = Var::from_tensor(&x0)?;
    let grads = (v.as_tensor().gelu_erf()? * &dy)?.sum_all()?.backward()?;
    let composed = (&dy * x0.gelu_erf_bwd()?)?;
    same_bits(
        grads.get(&v).expect("no gradient"),
        &composed,
        "misaligned fused backward",
    )?;
    // A non-contiguous upstream gradient (a transpose): the composed fallback, same numbers.
    let x0 = Tensor::from_vec(values(48 * 32, 0.9), (48, 32), &dev)?;
    let dyt = Tensor::from_vec(values(48 * 32, 3.3), (32, 48), &dev)?.t()?;
    let v = Var::from_tensor(&x0)?;
    let grads = (v.as_tensor().gelu_erf()? * &dyt)?
        .sum_keepdim(D::Minus1)?
        .sum_all()?
        .backward()?;
    let composed = (&dyt * x0.gelu_erf_bwd()?)?;
    same_bits(
        grads.get(&v).expect("no gradient"),
        &composed,
        "non-contiguous dy",
    )
}
