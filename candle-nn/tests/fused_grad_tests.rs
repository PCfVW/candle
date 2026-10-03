//! The fused `softmax_last_dim` and `layer_norm` now carry a hand-written backward.
//!
//! These tests hold that backward to the gradients the AUTOGRAD produces when the same
//! function is built from primitive ops — the composed forms candle records node by node. A
//! silent-wrong-gradient here is the worst failure mode this change can have (the loss still
//! goes down, plateauing at the wrong place), so parity is asserted element-wise on every
//! gradient the op produces, not spot-checked.

use candle::test_utils::to_vec1_round;
use candle::{DType, Device, Result, Tensor, Var, D};

/// Deterministic, sign-varied, non-trivial values — no RNG dependency in the test.
fn seeded(shape: (usize, usize, usize), scale: f64, dev: &Device) -> Result<Tensor> {
    let (a, b, c) = shape;
    let n = a * b * c;
    let xs: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.37 + 0.1).sin() * scale as f32)
        .collect();
    Tensor::from_vec(xs, shape, dev)
}

/// The composed softmax, built from primitives so autograd differentiates it node by node.
fn softmax_composed(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(D::Minus1)?;
    num.broadcast_div(&den)
}

/// The composed layer norm, built from primitives — the same formula `candle_nn`'s own
/// non-fused fall-through uses.
fn layer_norm_composed(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f64) -> Result<Tensor> {
    let hidden = xs.dim(D::Minus1)? as f64;
    let mu = (xs.sum_keepdim(D::Minus1)? / hidden)?;
    let xc = xs.broadcast_sub(&mu)?;
    let var = (xc.sqr()?.sum_keepdim(D::Minus1)? / hidden)?;
    let x_hat = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    x_hat.broadcast_mul(alpha)?.broadcast_add(beta)
}

/// A fixed, sign-varied cotangent so the tested gradient is not the all-ones special case.
fn cotangent(y: &Tensor) -> Result<Tensor> {
    let n: usize = y.dims().iter().product();
    let c: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.73 - 1.0).cos()).collect();
    Tensor::from_vec(c, y.shape(), y.device())
}

#[test]
fn fused_softmax_backward_matches_autograd() -> Result<()> {
    let dev = Device::Cpu;
    let x0 = seeded((2, 3, 8), 3.0, &dev)?;

    let grad_of = |fused: bool| -> Result<Vec<f32>> {
        let v = Var::from_tensor(&x0)?;
        let y = if fused {
            candle_nn::ops::softmax_last_dim(v.as_tensor())?
        } else {
            softmax_composed(v.as_tensor())?
        };
        let loss = (y * cotangent(&x0)?)?.sum_all()?;
        let grads = loss.backward()?;
        let g = grads.get(&v).expect("softmax dropped its input gradient");
        g.flatten_all()?.to_vec1::<f32>()
    };

    let (fused, composed) = (grad_of(true)?, grad_of(false)?);
    assert_eq!(fused.len(), composed.len());
    for (i, (a, b)) in fused.iter().zip(composed.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "softmax dx[{i}] diverges: fused {a} vs autograd {b}"
        );
    }
    Ok(())
}

#[test]
fn fused_layer_norm_backward_matches_autograd() -> Result<()> {
    let dev = Device::Cpu;
    let hidden = 8;
    let x0 = seeded((2, 3, hidden), 2.0, &dev)?;
    let gamma0: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.11).collect();
    let beta0: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.07 - 0.2).collect();
    let eps = 1e-5_f32;

    let grads_of = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let v = Var::from_tensor(&x0)?;
        let g = Var::from_tensor(&Tensor::from_vec(gamma0.clone(), hidden, &dev)?)?;
        let b = Var::from_tensor(&Tensor::from_vec(beta0.clone(), hidden, &dev)?)?;
        let y = if fused {
            candle_nn::ops::layer_norm(v.as_tensor(), g.as_tensor(), b.as_tensor(), eps)?
        } else {
            layer_norm_composed(v.as_tensor(), g.as_tensor(), b.as_tensor(), eps as f64)?
        };
        let loss = (y * cotangent(&x0)?)?.sum_all()?;
        let grads = loss.backward()?;
        let dx = grads
            .get(&v)
            .expect("layer_norm dropped dx")
            .flatten_all()?
            .to_vec1()?;
        let dg = grads
            .get(&g)
            .expect("layer_norm dropped dgamma")
            .to_vec1()?;
        let db = grads.get(&b).expect("layer_norm dropped dbeta").to_vec1()?;
        Ok((dx, dg, db))
    };

    let (fx, fg, fb) = grads_of(true)?;
    let (cx, cg, cb) = grads_of(false)?;
    for (name, f, c) in [("dx", &fx, &cx), ("dgamma", &fg, &cg), ("dbeta", &fb, &cb)] {
        assert_eq!(f.len(), c.len());
        for (i, (a, b)) in f.iter().zip(c.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "layer_norm {name}[{i}] diverges: fused {a} vs autograd {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn linear_with_bias_forward_matches_composed() -> Result<()> {
    let dev = Device::Cpu;
    let (m, n, k) = (3, 5, 8);
    let x = seeded((1, m, k), 2.0, &dev)?.reshape((m, k))?;
    let w = seeded((1, n, k), 1.0, &dev)?.reshape((n, k))?;
    let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.3 - 0.7).collect();
    let b = Tensor::from_vec(b, n, &dev)?;

    let fused = candle_nn::ops::linear_with_bias(&x, &w, &b)?;
    let composed = x.matmul(&w.t()?)?.broadcast_add(&b)?;
    let (fused, composed) = (
        fused.flatten_all()?.to_vec1::<f32>()?,
        composed.flatten_all()?.to_vec1::<f32>()?,
    );
    for (i, (a, c)) in fused.iter().zip(composed.iter()).enumerate() {
        assert!(
            (a - c).abs() <= 1e-5,
            "linear-b y[{i}] diverges: fused {a} vs composed {c}"
        );
    }

    // Rank-3 inputs flatten to rows and restore their leading dimensions.
    let x3 = seeded((2, m, k), 2.0, &dev)?;
    let y3 = candle_nn::ops::linear_with_bias(&x3, &w, &b)?;
    assert_eq!(y3.dims(), &[2, m, n]);
    Ok(())
}

#[test]
fn linear_with_bias_backward_matches_autograd() -> Result<()> {
    let dev = Device::Cpu;
    let (m, n, k) = (4, 5, 8);
    let x0 = seeded((1, m, k), 2.0, &dev)?.reshape((m, k))?;
    let w0 = seeded((1, n, k), 1.0, &dev)?.reshape((n, k))?;
    let b0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.3 - 0.7).collect();

    let grads_of = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let x = Var::from_tensor(&x0)?;
        let w = Var::from_tensor(&w0)?;
        let b = Var::from_tensor(&Tensor::from_vec(b0.clone(), n, &dev)?)?;
        let y = if fused {
            candle_nn::ops::linear_with_bias(x.as_tensor(), w.as_tensor(), b.as_tensor())?
        } else {
            x.matmul(&w.t()?)?.broadcast_add(b.as_tensor())?
        };
        let cot = cotangent(&y)?;
        let loss = (y * cot)?.sum_all()?;
        let grads = loss.backward()?;
        let dx = grads
            .get(&x)
            .expect("linear-b dropped dx")
            .flatten_all()?
            .to_vec1()?;
        let dw = grads
            .get(&w)
            .expect("linear-b dropped dw")
            .flatten_all()?
            .to_vec1()?;
        let db = grads.get(&b).expect("linear-b dropped db").to_vec1()?;
        Ok((dx, dw, db))
    };

    let (fx, fw, fb) = grads_of(true)?;
    let (cx, cw, cb) = grads_of(false)?;
    for (name, f, c) in [("dx", &fx, &cx), ("dw", &fw, &cw), ("db", &fb, &cb)] {
        assert_eq!(f.len(), c.len());
        for (i, (a, b)) in f.iter().zip(c.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "linear-b {name}[{i}] diverges: fused {a} vs autograd {b}"
            );
        }
    }
    Ok(())
}

/// The cuda forward is the one path the cpu tests cannot reach: one cublasLt matmul with the
/// bias in the epilogue, plus the column-major layout juggling around it. Fused output is held
/// to the composed graph computed on the same device, and `Linear::forward` must route through
/// it and agree too.
#[cfg(feature = "cuda")]
#[test]
fn linear_with_bias_cuda_matches_composed() -> Result<()> {
    use candle_nn::Module;

    let dev = Device::new_cuda(0)?;
    let (b_sz, m, n, k) = (2, 7, 33, 20);
    let x = seeded((b_sz, m, k), 2.0, &dev)?;
    let w = seeded((1, n, k), 1.0, &dev)?.reshape((n, k))?;
    let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.3 - 0.7).collect();
    let bias = Tensor::from_vec(bias, n, &dev)?;

    let fused = candle_nn::ops::linear_with_bias(&x, &w, &bias)?;
    let composed = x
        .reshape((b_sz * m, k))?
        .matmul(&w.t()?)?
        .broadcast_add(&bias)?
        .reshape((b_sz, m, n))?;
    assert_eq!(fused.dims(), composed.dims());
    let routed = candle_nn::Linear::new(w.clone(), Some(bias.clone())).forward(&x)?;
    let (fused, composed, routed) = (
        fused.flatten_all()?.to_vec1::<f32>()?,
        composed.flatten_all()?.to_vec1::<f32>()?,
        routed.flatten_all()?.to_vec1::<f32>()?,
    );
    for (i, ((f, c), r)) in fused
        .iter()
        .zip(composed.iter())
        .zip(routed.iter())
        .enumerate()
    {
        assert!(
            (f - c).abs() <= 1e-5,
            "linear-b cuda y[{i}] diverges: fused {f} vs composed {c}"
        );
        assert!(
            (r - f).abs() == 0.0,
            "Linear::forward did not route through linear-b at [{i}]: {r} vs {f}"
        );
    }
    Ok(())
}

/// The cuda route the cpu tests cannot reach: the f32 forward SAVES its row statistics in the
/// op, and the backward runs two kernels from them (ATen's grad-input and GammaBeta structure).
/// Held to the composed graph's autograd in F64 ON THE CPU -- an fp32 composed reference sums
/// dgamma / dbeta over thousands of rows with more error than the kernel itself (measured at 4100
/// rows: 3.5e-7 normwise against fp64, the kernel 1.1e-7), so it cannot be the bar. Shapes: the
/// trainer's width, a ragged one (rows not a multiple of the 256-row tile, columns not a multiple
/// of 32), and 4100 rows -- split along the rows into 4 slices of uneven tile counts plus the
/// in-order second pass; and two runs must agree bitwise (fixed order everywhere, no atomics).
#[cfg(feature = "cuda")]
#[test]
fn fused_layer_norm_cuda_backward_matches_autograd() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for (a, b, hidden) in [(4, 240, 384), (3, 7, 45), (5, 820, 384)] {
        let x0 = seeded((a, b, hidden), 2.0, &dev)?;
        let gamma0: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.011).collect();
        let beta0: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.007 - 0.2).collect();
        let eps = 1e-5_f32;

        // fused: f32 on cuda; reference: the composed graph in f64 on the cpu.
        let grads_of = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let (d, dt) = if fused {
                (dev.clone(), DType::F32)
            } else {
                (Device::Cpu, DType::F64)
            };
            let x = x0.to_device(&d)?.to_dtype(dt)?;
            let v = Var::from_tensor(&x)?;
            let g = Var::from_tensor(&Tensor::from_vec(gamma0.clone(), hidden, &d)?.to_dtype(dt)?)?;
            let bb = Var::from_tensor(&Tensor::from_vec(beta0.clone(), hidden, &d)?.to_dtype(dt)?)?;
            let y = if fused {
                candle_nn::ops::layer_norm(v.as_tensor(), g.as_tensor(), bb.as_tensor(), eps)?
            } else {
                layer_norm_composed(v.as_tensor(), g.as_tensor(), bb.as_tensor(), eps as f64)?
            };
            let ct = cotangent(&x0)?.to_device(&d)?.to_dtype(dt)?;
            let grads = (y * ct)?.sum_all()?.backward()?;
            let f32_of = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            let dx = f32_of(grads.get(&v).expect("dx"))?;
            let dg = f32_of(grads.get(&g).expect("dgamma"))?;
            let db = f32_of(grads.get(&bb).expect("dbeta"))?;
            Ok((dx, dg, db))
        };

        let (fx, fg, fb) = grads_of(true)?;
        let (cx, cg, cb) = grads_of(false)?;
        for (name, f, c) in [("dx", &fx, &cx), ("dgamma", &fg, &cg), ("dbeta", &fb, &cb)] {
            assert_eq!(f.len(), c.len());
            for (i, (x, y)) in f.iter().zip(c.iter()).enumerate() {
                // dgamma / dbeta sum up to 4100 rows: a relative band, against fp64.
                assert!(
                    (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                    "({a}, {b}, {hidden}) cuda layer_norm {name}[{i}]: fused {x} vs fp64 {y}"
                );
            }
        }
        let (rx, rg, rb) = grads_of(true)?;
        for (name, f, r) in [("dx", &fx, &rx), ("dgamma", &fg, &rg), ("dbeta", &fb, &rb)] {
            let same = f
                .iter()
                .zip(r.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits());
            assert!(
                same,
                "({a}, {b}, {hidden}) cuda layer_norm {name}: a rerun differs"
            );
        }
    }
    Ok(())
}

#[test]
fn fused_backward_exists_at_all() -> Result<()> {
    // The regression this whole change exists to prevent: apply_op*_no_bwd silently DROPS the
    // gradient — backward() returns Ok and the input never appears in the store. This is the
    // cheapest possible canary, and it is the probe downstream dispatch logic relies on.
    let dev = Device::Cpu;
    let v = Var::from_tensor(&Tensor::new(&[[0.1f32, 0.2, 0.3, 0.4]], &dev)?)?;
    let y = candle_nn::ops::softmax_last_dim(v.as_tensor())?;
    let grads = y.sum_all()?.backward()?;
    assert!(
        grads.get(&v).is_some(),
        "fused softmax records no backward op"
    );

    let g = Var::from_tensor(&Tensor::ones(4, DType::F32, &dev)?)?;
    let b = Var::from_tensor(&Tensor::zeros(4, DType::F32, &dev)?)?;
    let y = candle_nn::ops::layer_norm(v.as_tensor(), g.as_tensor(), b.as_tensor(), 1e-5)?;
    let grads = y.sum_all()?.backward()?;
    assert!(
        grads.get(&v).is_some(),
        "fused layer_norm records no backward op"
    );
    assert!(
        grads.get(&g).is_some(),
        "fused layer_norm records no dgamma"
    );
    assert!(grads.get(&b).is_some(), "fused layer_norm records no dbeta");

    // Keep the linter honest about the unused helper import.
    let _ = to_vec1_round(&Tensor::zeros(1, DType::F32, &dev)?, 4)?;
    Ok(())
}
